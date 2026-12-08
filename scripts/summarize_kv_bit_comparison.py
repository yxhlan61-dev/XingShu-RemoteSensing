"""汇总 K/V 的全遍历指标及逐目标配对结果。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.kv_bit_comparison import BITS, KINDS
from experiments.k_bit_sweep import CACHE_POSITIONS, HORIZON, WINDOW_COUNT
from scripts.summarize_k_bit_sweep import export_csv
from src.results_io import write_json


def read_shard(path):
    # 原始字为 [地址]，翻转字为 [bit, 地址]，预测统计为 [bit, 地址, 步, 指标]。
    with np.load(path, allow_pickle=False) as shard:
        original, damaged, stats = (shard[name] for name in ("original", "damaged", "stats"))
    if (original.shape != (768,) or original.dtype != np.uint16
        or damaged.shape != (len(BITS), 768) or damaged.dtype != np.uint16
        or stats.shape != (len(BITS), 768, HORIZON, 4)):
        raise ValueError(f"故障记录维度或类型错误：{path}")
    masks = (np.uint16(1) << np.array(BITS, dtype=np.uint16))[:, None]
    if not np.all((damaged ^ original) == masks):
        raise ValueError(f"存在非指定单比特翻转：{path}")
    valid, kl, changed, delta = np.moveaxis(stats, -1, 0)
    if (not np.isfinite(stats).all() or not np.isin(valid, (0, 1)).all()
        or not np.isin(changed, (0, 1)).all() or np.any(kl < 0)
        or np.any((valid == 0) & ((kl != 0) | (changed != 0) | (delta != 0)))):
        raise ValueError(f"逐目标预测统计不一致：{path}")
    return original, damaged, stats


def metrics(stats, selected):
    count = int(selected.sum())
    if not count:
        return {"kl": None, "top1_change_pct": None, "ppl_relative_pct": None}
    kl, changes, delta = (
        metric[selected].sum(dtype=np.float64) for metric in np.moveaxis(stats[..., 1:], -1, 0)
    )
    log_ratio = float(delta / count)
    relative = 100 * math.expm1(log_ratio) if log_ratio < 700 else None
    return {"kl": float(kl / count), "top1_change_pct": float(100 * changes / count),
            "ppl_relative_pct": relative}


def summarize_pair(bit, original, damaged, stats):
    # K/V 的位置、窗口、地址、预测步均同序，因此可按元素求共同有效掩码。
    k_valid, v_valid = stats[..., 0].astype(bool)
    common = k_valid & v_valid
    total = common.size
    row = {
        "bit": bit, "trials_per_kind": total // HORIZON, "targets_per_kind": total,
        "common_valid_targets": int(common.sum()), "common_valid_pct": float(100 * common.mean()),
        "k_only_invalid_targets": int((~k_valid & v_valid).sum()),
        "v_only_invalid_targets": int((k_valid & ~v_valid).sum()),
        "both_invalid_targets": int((~k_valid & ~v_valid).sum()),
    }
    for side, before, after, outcomes, valid in zip("kv", original, damaged, stats, (k_valid, v_valid)):
        invalid = total - int(valid.sum())
        failed = ~valid.all(axis=-1)
        zero_to_one = (before & (1 << bit)) == 0
        nonfinite = (after & 0x7f80) == 0x7f80
        row.update({
            f"{side}_valid_targets": total - invalid, f"{side}_invalid_targets": invalid,
            f"{side}_invalid_pct": 100 * invalid / total,
            f"{side}_trials_with_invalid": int(failed.sum()),
            f"{side}_zero_to_one_trials": int(zero_to_one.sum()),
            f"{side}_zero_to_one_trials_with_invalid": int((zero_to_one & failed).sum()),
            f"{side}_nonfinite_word_trials": int(nonfinite.sum()),
            f"{side}_finite_word_trials_with_invalid": int((~nonfinite & failed).sum()),
        })
        for label, selected in (("own", valid), ("common", common)):
            row.update({f"{side}_{label}_{metric}": value for metric, value in metrics(outcomes, selected).items()})
    for metric in ("invalid_pct", "common_kl", "common_top1_change_pct", "common_ppl_relative_pct"):
        k, v = (row[f"{side}_{metric}"] for side in "kv")
        row[f"v_minus_k_{metric}"] = v - k if k is not None and v is not None else None
    return row


def build_summary(directory):
    config = json.loads((directory / "config.json").read_bytes())
    positions, offsets = config["cache_positions_one_based"], config["input_starts"]
    if (positions != list(CACHE_POSITIONS) or config["kinds"] != list(KINDS)
        or config["bits"] != list(BITS) or config["horizon"] != HORIZON
        or len(offsets) != WINDOW_COUNT or len(set(offsets)) != WINDOW_COUNT):
        raise ValueError("实验配置与 K/V 配对遍历不一致")

    datasets = []
    for kind in KINDS:
        by_kind = []
        for position in positions:
            folder = directory / kind / f"token-{position:03}"
            shards = (read_shard(folder / f"window-{index:02}.npz") for index in range(len(offsets)))
            by_kind.append(tuple(np.stack(column) for column in zip(*shards)))
        datasets.append(tuple(np.stack(column) for column in zip(*by_kind)))
    # 形状按 [K/V, 位置, 窗口, bit, 地址, 步, 指标] 排列。原始字没有 bit 轴。
    original, damaged, stats = (np.stack(column) for column in zip(*datasets))
    pooled, by_position, by_window = [], [], []
    for index, bit in enumerate(BITS):
        altered, measured = damaged[:, :, :, index], stats[:, :, :, index]
        pooled.append({"scope": "pooled", "cache_position_one_based": None,
                       **summarize_pair(bit, original, altered, measured)})
        for p, position in enumerate(positions):
            by_position.append({"scope": "position", "cache_position_one_based": position,
                                **summarize_pair(bit, original[:, p], altered[:, p], measured[:, p])})
            for w, offset in enumerate(offsets):
                by_window.append({"cache_position_one_based": position, "window_index": w, "input_start": offset,
                                  **summarize_pair(bit, original[:, p, w], altered[:, p, w], measured[:, p, w])})
    return {"config": config, "pooled": pooled, "by_position": by_position, "by_window": by_window}


def plot(rows, positions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("common_kl", "KL", "nats/token"),
        ("common_top1_change_pct", "Top-1 change", "%"),
        ("common_ppl_relative_pct", "Relative PPL change", "%"),
        ("invalid_pct", "Invalid predictions", "%"),
    )
    figure, axes = plt.subplots(4, 3, figsize=(11.5, 9.5), sharex=True, layout="constrained")
    x = range(len(positions))
    for column, bit in enumerate(BITS):
        cells = [row for row in rows if row["bit"] == bit]
        for line, (metric, title, unit) in enumerate(panels):
            axis = axes[line, column]
            for side, color, dash, marker in (("k", "#236b9c", "-", "o"), ("v", "#ad5021", "--", "s")):
                values = [row[f"{side}_{metric}"] for row in cells]
                axis.plot(x, values, color=color, linestyle=dash, marker=marker,
                          markersize=4, label=side.upper())
            axis.axhline(0, color="#a3aab2", linewidth=.65, zorder=0)
            axis.grid(axis="y", alpha=.2)
            axis.set(xticks=x, xticklabels=positions)
            if line == 0:
                axis.set_title(f"BF16 bit {bit}")
            if column == 0:
                axis.set_ylabel(f"{title}\n({unit})")
            if line == len(panels) - 1:
                axis.set_xlabel("Cache token (1-based)")
            if metric == "invalid_pct":
                top = max(2, max(row[f"{side}_{metric}"] for row in cells for side in "kv") * 1.14)
                axis.set_ylim(-top * .04, top)
    axes[0, 0].legend(loc="best", ncols=2, frameon=False)
    figure.suptitle("DistilGPT2 · BF16 K vs V · injected after input 144\n"
                    "KL, Top-1 and PPL use jointly valid targets · invalid rates use all targets")
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="表格和图片目录，默认与原始结果同目录")
    args = parser.parse_args()

    result = build_summary(args.directory)
    output = args.output or args.directory
    output.mkdir(parents=True, exist_ok=True)
    stem = "distilgpt2-kv-bit-comparison"
    write_json(args.directory / "summary.json", result)
    export_csv(output / f"{stem}.csv", result["pooled"] + result["by_position"])
    export_csv(output / f"{stem}-by-window.csv", result["by_window"])
    plot(result["by_position"], result["config"]["cache_positions_one_based"], output / f"{stem}.png")


if __name__ == "__main__":
    main()
