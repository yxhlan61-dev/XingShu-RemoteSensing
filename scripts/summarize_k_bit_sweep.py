"""按缓存 token 位置汇总 BF16 K Cache 全地址逐位结果。"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from src.results_io import write_json


def bit_field(bit):
    return "fraction" if bit < 7 else "exponent" if bit < 15 else "sign"


def read_window(path, horizon):
    with np.load(path, allow_pickle=False) as file:
        original, damaged, stats = (file[name] for name in ("original", "damaged", "stats"))
    if original.shape != (768,) or damaged.shape != (16, 768) or stats.shape != (16, 768, 4):
        raise ValueError(f"窗口结果维度错误：{path}")
    masks = (np.uint16(1) << np.arange(16, dtype=np.uint16))[:, None]
    if not np.all((damaged ^ original) == masks):
        raise ValueError(f"存在非指定单比特翻转：{path}")
    valid, kl, changes, delta = np.moveaxis(stats, -1, 0)
    if (not np.isfinite(stats).all() or not np.all((valid >= 0) & (valid <= horizon))
        or not np.all((changes >= 0) & (changes <= valid)) or np.any(kl < 0)
        or not np.array_equal(valid, np.floor(valid)) or not np.array_equal(changes, np.floor(changes))
        or np.any((valid == 0) & ((kl != 0) | (delta != 0)))):
        raise ValueError(f"逐地址指标计数不一致：{path}")
    return original, damaged, stats


def aggregate(bit, originals, damaged, stats, horizon):
    # stats 轴为 [位置, 窗口, 地址, 指标]，分层子集也保留这四条轴。
    valid, kl, changes, delta = (float(value) for value in stats.sum(axis=(0, 1, 2)))
    trials = int(stats[..., 0].size)
    total = trials * horizon
    log_ratio = delta / valid if valid else None
    relative = 100 * math.expm1(log_ratio) if valid and log_ratio < 700 else None
    return {
        "bit": bit, "field": bit_field(bit), "positions": int(stats.shape[0]),
        "windows": int(stats.shape[1]), "trials": trials,
        "zero_to_one": int(np.count_nonzero((originals & (1 << bit)) == 0)),
        "nonfinite_keys": int(np.count_nonzero((damaged & 0x7f80) == 0x7f80)),
        "total_predictions": total, "valid_predictions": int(valid),
        "invalid_predictions": total - int(valid),
        "invalid_prediction_pct": 100 * (total - valid) / total,
        "trials_with_invalid_predictions": int(np.count_nonzero(stats[..., 0] < horizon)),
        "trials_with_top1_change": int(np.count_nonzero(stats[..., 2])),
        "kl": kl / valid if valid else None, "top1_changes": int(changes),
        "top1_change_pct": 100 * changes / valid if valid else None,
        "ppl_relative_pct": relative, "log_ppl_ratio": log_ratio,
    }


def build_summary(directory):
    config = json.loads((directory / "config.json").read_bytes())
    windows = config["input_starts"]
    if len(windows) != 8 or len(set(windows)) != 8 or config["horizon"] != 16:
        raise ValueError("需要 8 个互异固定窗口，每次评分 16 个目标")
    horizon = config["horizon"]
    positions = config.get("cache_positions_one_based")
    legacy = positions is None
    if legacy:
        positions = [config["cache_token"] + 1]
    if positions != sorted(set(positions)) or any(
        not 1 <= position <= config["event_after_input"] for position in positions
    ):
        raise ValueError("缓存位置必须唯一、有序且已写入")

    datasets = []
    for position in positions:
        folder = directory if legacy else directory / f"token-{position:03}"
        datasets.append(tuple(np.stack(arrays) for arrays in zip(*(
            read_window(folder / f"window-{index:02}.npz", horizon) for index in range(len(windows))
        ))))
    # 原始值是 [位置, 窗口, 地址]，翻转值和统计量各多一条 bit 轴。
    originals, damaged, stats = (np.stack(arrays) for arrays in zip(*datasets))
    bits = [
        {"scope": "pooled", "cache_position_one_based": None,
         **aggregate(bit, originals, damaged[:, :, bit], stats[:, :, bit], horizon)}
        for bit in range(16)
    ]
    by_position, by_window = [], []
    for pos_index, position in enumerate(positions):
        p = slice(pos_index, pos_index + 1)
        for bit in range(16):
            by_position.append({"scope": "position", "cache_position_one_based": position,
                                **aggregate(bit, originals[p], damaged[p, :, bit], stats[p, :, bit], horizon)})
            for index, offset in enumerate(windows):
                w = slice(index, index + 1)
                by_window.append({"cache_position_one_based": position, "window_index": index, "input_start": offset,
                                  **aggregate(bit, originals[p, w], damaged[p, w, bit], stats[p, w, bit], horizon)})
    return {"config": config, "positions": positions, "trials": sum(row["trials"] for row in bits),
            "bits": bits, "by_position": by_position, "by_window": by_window}


def export_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, positions, pooled, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    panels = (
        ("kl", "KL divergence (nats/token)", "viridis"),
        ("top1_change_pct", "Top-1 change (%)", "viridis"),
        ("ppl_relative_pct", "Relative PPL change (%)", "RdBu_r"),
        ("invalid_prediction_pct", "Invalid predictions (%)", "magma"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), layout="constrained")
    for axis, (column, title, color) in zip(axes.flat, panels):
        values = np.array([[row[column] for row in rows if row["cache_position_one_based"] == position]
                           for position in positions] + [[row[column] for row in pooled]], dtype=float)
        kwargs = {"vmin": 0}
        if column == "ppl_relative_pct":
            if np.any(values < 0):
                limit = max(float(np.max(np.abs(values[np.isfinite(values)]), initial=0)), .1)
                # 出现负值时用对称色标将 PPL 改善和恶化分开。
                kwargs = {"norm": SymLogNorm(linthresh=.1, vmin=-limit, vmax=limit)}
            else:
                color = "YlOrRd"
        palette = matplotlib.colormaps[color].with_extremes(bad="#d5d9df")
        panel = axis.imshow(values, aspect="auto", cmap=palette, **kwargs)
        axis.set(title=title, xlabel="BF16 bit (LSB = 0)", xticks=range(16),
                 yticks=range(len(positions) + 1), yticklabels=[*positions, "Pooled"], ylabel="Cache token (1-based)")
        axis.axhline(len(positions) - .5, color="white", linewidth=1.5)
        for boundary in (6.5, 14.5):
            axis.axvline(boundary, color="white", alpha=.7, linewidth=.7)
        figure.colorbar(panel, ax=axis, shrink=.82)
    figure.suptitle("DistilGPT2 · K cache · layer 2 · injected after input 144")
    figure.savefig(path, dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    result = build_summary(args.directory)
    write_json(args.directory / "summary.json", result)
    export_csv(args.directory / "by-window.csv", result["by_window"])
    export_csv(args.csv, result["bits"] + result["by_position"])
    plot(result["by_position"], result["positions"], result["bits"], args.figure)


if __name__ == "__main__":
    main()
