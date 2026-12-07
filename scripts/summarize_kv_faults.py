"""汇总 BF16 注入配对结果、冻结复核条件并绘制实测图。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from src.results_io import write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load_trials(directory):
    config = read_json(directory / "config.json")
    completed = read_json(directory / "completed.json")
    rows = read_rows(directory / "baseline.jsonl")
    baseline = {(row["block"], row["lane"]): row for row in rows}
    trials = read_rows(directory / "trials.jsonl")
    expected_per_sample = {
        "smoke": 6, "screen": config["architecture"]["layers"] * 2 * 16,
        "confirm": len(config["conditions"]),
    }[config["stage"]]
    expected = config["settings"]["sample_count"] * expected_per_sample
    if not (len(trials) == completed["trials"] == expected):
        raise ValueError(f"{directory}: 试验数量不符")
    steps = config["settings"]["decode_steps"]
    if len(baseline) != len(rows):
        raise ValueError(f"{directory}: 基线存在重复行")
    seen = set()
    for row in trials:
        clean = baseline[row["block"], row["lane"]]
        identifier = tuple(row[key] for key in ("sample", "layer", "kind", "bit"))
        if identifier in seen or clean["sample"] != row["sample"]:
            raise ValueError(f"{directory}: 试验重复或配对样本错误")
        if not all(len(item[field]) == steps for item in (row, clean)
                   for field in ("top1", "nll", "nonfinite_logits")):
            raise ValueError(f"{directory}: 逐步记录长度不符")
        if len(clean["target_ids"]) != steps or row["before_word"] ^ row["after_word"] != (1 << row["bit"]):
            raise ValueError(f"{directory}: 目标数或注入位模式不符")
        seen.add(identifier)
        yield clean, row


def summarize(pairs, bootstrap, seed):
    # 每行对应一次注入，每列对应一个 Decode 步。无效位置仅进入异常率。
    truth = np.asarray([clean["target_ids"] for clean, _ in pairs])
    before = np.asarray([clean["top1"] for clean, _ in pairs])
    after = np.asarray([[value if value is not None else -1 for value in fault["top1"]] for _, fault in pairs])
    invalid = after == -1
    valid = ~invalid
    changed = valid & (before != after)
    harms = valid & (before == truth) & (after != truth)
    gains = valid & (before != truth) & (after == truth)
    clean_nll = np.asarray([clean["nll"] for clean, _ in pairs])
    fault_nll = np.asarray([fault["nll"] for _, fault in pairs], dtype=float)
    delta_nll = np.where(valid, fault_nll - clean_nll, 0)
    old_words = np.asarray([fault["before_word"] for _, fault in pairs])
    new_words = np.asarray([fault["after_word"] for _, fault in pairs])
    bit = np.asarray([fault["bit"] for _, fault in pairs])

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    # 同一窗口的所有注入记录共同重采样，保留同一窗口内对照的相关性。
    clusters = defaultdict(lambda: np.zeros(4))
    for index, (_, fault) in enumerate(pairs):
        clusters[fault["sample"]] += (
            int(harms[index].sum()) - int(gains[index].sum()), delta_nll[index].sum(),
            int(changed[index].sum()), int(valid[index].sum()),
        )
    values = np.asarray(list(clusters.values()))
    ci = {}
    if len(values) > 1 and bootstrap:
        rng = np.random.default_rng(seed)
        totals = values[rng.integers(len(values), size=(bootstrap, len(values)))].sum(axis=1)
        totals = totals[totals[:, 3] > 0]
        if len(totals):
            intervals = np.quantile(totals[:, :3] / totals[:, 3, None], [0.025, 0.975], axis=0).T.tolist()
            ci = dict(zip(("error_delta", "mean_delta_nll", "top1_flip_rate"), intervals))
    return {
        "trials": len(pairs), "windows": len(clusters), "target_pairs": int(truth.size),
        "valid_pairs": int(valid.sum()), "invalid_pairs": int(invalid.sum()),
        "invalid_trials": int(invalid.any(axis=1).sum()),
        "invalid_cache_elements_after": int(((new_words & 0x7f80) == 0x7f80).sum()),
        "zero_to_one_flips": int((((old_words >> bit) & 1) == 0).sum()),
        "changed_trials": int(changed.any(axis=1).sum()), "changed_tokens": int(changed.sum()),
        "correct_to_wrong": int(harms.sum()), "wrong_to_correct": int(gains.sum()),
        "top1_flip_rate": ratio(changed.sum(), valid.sum()),
        "error_delta": ratio(int(harms.sum()) - int(gains.sum()), valid.sum()),
        "mean_delta_nll": ratio(delta_nll.sum(), valid.sum()),
        "steps": [
            {"step": step, "valid_pairs": int(denominator), "invalid_pairs": int(invalid[:, step].sum()),
             "top1_flip_rate": ratio(changed[:, step].sum(), denominator),
             "mean_delta_nll": ratio(delta_nll[:, step].sum(), denominator)}
            for step, denominator in enumerate(valid.sum(axis=0))
        ],
        "ci95_by_window": ci,
    }


def build_summary(directory, bootstrap):
    config = read_json(directory / "config.json")
    pairs = list(load_trials(directory))
    condition_groups, bit_groups = defaultdict(list), defaultdict(list)
    for pair in pairs:
        row = pair[1]
        condition_groups[row["layer"], row["kind"], row["bit"]].append(pair)
        bit_groups[row["bit"]].append(pair)
    seed = 20261208
    baseline = {clean["sample"]: clean for clean, _ in pairs}
    total = sum(len(row["target_ids"]) for row in baseline.values())
    hits = sum(a == b for row in baseline.values() for a, b in zip(row["target_ids"], row["top1"]))
    return {
        "config": config, "completed": read_json(directory / "completed.json"),
        "baseline_top1": hits / total, "baseline_target_count": total, "bootstrap_resamples": bootstrap,
        "bootstrap_seed": seed, "total": summarize(pairs, bootstrap, seed),
        "by_condition": [
            {"layer": layer, "kind": kind, "bit": bit, **summarize(group, bootstrap, seed)}
            for (layer, kind, bit), group in sorted(condition_groups.items())
        ],
        "by_bit": [{"bit": bit, **summarize(group, bootstrap, seed)} for bit, group in sorted(bit_groups.items())],
    }


def select_conditions(screen):
    if screen["config"]["stage"] != "screen":
        raise ValueError("冻结条件须来自逐位筛查")
    selected = []
    for kind in ("key", "value"):
        rows = [row for row in screen["by_condition"] if row["kind"] == kind and 7 <= row["bit"] <= 14]
        # 优先看输出异常、正确变错数和 NLL 净增量。并列时取较小的层号和位号。
        top = max(rows, key=lambda row: (
            row["invalid_trials"], row["correct_to_wrong"],
            row["mean_delta_nll"] if row["mean_delta_nll"] is not None else -np.inf,
            -row["layer"], -row["bit"],
        ))
        selected.extend([[top["layer"], kind, bit] for bit in (top["bit"], 0, 15)])
    return selected


def plot(screen, confirms, output):
    # 热图按有效 token 对统计，保留相同色标以便对照 K 和 V。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained")
    vmax = max(1, max(100 * (row["top1_flip_rate"] or 0) for row in screen["by_condition"]))
    colors = matplotlib.colormaps["magma"].with_extremes(bad="#cbd5e1")
    for column, kind in enumerate(("key", "value")):
        matrix = np.full((screen["config"]["architecture"]["layers"], 16), np.nan)
        for row in screen["by_condition"]:
            if row["kind"] == kind and row["top1_flip_rate"] is not None:
                matrix[row["layer"], row["bit"]] = 100 * row["top1_flip_rate"]
        axis = axes[0, column]
        image = axis.imshow(matrix, aspect="auto", vmin=0, vmax=vmax, cmap=colors)
        for layer, bit in zip(*np.where(~np.isfinite(matrix))):
            axis.text(bit, layer, "N/A", ha="center", va="center", fontsize=7, color="#334155")
        axis.set(title=f"Screen: {kind.upper()}", ylabel="Layer (0-based)", xlabel="BF16 bit (0 = LSB)")
        axis.set_xticks(range(16))
        axis.set_yticks(range(matrix.shape[0]))
        axis.axvline(6.5, color="white", alpha=.65, linewidth=.7)
        axis.axvline(14.5, color="white", alpha=.65, linewidth=.7)
        figure.colorbar(image, ax=axis, label="Top-1 change (%)")
    for axis, result in zip(axes[1], confirms):
        for row in result["by_condition"]:
            if 7 <= row["bit"] <= 14:
                rates = [100 * step["top1_flip_rate"] if step["top1_flip_rate"] is not None else np.nan
                         for step in row["steps"]]
                axis.plot(range(1, len(rates) + 1), rates,
                          label=f"{row['kind'].upper()} L{row['layer']} b{row['bit']}")
        axis.set(title=f"Test: {result['config']['settings']['model']}",
                 xlabel="Decode step (1-based)", ylabel="Top-1 change (%)")
        axis.set(xlim=(1, 64), ylim=(0, 100))
        axis.set_xticks((1, 16, 32, 48, 64))
        axis.legend(frameon=False)
        axis.grid(alpha=.25)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--confirm-summaries", type=Path, nargs=2)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = build_summary(args.directory, args.bootstrap)
    write_json(args.directory / "summary.json", result)
    if args.freeze:
        write_json(args.freeze, select_conditions(result))
    if args.figure:
        if not args.confirm_summaries:
            parser.error("--figure 需要两份 --confirm-summaries")
        plot(result, [read_json(path) for path in args.confirm_summaries], args.figure)


if __name__ == "__main__":
    main()
