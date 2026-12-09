"""汇总三个配对指标并绘制 BF16 存储错误的控制变量结果。"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from src.results_io import write_json


WINDOWS = ("common", "immediate")
FIELDS = ("valid", "kl_sum", "top1_changes", "delta_nll_sum", "total")


def collect(directory):
    config = json.loads((directory / "config.json").read_bytes())
    complete = json.loads((directory / "completed.json").read_bytes())
    fields = ("kind", "layer", "bit", "event")
    plan = {tuple(item) for item in config["conditions"]}
    batch_size = config["settings"]["batch_size"]
    groups = defaultdict(list)
    seen = set()
    batch_samples = {}
    corrected = replayed = 0
    with (directory / "trials.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            condition = tuple(row[key] for key in fields)
            batch, starts = row["batch"], row["input_starts"]
            if (not 0 <= batch < complete["batches"] or condition not in plan
                or (condition, batch) in seen or len(starts) != batch_size
                or starts != batch_samples.setdefault(batch, starts)):
                raise ValueError(f"缺失或重复的配对条件 {condition}，批次 {batch}")
            seen.add((condition, batch))
            old, raw = row["old_words"], row["raw_words"]
            expected = 1 if row["kind"] == "weight" else batch_size
            if (len(old) != len(raw) or len(old) != expected
                or len(old) != row["ecc_corrected_words"]
                or any(a ^ b != 1 << row["bit"] for a, b in zip(old, raw))):
                raise ValueError(f"注入或纠错计数异常 {condition}，批次 {batch}")
            for window in WINDOWS:
                if len(row[window]) != batch_size:
                    raise ValueError(f"配对窗口数异常 {condition}，批次 {batch}")
            groups[condition].append(row)
            corrected += row["ecc_corrected_words"]
            replayed += int(row["ecc_replayed"])
    if len(seen) != len(plan) * complete["batches"] or complete["condition_count"] != len(plan):
        raise ValueError("试验未覆盖完整的控制变量矩阵")
    return config, complete, groups, corrected, replayed


def summarize(rows, window, draws):
    # 以共同权重地址所在的窗口批次为重采样单位，保留组内相关性。
    values = np.array([np.sum([[entry[field] for field in FIELDS] for entry in row[window]], axis=0)
                       for row in rows])
    valid, kl, changes, nll, total = values.sum(axis=0)
    log_ratio = nll / valid if valid else None
    # 大幅损坏时可能超出浮点显示范围，仍保留可比较的对数 PPL 比。
    def percent(log_value):
        return 100 * math.expm1(log_value) if log_value < 700 else None

    ci = {}
    if len(values) >= 2 and valid:
        samples = values[draws].sum(axis=1)
        samples = samples[samples[:, 0] > 0]
        if len(samples):
            limits = np.quantile(samples[:, 1:4] / samples[:, :1], [0.025, 0.975], axis=0).T
            ci = {
                "kl": limits[0].tolist(), "top1_change_pct": (limits[1] * 100).tolist(),
                "ppl_relative_pct": [percent(log_value) for log_value in limits[2]],
            }
    return {
        "valid": int(valid), "total": int(total), "invalid": int(total - valid),
        "invalid_trial_count": sum(entry["valid"] < entry["total"] for row in rows for entry in row[window]),
        "kl": kl / valid if valid else None,
        "top1_change_pct": 100 * changes / valid if valid else None,
        "ppl_relative_pct": percent(log_ratio) if valid else None,
        "log_ppl_ratio": log_ratio,
        "ci95_by_address_batch": ci,
    }


def build_summary(directory):
    config, complete, groups, corrected, replayed = collect(directory)
    batch_count = complete["batches"]
    draws = np.random.default_rng(20261208).integers(batch_count, size=(2000, batch_count))
    all_rows = []
    for (kind, layer, bit, event), rows in sorted(groups.items()):
        row = {
            "kind": kind, "layer": layer, "bit": bit, "event": event,
            "address_count": sum(len(item["old_words"]) for item in rows),
            "zero_to_one_count": sum((word & (1 << bit)) == 0 for item in rows for word in item["old_words"]),
        }
        row.update({window: summarize(rows, window, draws) for window in WINDOWS})
        all_rows.append(row)
    return {"config": config, "completed": complete, "ecc_corrected_words": corrected,
            "ecc_model_replays": replayed, "conditions": all_rows, "bootstrap_resamples": len(draws)}


def export_csv(destination, summaries):
    # CSV 中百分比为百分数，空字段表示无有效位置或数值超范围。
    fields = ("model", "kind", "layer", "bit", "event", "window", "address_count", "zero_to_one_count",
              "total", "valid", "invalid", "invalid_trial_count", "kl", "top1_change_pct", "ppl_relative_pct", "log_ppl_ratio")
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in summaries:
            for row in result["conditions"]:
                for window in WINDOWS:
                    combined = {"model": result["config"]["settings"]["model"], "window": window, **row, **row[window]}
                    writer.writerow({field: combined[field] for field in fields})


def plot(summaries, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # 同一行使用相同坐标口径。层、时刻曲线分符号表示三个固定代表位。
    figure, axes = plt.subplots(2, 3, figsize=(13, 6.7), layout="constrained", sharey=True)
    palette = {"key": "#1166a9", "value": "#c14f2f", "weight": "#286c44"}
    styles = {6: "--", 13: ":", 14: "-"}
    for axes_row, result in zip(axes, summaries):
        model = result["config"]["settings"]["model"]
        data = result["conditions"]
        selectors = (
            ("bit", "BF16 bit", lambda row: row["layer"] == 2 and row["event"] == 144),
            ("layer", "Transformer layer (0-based)", lambda row: row["event"] == 144),
            ("event", "Fault after input token", lambda row: row["layer"] == 2),
        )
        for axis, (dimension, label, keep) in zip(axes_row, selectors):
            for kind, color in palette.items():
                for bit, style in ([(None, "-")] if dimension == "bit" else styles.items()):
                    rows = sorted((row for row in data if row["kind"] == kind and keep(row)
                                   and (bit is None or row["bit"] == bit)), key=lambda row: row[dimension])
                    x = [row[dimension] for row in rows]
                    y = [np.nan if row["common"]["top1_change_pct"] is None
                         else row["common"]["top1_change_pct"] for row in rows]
                    axis.plot(x, y, marker=".", color=color, linestyle=style)
            axis.set(title=f"{model} · {dimension}", xlabel=label)
            axis.grid(alpha=.25)
            axis.set_yscale("symlog", linthresh=.15)
            axis.set_ylim(-.03, 108)
            axis.set_yticks((0, .1, 1, 10, 100), ("0", "0.1", "1", "10", "100"))
            if dimension == "bit":
                axis.set_xticks(range(0, 16))
            if dimension == "event":
                axis.set_xticks((2, 64, 128, 144))
        axes_row[0].set_ylabel("Top-1 change on valid pairs (%)")
    handles = [Line2D([], [], color=color, label=kind.upper()) for kind, color in palette.items()]
    handles += [Line2D([], [], color="#444444", linestyle=style, label=f"bit {bit}")
                for bit, style in styles.items()]
    figure.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False)
    figure.savefig(destination, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs=2)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    summaries = [build_summary(directory) for directory in args.directories]
    for directory, result in zip(args.directories, summaries):
        write_json(directory / "summary.json", result)
    export_csv(args.csv, summaries)
    plot(summaries, args.figure)


if __name__ == "__main__":
    main()
