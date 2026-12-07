"""从实测 JSON 生成便于阅览和发表的 Golden Run 对比图。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

COLORS = ("#236782", "#b75d34")
LABELS = {"pythia-14m": "Pythia-14M", "distilgpt2": "DistilGPT2"}
KIB = 1024
MIB = KIB**2


def save(figure, directory, name):
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{suffix}", dpi=190)
    plt.close(figure)


def draw_bar(axis, names, values, title, ylabel, format_value, percent=False, log=False):
    bars = axis.bar(names, values, color=COLORS, width=.58, zorder=3)
    axis.set_title(title, loc="left", pad=10)
    axis.set_ylabel(ylabel)
    axis.bar_label(bars, labels=[format_value(value) for value in values], padding=5, fontsize=10)
    axis.tick_params(axis="x", length=0)
    if log and min(values) > 0:
        axis.set_yscale("log")
        axis.set_ylim(min(values) / 10, max(values) * 3)
    elif percent:
        axis.set_ylim(0, max(.05, max(values) * 1.27))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    else:
        axis.set_ylim(0, max(1e-12, max(values) * 1.27))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def setup_figure(columns, title, width=None):
    figure, axes = plt.subplots(1, columns, figsize=(width or 4.1 * columns, 3.7), layout="constrained")
    figure.suptitle(title, x=.01, ha="left", fontweight="bold", fontsize=14)
    return figure, axes


def plot(reports, directory):
    if any(report["status"] != "complete" or set(report["evaluations"]) != {"parallel", "cache"}
           for report in reports):
        raise ValueError("对比图需要两次同时完成全量和缓存评估的实验")
    names = [LABELS[report["config"]["model"]] for report in reports]
    full = [report["evaluations"]["parallel"] for report in reports]
    cached = [report["evaluations"]["cache"] for report in reports]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False, "axes.grid": True, "axes.grid.axis": "y",
        "axes.labelcolor": "#293c46", "axes.titleweight": "bold", "text.color": "#162c37",
        "grid.color": "#d9e2e6", "figure.facecolor": "white", "axes.axisbelow": True,
        "pdf.fonttype": 42,
    })
    figure, axes = setup_figure(5, "WikiText-2-Raw  |  full test split", width=15.5)
    task_metrics = [
        ("perplexity", "Perplexity", "PPL"),
        ("bits_per_byte", "Bits per byte", "bits / byte"),
        ("nll", "Mean NLL", "nats / token"),
        ("top1_accuracy", "Top-1 accuracy", "correct targets (%)"),
        ("top5_accuracy", "Top-5 accuracy", "correct targets (%)"),
    ]
    for axis, (key, title, units) in zip(axes, task_metrics):
        percent = "accuracy" in key
        draw_bar(axis, names, [row["metrics"][key] for row in full], title, units,
                 (lambda n: f"{n:.1%}") if percent else (lambda n: f"{n:.2f}"), percent=percent)
    save(figure, directory, "task_performance")

    figure, axes = setup_figure(3, "KV Cache  |  first-run prefill and decode")
    times = [row["performance"] for row in cached]
    for axis, (key, title) in zip(axes[:2], (("prefill_seconds", "Prefill"), ("decode_seconds", "Decode"))):
        values = [row[key] * 1e3 / row["decode_batches"] for row in times]
        draw_bar(axis, names, values, title, "ms / batch", lambda n: f"{n:.2f}")
    draw_bar(axes[2], names, [row["decode_tokens_per_second"] for row in times],
             "Decode throughput", "tokens / s", lambda n: f"{n:.1f}")
    save(figure, directory, "inference_speed")

    prefill = [row["kv_cache"]["prefill"] for row in cached]
    decode = [row["kv_cache"]["decode"] for row in cached]
    capacity = [row["bytes_per_token_per_sequence"] for row in decode]
    figure, axes = setup_figure(2, "KV Cache  |  logical storage")
    draw_bar(axes[0], names, [value / KIB for value in capacity],
             "Per-token capacity", "KiB / token / sequence", lambda n: f"{n:.0f}")
    draw_bar(axes[1], names, [row["logical_bytes"] / MIB for row in decode],
             "End of decode", "MiB / observed batch", lambda n: f"{n:.3f}")
    save(figure, directory, "kv_cache_storage")

    figure, axis = setup_figure(1, "KV Cache  |  capacity by sequence length", width=7.7)
    longest = max(report["architecture"]["max_positions"] for report in reports)
    for color, name, per_token, report, first, last in zip(COLORS, names, capacity, reports, prefill, decode):
        end = report["architecture"]["max_positions"]
        axis.plot([0, end], [0, end * per_token / MIB], color=color, lw=2.2, label=name)
        observed = [row["sequence_length"] for row in (first, last)]
        axis.scatter(observed, [length * per_token / MIB for length in observed],
                     marker="o", color=color, edgecolors="white", linewidths=.8, zorder=3)
    axis.set(xlabel="Cached sequence length (tokens)", ylabel="MiB / sequence", xlim=(0, longest * 1.02), ylim=(0, None))
    axis.legend(title="Dots mark observed lengths", frameon=False, loc="upper left")
    save(figure, directory, "kv_cache_growth")

    figure, axes = setup_figure(3, "Matched contexts  |  parallel vs incremental logits")
    agreement = [row["consistency"] for row in cached]
    draw_bar(axes[0], names, [row["max_absolute_error"] for row in agreement],
             "Maximum absolute error", "absolute logit error", lambda n: f"{n:.2e}", log=True)
    draw_bar(axes[1], names, [row["mean_absolute_error"] for row in agreement],
             "Mean absolute error", "absolute logit error", lambda n: f"{n:.2e}", log=True)
    draw_bar(axes[2], names, [row["top1_agreement"] for row in agreement],
             "Top-1 prediction agreement", "matching predictions (%)", lambda n: f"{n:.4%}", percent=True)
    axes[2].set_ylim(0, 1.13)
    axes[2].set_yticks([0, .25, .5, .75, 1.0])
    save(figure, directory, "parallel_cache_consistency")

    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        rows = []
        for name, p, c in zip(names, full, cached):
            for mode, row in (("parallel", p), ("cache", c)):
                values = {"model": name, "mode": mode, **row["metrics"], **row["performance"]}
                if mode == "cache":
                    values.update(row["consistency"])
                    values["kv_bytes_per_token_per_sequence"] = row["kv_cache"]["decode"]["bytes_per_token_per_sequence"]
                    values["kv_bytes_end_of_decode"] = row["kv_cache"]["decode"]["logical_bytes"]
                rows.append(values)
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pythia", type=Path, help="Pythia run directory")
    parser.add_argument("distilgpt2", type=Path, help="DistilGPT2 run directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directories = [args.pythia, args.distilgpt2]
    reports = [json.loads((directory / "metrics.json").read_text(encoding="utf-8")) for directory in directories]
    args.output.mkdir(parents=True, exist_ok=True)
    plot(reports, args.output)


if __name__ == "__main__":
    main()
