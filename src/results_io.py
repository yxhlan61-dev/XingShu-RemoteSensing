"""写入可用于重复性检查和后续逐 token 对照的实验文件。"""
import csv
import json
from pathlib import Path


def write_json(path, value):
    # 先完整写入同目录临时文件，再替换目标，避免读到半写入的 JSON。
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(file, value):
    # 每行是一个窗口或样本的完整 JSON 对象，便于流式读取逐条记录。
    file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def write_metrics(directory: Path, evaluations):
    # CSV 每行对应一种评估模式。缓存模式额外展开一致性与 K/V 容量字段。
    rows = []
    for mode, summary in evaluations.items():
        row = {"mode": mode, **summary["metrics"], **summary["performance"]}
        if mode == "cache":
            row.update(summary["consistency"])
            row["kv_cache_bytes_per_token_per_sequence"] = summary["kv_cache"]["decode"]["bytes_per_token_per_sequence"]
            row["kv_cache_prefill_bytes"] = summary["kv_cache"]["prefill"]["logical_bytes"]
            row["kv_cache_decode_bytes"] = summary["kv_cache"]["decode"]["logical_bytes"]
        rows.append(row)
    # 按首次出现的顺序取各模式的列名并集，各模式可以拥有独立字段。
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
