"""比较两次相同配置的 Golden Run，逐项校验可重复的结果。"""
import argparse
import hashlib
import json
from pathlib import Path

from src.results_io import write_json

RECORDS = {"parallel": "parallel_windows.jsonl", "cache": "cache_samples.jsonl"}


def verify(first, second):
    original = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    repeat = json.loads((second / "metrics.json").read_text(encoding="utf-8"))
    if original["status"] != "complete" or repeat["status"] != "complete":
        raise ValueError("两次实验都必须完成")
    if original["evaluations"].keys() != repeat["evaluations"].keys():
        raise ValueError("两次实验的推理模式不同")
    matched = {key: original[key] == repeat[key]
               for key in ("config", "environment", "architecture", "model_asset", "dataset_asset", "corpus")}
    records = {}
    for mode in original["evaluations"]:
        baseline = original["evaluations"][mode]
        confirmation = repeat["evaluations"][mode]
        for key in baseline.keys() - {"performance"}:
            matched[f"{mode}.{key}"] = baseline[key] == confirmation.get(key)
        name = RECORDS[mode]
        checksums = []
        for directory in (first, second):
            with (directory / name).open("rb") as file:
                checksums.append(hashlib.file_digest(file, "sha256").hexdigest())
        records[name] = {"first_sha256": checksums[0], "repeat_sha256": checksums[1],
                         "identical": checksums[0] == checksums[1]}
    return {"first": str(first), "repeat": str(second), "matches": matched, "records": records,
            "passed": all(matched.values()) and all(record["identical"] for record in records.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.first, args.repeat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f"Reproducibility passed={result['passed']}: {args.output}")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
