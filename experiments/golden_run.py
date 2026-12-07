"""执行 WikiText-2-Raw 并行/增量推理，保存 Golden Run 原始记录。"""
import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
import sys

from src.dataset_loader import load_split
from src.evaluator import evaluate_cached, evaluate_parallel
from src.model_loader import architecture, choose_device, configure_runtime, load_model, runtime_info
from src.results_io import write_json, write_metrics
from src.settings import ROOT, Settings, read_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--config", type=Path, help="模型 YAML 配置，可覆盖 configs/defaults.yaml")
    selection.add_argument("--model", choices=("pythia-14m", "distilgpt2"))
    parser.add_argument("--mode", choices=("all", "parallel", "cache"), default="all")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict-consistency", action=argparse.BooleanOptionalAction,
                        help="逐元素比较越限时返回非零退出码，默认仅 FP32 启用")
    parser.add_argument("--save-logits", action="store_true", help="将缓存模式的逐样本输出 logits 另存为 safetensors")
    options = {
        "dtype": {"choices": ["fp32", "fp16", "bf16"]},
        "split": {"choices": ["train", "validation", "test"]},
        "attention": {"choices": ["sdpa", "eager"]},
        "device": {"help": "auto、cpu、cuda 或 cuda:<编号>"},
    }
    # 从 Settings 生成命令行选项，参数类型与配置字段保持一致。
    for field in fields(Settings):
        if field.name != "model":
            parser.add_argument("--" + field.name.replace("_", "-"), type=field.type,
                                **options.get(field.name, {}))
    args = parser.parse_args()
    config = args.config or ROOT / ("configs/distilgpt2.yaml" if args.model == "distilgpt2" else "configs/pythia.yaml")
    # 配置优先级从低到高为默认 YAML、模型 YAML、显式传入的命令行参数。
    values = {**read_config(ROOT / "configs/defaults.yaml"), **read_config(config)}
    values.update({field.name: getattr(args, field.name) for field in fields(Settings)
                   if getattr(args, field.name) is not None})
    return args, Settings(**values)


def main():
    args, settings = parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = args.output or ROOT / "results" / f"{settings.model}-{timestamp}"
    # 每次运行建立独立目录。路径已存在时报错，避免覆盖上一轮的实验记录。
    directory.mkdir(parents=True, exist_ok=False)
    # 严格模式影响一致性校验的退出码。默认只对 FP32 启用，也可由命令行覆盖。
    strict = settings.dtype == "fp32" if args.strict_consistency is None else args.strict_consistency
    config = {**asdict(settings), "mode": args.mode, "save_logits": args.save_logits, "strict_consistency": strict}
    # 在模型加载前落盘最终配置，便于复现中途失败的运行。
    write_json(directory / "config.json", config)
    result = {"config": config, "evaluations": {}}
    try:
        device = choose_device(settings.device)
        configure_runtime(settings.seed)
        result["environment"] = runtime_info(device)
        model, tokenizer, result["model_asset"] = load_model(settings, device)
        result["architecture"] = architecture(model, tokenizer)
        settings.validate(model.config.max_position_embeddings, args.mode)
        stream, result["dataset_asset"] = load_split(settings.split, tokenizer)
        # 记录原始文本指纹及分词后的规模，用于核对复验是否使用相同语料。
        result["corpus"] = {"rows": stream.rows, "text_sha256": stream.text_sha256,
                            "token_count": len(stream.ids), "utf8_bytes": stream.byte_offsets[-1]}
        print(f"{settings.model} {device} {settings.dtype}: {len(stream.ids):,} tokens", flush=True)
        # 全量滑窗覆盖整个 split。Cache 模式对固定样本做增量推理及同样本并行对照。
        evaluations = result["evaluations"]
        if args.mode in ("all", "parallel"):
            evaluations["parallel"] = evaluate_parallel(model, stream, device, settings, directory)
            print(f"Parallel PPL {evaluations['parallel']['metrics']['perplexity']:.5f}", flush=True)
        if args.mode in ("all", "cache"):
            evaluations["cache"] = evaluate_cached(model, stream, device, settings, directory, args.save_logits)
            print(f"Cache PPL {evaluations['cache']['metrics']['perplexity']:.5f}, "
                  f"allclose={evaluations['cache']['consistency']['allclose']}", flush=True)
        result["status"] = "complete"
        write_metrics(directory, evaluations)
    # 保存已经完成的阶段和错误信息，并继续抛出异常供终端定位。
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(directory / "metrics.json", result)
        raise
    write_json(directory / "metrics.json", result)
    print(directory, flush=True)
    # 即使容差校验失败也保存实测结果，供诊断和设置不同精度的容差。
    return int(strict and "cache" in evaluations and not evaluations["cache"]["consistency"]["allclose"])


if __name__ == "__main__":
    sys.exit(main())
