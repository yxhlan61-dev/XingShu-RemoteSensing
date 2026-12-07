"""运行 BF16 KV Cache 单比特注入，保存可逐 token 配对的原始记录。"""
import argparse
from dataclasses import asdict, replace
from itertools import batched
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from src.dataset_loader import load_split, sampled_spans
from src.evaluator import make_batch, tensor_digest
from src.inference import incremental
from src.kv_cache import CacheAddress
from src.metrics import score_tokens
from src.model_loader import architecture, choose_device, configure_runtime, load_model, runtime_info
from src.results_io import append_jsonl, write_json
from src.settings import ROOT, Settings, read_config


class BitFlip:
    """首次 Decode 前，每条批内序列只翻转自己的一个 BF16 位。"""

    def __init__(self, addresses):
        self.addresses = addresses
        self.words = None

    def __call__(self, event, cache):
        if event.phase != "before_decode" or event.step != 0:
            return
        if self.words is not None:
            raise RuntimeError("同一批次重复触发注入")

        # 每批使用同一层、同一 K/V。批次轴独立，所有下标均为零基。
        first = self.addresses[0]
        tensor = cache.tensor(first.layer, first.kind)
        if tensor.dtype != torch.bfloat16 or tensor.shape[0] != len(self.addresses):
            raise RuntimeError("注入要求 BF16 缓存且每条批内序列恰有一个地址")
        if tuple(event.sample_ids) != tuple(range(len(self.addresses))):
            raise RuntimeError("hook 的批次编号与地址表不一致")
        for lane, address in enumerate(self.addresses):
            if (address.layer, address.kind, address.batch) != (first.layer, first.kind, lane):
                raise ValueError("批次内地址必须同层同 K/V，且各占一条序列")
            if not all(0 <= index < bound for index, bound in zip(
                (address.head, address.token, address.dimension, address.bit), (*tensor.shape[1:], 16)
            )):
                raise IndexError(f"无效的缓存地址 {address}")

        axes = tuple(torch.tensor(values, device=tensor.device) for values in zip(*(
            (a.batch, a.head, a.token, a.dimension) for a in self.addresses
        )))
        # 同宽 view 共享 K/V 存储。符号位掩码用 int16 的 -32768 表示。
        words = tensor.view(torch.int16)
        before = words[axes]
        mask = torch.tensor([1 << a.bit if a.bit < 15 else -32768 for a in self.addresses],
                            dtype=torch.int16, device=tensor.device)
        words[axes] = before ^ mask
        pairs = torch.stack((before, words[axes]), dim=1).tolist()
        self.words = [(old & 0xffff, new & 0xffff) for old, new in pairs]
        if any(old ^ new != 1 << a.bit for a, (old, new) in zip(self.addresses, self.words)):
            raise RuntimeError("实际位模式变化不符合单比特翻转计划")


def sample_address(randomizer, shape, layer, kind):
    # shape 为 [B, head, Prefill token, head_dim]，先抽逻辑元素再设置实验位。
    head, token, dimension = (randomizer.randrange(bound) for bound in shape[1:])
    return CacheAddress(layer, kind, head, token, dimension, bit=0)


def predictions(logits, targets):
    # 一个位置只要有非有限 logit，就标为无效。JSONL 用 null 表示缺失评分。
    nll, top5, _ = score_tokens(logits, targets)
    invalid = (~logits.isfinite()).sum(dim=-1).tolist()
    return [
        {
            "top1": [None if bad else token for token, bad in zip(ids, counts)],
            "nll": [None if bad else loss for loss, bad in zip(losses, counts)],
            "nonfinite_logits": counts,
        }
        for ids, losses, counts in zip(top5[:, :, 0].tolist(), nll.tolist(), invalid)
    ]


def batch_plan(stage, sample_count, batch_size, layers, conditions):
    if stage in ("smoke", "screen"):
        bits = (0, 14, 15) if stage == "smoke" else tuple(range(16))
        layer_range = range(1) if stage == "smoke" else range(layers)
        for sample in range(sample_count):
            variants = [(layer, kind, bits) for layer in layer_range for kind in ("key", "value")]
            yield (sample,) * len(bits), len(bits), variants
        return

    # 尾批复制最后一个输入来保持批次形状，补齐的序列不进入统计。
    for samples in batched(range(sample_count), batch_size):
        padded = samples + (samples[-1],) * (batch_size - len(samples))
        yield padded, len(samples), [(layer, kind, (bit,) * batch_size) for layer, kind, bit in conditions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "screen", "confirm"), required=True)
    parser.add_argument("--model", choices=("pythia-14m", "distilgpt2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, help="confirm 阶段所用的冻结条件 JSON")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--fault-seed", type=int, default=20261207)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if bool(args.conditions) != (args.stage == "confirm"):
        parser.error("只有 confirm 阶段必须提供 --conditions")
    count = {"smoke": 2, "screen": 12, "confirm": 100}[args.stage]
    batch_size = 3 if args.stage == "smoke" else 16
    model_config = "pythia" if args.model == "pythia-14m" else args.model
    settings = Settings(**{
        **read_config(ROOT / "configs/defaults.yaml"),
        **read_config(ROOT / "configs" / f"{model_config}.yaml"),
        "split": "test" if args.stage == "confirm" else "validation",
        "dtype": "bf16", "device": args.device, "seed": args.sample_seed, "sample_count": count,
        "batch_size": batch_size, "prefill_length": 128, "decode_steps": 64,
    })
    conditions = []
    if args.conditions:
        conditions = [tuple(row) for row in json.loads(args.conditions.read_text(encoding="utf-8"))]
        if not conditions or len(set(conditions)) != len(conditions):
            parser.error("冻结条件必须非空且唯一")

    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    device = choose_device(settings.device)
    configure_runtime(settings.seed)
    model, tokenizer, model_asset = load_model(settings, device)
    info = architecture(model, tokenizer)
    settings.validate(model.config.max_position_embeddings, "cache")
    for layer, kind, bit in conditions:
        if not (0 <= layer < info["layers"] and kind in ("key", "value") and 0 <= bit < 16):
            parser.error(f"无效的冻结条件 {(layer, kind, bit)}")
    stream, dataset_asset = load_split(settings.split, tokenizer)
    spans = sampled_spans(len(stream.ids), settings.prefill_length, settings.decode_steps, count, settings.seed)
    config = {
        "settings": asdict(settings), "stage": args.stage, "fault_seed": args.fault_seed,
        "conditions": conditions, "environment": runtime_info(device), "architecture": info,
        "model_revision": model_asset["revision"], "dataset_revision": dataset_asset["revision"],
        "corpus_sha256": stream.text_sha256, "fault_phase": "before_decode", "fault_step": 0,
    }
    write_json(directory / "config.json", config)

    blocks = batch_plan(args.stage, count, batch_size, info["layers"], conditions)
    randomizer = random.Random(args.fault_seed)
    processed = 0
    # 两份记录以 (block, lane) 配对，输入起点与目标 ID 在同一次 forward 配置中固定。
    with (directory / "baseline.jsonl").open("w", encoding="utf-8") as baseline_file, (
        directory / "trials.jsonl"
    ).open("w", encoding="utf-8") as trial_file:
        for block, (sample_ids, valid_lanes, variants) in enumerate(blocks):
            inputs, targets = make_batch(stream, [spans[index] for index in sample_ids], device)
            lanes = tuple(range(len(sample_ids)))
            clean = incremental(model, inputs, settings.prefill_length, lanes, inspect=block == 0)
            before = predictions(clean.logits, targets)
            if any(any(row["nonfinite_logits"]) for row in before):
                raise RuntimeError("BF16 无故障基线出现非有限 logits")
            if block == 0:
                shape = clean.prefill_cache["layers"][0]["key"]["shape"]
                if clean.decode_cache["sequence_length"] != sum((settings.prefill_length, settings.decode_steps)):
                    raise RuntimeError("Decode 缓存长度不符")
                original = tensor_digest(clean.logits.cpu())
                sham = incremental(model, inputs, settings.prefill_length, lanes, hook=lambda event, cache: None)
                control = {
                    "clean_logits_sha256": original, "sham_logits_sha256": tensor_digest(sham.logits.cpu()),
                    "prefill_cache": clean.prefill_cache, "decode_cache": clean.decode_cache,
                }
                control["sham_identical"] = control["clean_logits_sha256"] == control["sham_logits_sha256"]
                write_json(directory / "control.json", control)
                if not control["sham_identical"]:
                    raise RuntimeError("无操作 hook 与无故障基线的 logits 不一致")
                del sham
            del clean
            target_rows = targets.tolist()
            for lane in range(valid_lanes):
                sample = sample_ids[lane]
                append_jsonl(baseline_file, {"block": block, "lane": lane, "sample": sample,
                                            **asdict(spans[sample]), "target_ids": target_rows[lane], **before[lane]})
            # 各 bit 共用元素地址。confirm 的指数位、符号位和尾数对照也复用地址。
            elements = {}
            for layer, kind, bits in variants:
                addresses = []
                for lane, (sample, bit) in enumerate(zip(sample_ids, bits)):
                    key = sample, layer, kind
                    if key not in elements:
                        elements[key] = sample_address(randomizer, shape, layer, kind)
                    addresses.append(replace(elements[key], batch=lane, bit=bit))
                injector = BitFlip(addresses)
                corrupted = incremental(model, inputs, settings.prefill_length, lanes, hook=injector)
                after = predictions(corrupted.logits, targets)
                for lane in range(valid_lanes):
                    old, new = injector.words[lane]
                    append_jsonl(trial_file, {"block": block, "lane": lane, "sample": sample_ids[lane],
                                             **asdict(addresses[lane]), "before_word": old, "after_word": new,
                                             **after[lane]})
                processed += valid_lanes
                del corrupted
            baseline_file.flush()
            trial_file.flush()
            print(f"{args.model} {args.stage}: block {block + 1}, trials {processed}, {perf_counter()-started:.1f}s",
                  flush=True)
    write_json(directory / "completed.json", {"trials": processed, "elapsed_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
