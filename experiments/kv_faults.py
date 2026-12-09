"""在 BF16 编码存储字上注入任意指定数据位，配对读取真实下一 token。"""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import random
from time import perf_counter

import torch

from src.dataset_loader import load_split, sampled_spans
from src.kv_cache import CacheView
from src.metrics import kl_divergence
from src.model_loader import architecture, choose_device, configure_runtime, load_model, runtime_info
from src.results_io import append_jsonl, write_json
from src.settings import ROOT, Settings, read_config
from src.storage_faults import flip_storage


EVENTS = (2, 64, 128, 144)
PREFILL = 128
TOTAL = 192
ANCHOR_LAYER = 2
ANCHOR_EVENT = 144
FOCAL_BITS = (6, 13, 14)
KINDS = ("key", "value", "weight")


def conditions(layers):
    # 逐位曲线固定层和注入时刻。选定三个位分别做逐层和逐时刻对照。
    plan = set()
    for kind in KINDS:
        plan.update((kind, ANCHOR_LAYER, bit, ANCHOR_EVENT) for bit in range(16))
        plan.update((kind, layer, bit, ANCHOR_EVENT) for layer in range(layers) for bit in FOCAL_BITS)
        plan.update((kind, ANCHOR_LAYER, bit, event) for event in EVENTS for bit in FOCAL_BITS)
    return sorted(plan)


def passes(model, inputs, start, cache, checkpoints=None):
    # Prefill 按同一组边界分块，Decode 保持每步 1 token。logits[:, i] 预测本次输入之后的 token。
    stops = [end for end in EVENTS if start < end <= PREFILL]
    stops.extend(range(max(PREFILL, start) + 1, TOTAL + 1))
    logits = []
    for stop in stops:
        output = model(input_ids=inputs[:, start:stop], past_key_values=cache,
                       use_cache=True, logits_to_keep=0)
        cache = output.past_key_values
        if CacheView(cache).length != stop:
            raise RuntimeError(f"缓存长度与已消费 token 数不符，应为 {stop}")
        logits.append(output.logits)
        if checkpoints is not None and stop in EVENTS:
            checkpoints[stop] = deepcopy(cache)
        start = stop
    return torch.cat(logits, dim=1)


def weight_at(model, layer, coordinate):
    # 两种模型统一选择注意力输出投影，坐标顺序为 (输出维, 输入维)。
    row, column = coordinate
    if model.config.model_type == "gpt_neox":
        return model.gpt_neox.layers[layer].attention.dense.weight, (row, column)
    return model.transformer.h[layer].attn.c_proj.weight, (column, row)


def cache_axes(device, coordinates):
    # coordinates 为每条序列的 (head, token, head_dim)，加上 batch 轴后作高级索引。
    values = list(zip(*coordinates))
    return (torch.arange(len(coordinates), device=device),
            *(torch.tensor(axis, device=device) for axis in values))


def score(clean, damaged, targets):
    # 词表维为最后一轴。先筛除非有限的完整分布，再在同一批有效位置上计算三个指标。
    valid = clean.isfinite().all(dim=-1) & damaged.isfinite().all(dim=-1)
    clean_good, fault_good = clean[valid], damaged[valid]
    label = targets[valid].unsqueeze(-1)
    valid_count = valid.sum(dim=1)
    packed = torch.zeros((*valid.shape, 3), dtype=torch.float64, device=clean.device)
    if clean_good.numel():
        kl = kl_divergence(clean_good, fault_good).double()
        change = clean_good.argmax(dim=-1).ne(fault_good.argmax(dim=-1)).double()
        golden_nll = -clean_good.float().log_softmax(dim=-1).gather(-1, label).flatten().double()
        fault_nll = -fault_good.float().log_softmax(dim=-1).gather(-1, label).flatten().double()
        values = torch.stack((kl, change, fault_nll - golden_nll), dim=-1)
        if not bool(values.isfinite().all()):
            raise RuntimeError("有限输出产生了不可表示的指标")
        packed[valid] = values
    return [
        {"total": clean.shape[1], "valid": count, "kl_sum": kl, "top1_changes": int(change),
         "delta_nll_sum": delta}
        for count, (kl, change, delta) in zip(valid_count.tolist(), packed.sum(dim=1).tolist())
    ]


def run_trial(model, inputs, cache, start, tensor, axes, data, value):
    # 原位写回解码后的 BF16 字。KV 使用独立快照。共享权重须在任何退出路径恢复。
    try:
        tensor[axes] = value
        return passes(model, inputs, start, cache)
    finally:
        tensor[axes] = data


@torch.inference_mode()
def run(args):
    config_name = "pythia" if args.model == "pythia-14m" else "distilgpt2"
    settings = replace(Settings(**{
        **read_config(ROOT / "configs" / "defaults.yaml"),
        **read_config(ROOT / "configs" / f"{config_name}.yaml")
    }), split=args.split, dtype="bf16", device=args.device, seed=args.sample_seed,
        batch_size=args.batch_size, sample_count=args.batches * args.batch_size,
        prefill_length=PREFILL, decode_steps=TOTAL - PREFILL)
    device = choose_device(settings.device)
    configure_runtime(settings.seed)
    model, tokenizer, model_asset = load_model(settings, device)
    info = architecture(model, tokenizer)
    settings.validate(model.config.max_position_embeddings, "cache")
    stream, dataset_asset = load_split(settings.split, tokenizer)
    spans = sampled_spans(len(stream.ids), PREFILL, TOTAL - PREFILL, settings.sample_count, settings.seed)
    plan = conditions(info["layers"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        "settings": asdict(settings), "architecture": info, "environment": runtime_info(device),
        "model_revision": model_asset["revision"], "dataset_revision": dataset_asset["revision"],
        "fault_seed": args.fault_seed, "event_after_input": EVENTS, "common_inputs": [145, 192],
        "immediate_horizon": 16, "conditions": plan, "ecc": "SECDED(22,16)",
        "storage_fault": "single payload bit", "weight_target": "attention output projection",
    })
    sampler = random.Random(args.fault_seed)
    weight_coordinates = set()
    started = perf_counter()
    with (args.output / "trials.jsonl").open("w", encoding="utf-8") as file:
        for batch in range(args.batches):
            selected = spans[batch * args.batch_size:(batch + 1) * args.batch_size]
            sequence = torch.stack([stream.ids[s.input_start:s.input_start + TOTAL + 1] for s in selected]).to(device)
            inputs, targets = sequence[:, :-1].contiguous(), sequence[:, 1:].contiguous()
            coordinates = [
                (sampler.randrange(info["attention_heads"]), sampler.randrange(2),
                 sampler.randrange(info["head_dimension"])) for _ in selected
            ]
            axes = cache_axes(device, coordinates)
            # 不同窗口批次使用不同的权重坐标，同一批的所有处理固定该权重坐标。
            width = info["hidden_size"]
            coordinate = sampler.randrange(width), sampler.randrange(width)
            while coordinate in weight_coordinates:
                coordinate = sampler.randrange(width), sampler.randrange(width)
            weight_coordinates.add(coordinate)
            snapshots = {}
            clean = passes(model, inputs, 0, None, snapshots)
            if not bool(clean.isfinite().all()):
                raise RuntimeError("同形状 BF16 无故障基线出现非有限输出")
            for kind, layer, bit, event in plan:
                cache = deepcopy(snapshots[event])
                if kind == "weight":
                    tensor, index = weight_at(model, layer, coordinate)
                else:
                    tensor, index = CacheView(cache).tensor(layer, kind), axes
                if tensor.dtype != torch.bfloat16:
                    raise RuntimeError(f"实验预期 BF16，收到 {tensor.dtype}")
                # 同宽整数视图共享原存储，读取的是 BF16 数据字的位模式。
                words = tensor.view(torch.int16)
                old = words[index].clone()
                altered, repaired = flip_storage(old, bit, encoded=True)
                if not bool(((old.to(torch.int32) ^ altered.to(torch.int32)) & 0xffff).eq(1 << bit).all()):
                    raise RuntimeError("实际写入的位模式与指定单比特不同")
                fault = run_trial(model, inputs, cache, event, words, index, old, altered)
                # 主比较复用同一组文本位置。另保留从故障后第一步起算的等长窗口。
                immediate = slice(event, event + 16)
                common = slice(144, TOTAL)
                pairs = torch.cat((clean[:, immediate], clean[:, common]), dim=1)
                observed = torch.cat((fault[:, :16], fault[:, 144 - event:]), dim=1)
                truth = torch.cat((targets[:, immediate], targets[:, common]), dim=1)
                near = score(pairs[:, :16], observed[:, :16], truth[:, :16])
                late = score(pairs[:, 16:], observed[:, 16:], truth[:, 16:])
                del fault, observed, pairs
                # 同一份模型在首批选定条件实际读入纠正后的值并重跑，其余条件逐字验证恢复。
                ecc_replayed = batch == 0 and layer == ANCHOR_LAYER and bit == 14 and event in (2, 144)
                if ecc_replayed:
                    cache = deepcopy(snapshots[event])
                    if kind != "weight":
                        words = CacheView(cache).tensor(layer, kind).view(torch.int16)
                    protected = run_trial(model, inputs, cache, event, words, index, old, repaired)
                    if not torch.equal(protected, clean[:, event:]):
                        raise RuntimeError("SECDED 恢复后的推理与同形状无故障推理不同")
                    del protected
                append_jsonl(file, {
                    "kind": kind, "layer": layer, "bit": bit, "event": event, "batch": batch,
                    "coordinates": coordinate if kind == "weight" else coordinates,
                    "input_starts": [s.input_start for s in selected],
                    "old_words": old.reshape(-1).to(torch.int32).bitwise_and(0xffff).tolist(),
                    "raw_words": altered.reshape(-1).to(torch.int32).bitwise_and(0xffff).tolist(),
                    "ecc_corrected_words": old.numel(), "ecc_replayed": ecc_replayed,
                    "immediate": near, "common": late,
                })
            file.flush()
            print(f"{args.model}: {batch+1}/{args.batches} groups, {(batch+1)*len(plan)} batches, "
                  f"{perf_counter()-started:.1f}s", flush=True)
    write_json(args.output / "completed.json", {
        "batches": args.batches, "condition_count": len(plan), "seconds": perf_counter() - started
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pythia-14m", "distilgpt2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--fault-seed", type=int, default=20261208)
    args = parser.parse_args()
    if min(args.batches, args.batch_size) < 1:
        parser.error("批次数与批大小必须为正")
    if args.output.exists():
        parser.error("输出目录已存在，请选择新目录")
    run(args)


if __name__ == "__main__":
    main()
