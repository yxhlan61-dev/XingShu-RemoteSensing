"""DistilGPT2 的 BF16 K Cache 按 token 位置全地址逐位遍历。"""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch

from experiments.kv_faults import ANCHOR_EVENT, ANCHOR_LAYER, PREFILL, TOTAL
from src.dataset_loader import load_split, sampled_spans
from src.kv_cache import CacheView
from src.model_loader import architecture, choose_device, configure_runtime, load_model, runtime_info
from src.results_io import write_json
from src.settings import ROOT, Settings, read_config
from src.storage_faults import flip_storage


WINDOW_COUNT = 8
HORIZON = 16
CACHE_POSITIONS = (1, 2, 16, 32, 64, 96, 128, 144)
BITS = 16


def clean_prefix(model, inputs):
    # 与原实验一致，Prefill 分块到 2、64、128，随后逐 token 推进到注入边界。
    cache, start = None, 0
    for stop in (2, 64, PREFILL, *range(PREFILL + 1, ANCHOR_EVENT + 1)):
        cache = model(input_ids=inputs[:, start:stop], past_key_values=cache,
                      use_cache=True, logits_to_keep=1).past_key_values
        if CacheView(cache).length != stop:
            raise RuntimeError(f"无故障缓存长度应为 {stop}")
        start = stop
    return cache


def repeated_cache(snapshot, batch_size):
    # DynamicLayer 在追加时通过 cat 分配新张量。注入前先让未修改的前缀按批次广播。
    cache = deepcopy(snapshot)
    for layer in cache.layers:
        layer.keys = layer.keys.expand(batch_size, -1, -1, -1)
        layer.values = layer.values.expand(batch_size, -1, -1, -1)
    return cache


def suffix_logits(model, inputs, cache):
    # Teacher forcing 每次送入一个真实 token。输出预测紧接该输入的下一个 token。
    for token in inputs.split(1, dim=1):
        output = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        yield output.logits[:, 0]


def golden_steps(model, inputs, targets, snapshot):
    references = []
    cache = repeated_cache(snapshot, inputs.shape[0])
    for logits, target in zip(suffix_logits(model, inputs, cache), targets):
        first = logits[:1]
        if not torch.equal(logits, first.expand_as(logits)) or not bool(first.isfinite().all()):
            raise RuntimeError("同批干净序列的预测必须一致且有限")
        log_probability = first.float().log_softmax(-1)
        references.append((log_probability, log_probability.exp(), first.argmax(-1),
                           log_probability[:, target]))
    return references


def evaluate(model, inputs, targets, cache, golden, keep_steps=False):
    # 每行只评估一个故障。逐步结果可用于在 K/V 同时有效的目标上配对比较。
    shape = (inputs.shape[0], HORIZON, 4) if keep_steps else (inputs.shape[0], 4)
    stats = torch.zeros(shape, device=inputs.device, dtype=torch.float64)
    for step, (logits, target, (log_p, p, first, gold_log_target)) in enumerate(zip(
        suffix_logits(model, inputs, cache), targets, golden
    )):
        finite = logits.isfinite().all(dim=-1)
        log_q = logits.float().log_softmax(-1)
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0)
        delta = gold_log_target - log_q[:, target]
        values = torch.stack((finite, kl, logits.argmax(-1).ne(first), delta), dim=-1)
        masked = torch.where(finite.unsqueeze(-1), values, 0)
        if keep_steps:
            stats[:, step] = masked
        else:
            stats += masked
    if not bool(stats.isfinite().all()):
        raise RuntimeError("有效位置出现不可表示的统计量")
    return stats.cpu().numpy()


def prepare_window(model, sequence, batch_size):
    snapshot = clean_prefix(model, sequence[:ANCHOR_EVENT].unsqueeze(0))
    from_token = ANCHOR_EVENT
    inputs = sequence[from_token:from_token + HORIZON].expand(batch_size, -1).contiguous()
    targets = sequence[from_token + 1:from_token + HORIZON + 1]
    golden = golden_steps(model, inputs, targets, snapshot)
    # 干净前缀及后缀分布在该窗口的所有注入位置之间共享。
    return snapshot, inputs, targets, golden


def sweep_window(model, window, cache_token, *, kind="key", bits=range(BITS), keep_steps=False):
    # 地址轴按 head × head_dim 展平。缓存位置参数从 0 开始。
    snapshot, inputs, targets, golden = window
    batch_size = inputs.shape[0]
    tensor = CacheView(snapshot).tensor(ANCHOR_LAYER, kind)
    if tensor.dtype != torch.bfloat16 or (tensor.shape[1], tensor.shape[3]) != (12, 64):
        raise RuntimeError(f"预期 DistilGPT2 BF16 缓存 [1,12,S,64]，收到 {tensor.shape} / {tensor.dtype}")
    original = tensor[0, :, cache_token, :].view(torch.int16).reshape(-1)
    addresses = torch.arange(original.numel(), device=inputs.device)
    if addresses.numel() % batch_size:
        raise ValueError("批大小必须整除 768，保证每个试验及其基线使用相同批次形状")
    rows = torch.arange(batch_size, device=inputs.device)
    metrics_shape = (HORIZON, 4) if keep_steps else (4,)
    measured = np.empty((len(bits), addresses.numel(), *metrics_shape), dtype=np.float64)
    damaged_words = np.empty((len(bits), addresses.numel()), dtype=np.uint16)
    member = "keys" if kind == "key" else "values"
    for bit_index, bit in enumerate(bits):
        for start in range(0, addresses.numel(), batch_size):
            part = slice(start, start + batch_size)
            flat = addresses[part]
            coordinates = (rows, flat // tensor.shape[3], cache_token, flat % tensor.shape[3])
            altered, _ = flip_storage(original[part], bit, encoded=False)
            cache = repeated_cache(snapshot, batch_size)
            # 只物化要写入的缓存张量，确保每行各翻一位且彼此隔离。
            layer = cache.layers[ANCHOR_LAYER]
            writable = getattr(layer, member).contiguous()
            setattr(layer, member, writable)
            words = writable.view(torch.int16)
            words[coordinates] = altered
            # 每行只写一个 BF16 数据字，读取完整后续预测并释放该批次缓存。
            measured[bit_index, part] = evaluate(model, inputs, targets, cache, golden, keep_steps)
            damaged_words[bit_index, part] = altered.cpu().numpy().view(np.uint16)
            del words, writable, cache
    return original.cpu().numpy().view(np.uint16), damaged_words, measured


def load_experiment(batch_size, device_name):
    # 读取与上一轮相同的模型、缓存设置、WikiText 分词流和固定窗口起点。
    settings = replace(Settings(**{
        **read_config(ROOT / "configs" / "defaults.yaml"),
        **read_config(ROOT / "configs" / "distilgpt2.yaml")
    }), split="test", dtype="bf16", device=device_name, seed=42,
        batch_size=batch_size, sample_count=WINDOW_COUNT, prefill_length=PREFILL, decode_steps=TOTAL - PREFILL)
    device = choose_device(settings.device)
    configure_runtime(settings.seed)
    model, tokenizer, model_asset = load_model(settings, device)
    settings.validate(model.config.max_position_embeddings, "cache")
    stream, dataset_asset = load_split(settings.split, tokenizer)
    spans = sampled_spans(len(stream.ids), PREFILL, TOTAL - PREFILL, WINDOW_COUNT, settings.seed)
    offsets = [span.input_start for span in spans]
    config = {
        "settings": asdict(settings), "architecture": architecture(model, tokenizer),
        "environment": runtime_info(device), "model_revision": model_asset["revision"],
        "dataset_revision": dataset_asset["revision"], "input_starts": offsets,
        "layer": ANCHOR_LAYER,
        "event_after_input": ANCHOR_EVENT, "target_tokens_one_based": [ANCHOR_EVENT + 2, ANCHOR_EVENT + 1 + HORIZON],
        "horizon": HORIZON,
    }
    return model, stream, device, config


@torch.inference_mode()
def run(output, batch_size, device_name, reuse_first):
    model, stream, device, config = load_experiment(batch_size, device_name)
    offsets = config["input_starts"]
    config.update(kind="key", cache_positions_one_based=list(CACHE_POSITIONS),
                  bits=list(range(BITS)), reused_positions=[1] if reuse_first else [],
                  stats_columns=["valid_count", "kl_sum", "top1_changes", "delta_nll_sum"])
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("输出目录已有不同的配置，请更换目录")
    else:
        write_json(config_path, config)

    if reuse_first:
        previous = json.loads((reuse_first / "config.json").read_bytes())
        expected = {key: value for key, value in config.items()
                    if key not in ("cache_positions_one_based", "reused_positions")}
        if previous != {**expected, "cache_token": 0}:
            raise ValueError("首 token 的既有记录与本轮模型、窗口或运行配置不一致")

    started = perf_counter()
    windows = {}
    for position in CACHE_POSITIONS:
        position_dir = output / f"token-{position:03}"
        position_dir.mkdir(exist_ok=True)
        for index, start in enumerate(offsets):
            path = position_dir / f"window-{index:02}.npz"
            if path.is_file():
                continue
            temporary = path.with_suffix(".tmp")
            if position == 1 and reuse_first:
                copyfile(reuse_first / path.name, temporary)
            else:
                if index not in windows:
                    seq = stream.ids[start:start + ANCHOR_EVENT + HORIZON + 1].to(device)
                    windows[index] = prepare_window(model, seq, batch_size)
                original, damaged, stats = sweep_window(model, windows[index], position - 1)
                # 每个位置和窗口单独落盘，中断后沿用已完成的组合。
                with temporary.open("wb") as file:
                    np.savez_compressed(file, original=original, damaged=damaged, stats=stats)
            temporary.replace(path)
            print(f"token {position} · 窗口 {index + 1}/{WINDOW_COUNT} 完成，累计 {perf_counter() - started:.1f}s",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reuse-first", type=Path, help="沿用配置相同的首 token 完整遍历原始目录")
    args = parser.parse_args()
    if args.batch_size < 1 or 768 % args.batch_size:
        parser.error("批大小必须为 768 的正因数")
    run(args.output, args.batch_size, args.device, args.reuse_first)


if __name__ == "__main__":
    main()
