"""两条使用同一模型的因果推理路径。"""
from dataclasses import dataclass
from time import perf_counter

import torch

from src.kv_cache import CacheEvent, CacheHook, CacheView


def synchronize(device):
    # CUDA forward 异步执行，计时前后同步以等到对应的 GPU 工作完成。
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def parallel(model, inputs, predict_count):
    # 最后 predict_count 个输入位置的 logits 对应紧随其后的真实目标。
    return model(input_ids=inputs, use_cache=False, logits_to_keep=predict_count).logits


@dataclass
class DecodeResult:
    # logits 形状为 [批大小, Decode 步数, 词表大小]，时间字段单位为秒。
    logits: torch.Tensor
    prefill_seconds: float
    decode_seconds: float
    prefill_cache: dict | None
    decode_cache: dict | None


@torch.inference_mode()
def incremental(model, inputs, prefill, sample_ids, inspect=False, hook: CacheHook | None = None):
    # inputs 为 [批大小, Prefill 长度 + Decode 步数] 的真实 token ID。
    steps = inputs.shape[1] - prefill
    device = inputs.device
    synchronize(device)
    started = perf_counter()
    # Prefill 只用于初始化历史。第一个计分目标由后续第一个单 token forward 预测。
    output = model(input_ids=inputs[:, :prefill], use_cache=True, logits_to_keep=1)
    synchronize(device)
    prefill_seconds = perf_counter() - started
    cache = output.past_key_values
    view = CacheView(cache)
    if len(view) != model.config.num_hidden_layers or view.length != prefill:
        raise RuntimeError("Prefill 后 KV Cache 层数或长度错误")
    # 仅在请求 inspect 时提取缓存布局。Prefill 事件的 step 为 -1。
    prefill_layout = view.describe() if inspect else None
    if hook is not None:
        hook(CacheEvent("after_prefill", -1, sample_ids), view)

    logits = []
    synchronize(device)
    started = perf_counter()
    for step in range(steps):
        position = prefill + step
        # 步编号从 0 开始，before_decode 可访问当前步将要读取的历史 K/V。
        if hook is not None:
            hook(CacheEvent("before_decode", step, sample_ids), view)
        # Teacher forcing 使用真实 token。传入上一步 cache，让 Attention 读历史并追加本步 K/V。
        output = model(input_ids=inputs[:, position:position + 1],
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        view = CacheView(cache)
        if view.length != position + 1:
            raise RuntimeError(f"第 {step} 步后的 KV Cache 未增长一个 token")
        # after_decode 能访问已追加本步 K/V 的缓存。本步 logits 已经算出。
        if hook is not None:
            hook(CacheEvent("after_decode", step, sample_ids), view)
        logits.append(output.logits)
    synchronize(device)
    decode_seconds = perf_counter() - started
    decode_layout = view.describe() if inspect else None
    # 每步产出 [B, 1, V]，沿序列轴拼接后逐位置与目标对齐。
    return DecodeResult(torch.cat(logits, dim=1), prefill_seconds, decode_seconds,
                        prefill_layout, decode_layout)
