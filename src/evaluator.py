"""组织完整滑窗评估、固定样本增量评估及逐元素一致性校验。"""
from dataclasses import asdict, dataclass
from itertools import batched, groupby
import hashlib
from time import perf_counter

import torch
from safetensors.torch import save_file

from src import dataset_loader, inference, metrics
from src.results_io import append_jsonl


def span_lengths(span):
    # 返回输入长度和计分目标数，两者都相同的窗口才可直接组批。
    return span.target_stop - 1 - span.input_start, span.target_stop - span.target_start


def make_batch(stream, spans, device):
    # 输入和目标均为 [B, T] 的 token ID 张量，T 分别是上下文长度和计分步数。
    # 输入止于最后一个目标的前一位，因此末尾 logit 与目标自然错开一个 token。
    inputs = torch.stack([stream.ids[s.input_start:s.target_stop - 1] for s in spans])
    targets = torch.stack([stream.ids[s.target_start:s.target_stop] for s in spans])
    return inputs.to(device), targets.to(device)


def tensor_digest(tensor):
    # 连续 CPU tensor 使用原有 dtype 的字节计算 SHA-256。
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


# 同时记录 token 与 UTF-8 字节坐标，支持复验和按字节归一化评分。
def span_record(stream, span, counts):
    return {
        **asdict(span), "target_byte_start": stream.byte_offsets[span.target_start],
        "target_byte_stop": stream.byte_offsets[span.target_stop], **asdict(counts),
    }


def score_batch(stream, spans, logits, targets):
    # 先在 logits 所在设备上评分，再将逐步结果移到 CPU 供汇总和写盘。
    nll, top5, nonfinite = metrics.score_tokens(logits, targets)
    nll, top5, nonfinite, targets = nll.cpu(), top5.cpu(), nonfinite.tolist(), targets.cpu()
    # 无故障基线遇到非有限值时中止，避免带着无效 NLL 生成汇总。
    if any(nonfinite):
        raise RuntimeError(f"Golden Run logits 中检测到 {sum(nonfinite)} 个 NaN/Inf")
    counts = [metrics.token_counts(loss, predicted, truth, stream.bytes_in(s.target_start, s.target_stop),
                                   invalid, logits.shape[-1])
              for s, loss, predicted, truth, invalid in zip(spans, nll, top5, targets, nonfinite)]
    return counts, nll, top5, targets


def reset_peak(device):
    inference.synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    # allocated 是张量实际分配量，reserved 含 CUDA allocator 为复用预留的空间，单位为字节。
    if device.type == "cuda":
        return {"gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {"gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None}


def evaluate_parallel(model, stream, device, settings, directory):
    spans = dataset_loader.sliding_spans(len(stream.ids), settings.context_length, settings.stride)
    aggregate = metrics.Counts()
    seconds = 0.0
    windows = 0
    reset_peak(device)
    with (directory / "parallel_windows.jsonl").open("w", encoding="utf-8") as file:
        # 相邻同长度的窗口可合为批次，首尾批次分别运行，保持每个窗口的独立位置编码。
        for (_, predict_count), group in groupby(spans, key=span_lengths):
            for batch in batched(group, settings.batch_size):
                inputs, targets = make_batch(stream, batch, device)
                inference.synchronize(device)
                # 同步前后再取时间，统计实际 forward 耗时，排除评分和文件写入。
                started = perf_counter()
                logits = inference.parallel(model, inputs, predict_count)
                inference.synchronize(device)
                seconds += perf_counter() - started
                counts, target_nll, top5, _ = score_batch(stream, batch, logits, targets)
                del logits
                for span, count, loss, predictions in zip(batch, counts, target_nll, top5):
                    append_jsonl(file, {
                        **span_record(stream, span, count), "target_nll_sha256": tensor_digest(loss),
                        "top5_sha256": tensor_digest(predictions),
                    })
                    aggregate += count
                    windows += 1
    # 除首 token 外，每个目标应被计分一次，字节覆盖量也应相符。
    if aggregate.tokens != len(stream.ids) - 1 or aggregate.target_bytes != stream.bytes_in(1, len(stream.ids)):
        raise RuntimeError("滑动窗口的目标覆盖范围错误")
    return {"metrics": aggregate.summary(), "performance": {
        "windows": windows, "forward_seconds": seconds, "target_tokens_per_second": aggregate.tokens / seconds,
        **peak(device),
    }}


@dataclass
class Agreement:
    # tokens 按预测位置计数，elements 按位置 × 词表大小计数。
    tokens: int = 0
    elements: int = 0
    top1_matches: int = 0
    elements_outside_tolerance: int = 0
    absolute_error_sum: float = 0.0
    max_absolute_error: float = 0.0
    max_target_nll_error: float = 0.0

    def add(self, other):
        self.tokens += other.tokens
        self.elements += other.elements
        self.top1_matches += other.top1_matches
        self.elements_outside_tolerance += other.elements_outside_tolerance
        self.absolute_error_sum += other.absolute_error_sum
        self.max_absolute_error = max(self.max_absolute_error, other.max_absolute_error)
        self.max_target_nll_error = max(self.max_target_nll_error, other.max_target_nll_error)

    def summary(self):
        return {**asdict(self), "top1_agreement": self.top1_matches / self.tokens,
                "mean_absolute_error": self.absolute_error_sum / self.elements,
                "allclose": self.elements_outside_tolerance == 0}


def compare_logits(reference, cached, reference_top1, cached_top1, reference_nll, cached_nll, settings):
    # 对完整词表逐元素校验；top-1 和目标 NLL 另计，便于解释近似并列项。
    # reference 是并行路径，越限条件为 |增量 − 并行| > atol + rtol × |并行|。
    reference = reference.float()
    difference = (cached.float() - reference).abs()
    bound = settings.atol + settings.rtol * reference.abs()
    return Agreement(
        tokens=reference_top1.numel(), elements=difference.numel(),
        top1_matches=int((reference_top1 == cached_top1).sum()),
        elements_outside_tolerance=int((difference > bound).sum()),
        absolute_error_sum=difference.double().sum().item(),
        max_absolute_error=difference.max().item(),
        max_target_nll_error=(reference_nll - cached_nll).abs().max().item(),
    )


def evaluate_cached(model, stream, device, settings, directory, save_logits=False, hook=None):
    # 每个样本编号对应本次固定抽样序列中的位置，可与起点、目标 ID 一起复验。
    spans = dataset_loader.sampled_spans(len(stream.ids), settings.prefill_length,
                                        settings.decode_steps, settings.sample_count, settings.seed)
    aggregate, parallel_aggregate = metrics.Counts(), metrics.Counts()
    agreement = Agreement()
    prefill_seconds = decode_seconds = 0.0
    gpu_peak = prefill_layout = decode_layout = None
    if save_logits:
        (directory / "logits").mkdir()
    with (directory / "cache_samples.jsonl").open("w", encoding="utf-8") as file:
        for batch in batched(enumerate(spans), settings.batch_size):
            sample_ids, batch_spans = zip(*batch)
            inputs, targets = make_batch(stream, batch_spans, device)
            # 在增量推理前重置峰值，并在并行对照前读取，避免混入并行路径的显存用量。
            reset_peak(device)
            decoded = inference.incremental(model, inputs, settings.prefill_length, sample_ids,
                                            inspect=sample_ids[0] == 0, hook=hook)
            observed = peak(device)
            # 首批保存缓存形状，后续批次仅更新整个增量评估的显存峰值。
            if gpu_peak is None:
                gpu_peak = observed
                prefill_layout, decode_layout = decoded.prefill_cache, decoded.decode_cache
            elif device.type == "cuda":
                gpu_peak = {key: max(gpu_peak[key], value) for key, value in observed.items()}
            prefill_seconds += decoded.prefill_seconds
            decode_seconds += decoded.decode_seconds

            # 对照使用相同的一段输入、相同的相对位置和目标，不混用全量滑窗。
            parallel_logits = inference.parallel(model, inputs, settings.decode_steps)
            counts, nll, top5, ids = score_batch(stream, batch_spans, decoded.logits, targets)
            parallel_counts, parallel_nll, parallel_top5, _ = score_batch(stream, batch_spans, parallel_logits, targets)
            cpu_logits = decoded.logits.cpu().contiguous()
            for i, (sample_id, span) in enumerate(batch):
                comparison = compare_logits(parallel_logits[i], decoded.logits[i], parallel_top5[i, :, 0],
                                            top5[i, :, 0], parallel_nll[i], nll[i], settings)
                # 保存原 dtype 的 logits 指纹支持位级复验。分布对照可以选择额外保存全量 logits。
                row = {
                    "sample_id": sample_id, **span_record(stream, span, counts[i]),
                    "target_ids": ids[i].tolist(), "top5_ids": top5[i].tolist(), "target_nll": nll[i].tolist(),
                    "logits_sha256": tensor_digest(cpu_logits[i]),
                    "parallel_top1": parallel_top5[i, :, 0].tolist(),
                    "parallel_target_nll": parallel_nll[i].tolist(),
                    "consistency": comparison.summary(),
                }
                if save_logits:
                    name = f"logits/{sample_id:05d}.safetensors"
                    save_file({"logits": cpu_logits[i]}, directory / name)
                    row["logits_file"] = name
                append_jsonl(file, row)
                aggregate += counts[i]
                parallel_aggregate += parallel_counts[i]
                agreement.add(comparison)
            del parallel_logits, decoded
    return {
        "metrics": aggregate.summary(), "matched_parallel_metrics": parallel_aggregate.summary(),
        "consistency": {"atol": settings.atol, "rtol": settings.rtol, **agreement.summary()},
        "performance": {
            "prefill_seconds": prefill_seconds, "decode_seconds": decode_seconds,
            "decode_tokens_per_second": aggregate.tokens / decode_seconds,
            "decode_batches": (settings.sample_count + settings.batch_size - 1) // settings.batch_size,
            **gpu_peak,
        },
        "kv_cache": {"prefill": prefill_layout, "decode": decode_layout},
    }
