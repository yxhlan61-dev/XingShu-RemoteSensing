"""累计逐 token 损失，并提供对照 Golden Run 的容错评价指标。"""
from dataclasses import asdict, dataclass
import math

import torch
from torch.nn import functional as F


@dataclass
class Counts:
    tokens: int = 0
    target_bytes: int = 0
    nll_sum: float = 0.0
    top1_hits: int = 0
    top5_hits: int = 0
    nonfinite_logits: int = 0
    logits_elements: int = 0

    # 聚合原始计数，最终指标按总 token 或总字节归一化。
    def __iadd__(self, other):
        for field, value in asdict(other).items():
            setattr(self, field, getattr(self, field) + value)
        return self

    def summary(self):
        if self.tokens == 0 or self.target_bytes == 0:
            raise ValueError("评价范围没有有效目标")
        # 先合计目标的 NLL，再按 token 算 PPL、按同一范围的字节算 BPB。
        mean = self.nll_sum / self.tokens
        return {**asdict(self), "nll": mean, "perplexity": math.exp(mean),
                "bits_per_byte": self.nll_sum / math.log(2) / self.target_bytes,
                "top1_accuracy": self.top1_hits / self.tokens,
                "top5_accuracy": self.top5_hits / self.tokens,
                "nan_inf_rate": self.nonfinite_logits / self.logits_elements}


def score_tokens(logits, targets):
    # [B, T, V] 的 logits 与 [B, T] 真实下一 token 一一对应，统一在 FP32 上计算 NLL。
    values = logits.float()
    # 交叉熵把样本与时间两轴临时展平，随后还原逐 token 的 NLL。
    nll = F.cross_entropy(values.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
    top5 = values.topk(5, dim=-1).indices
    nonfinite = (~values.isfinite()).sum(dim=(-1, -2))
    # 输出形状依次为 [B, T]、[B, T, 5]、[B]。
    return nll, top5, nonfinite


def token_counts(nll, predictions, targets, target_bytes, nonfinite, vocab):
    # 将单个窗口的预测汇成计数，NaN/Inf 的分母为目标数 × 词表大小。
    return Counts(tokens=targets.numel(), target_bytes=target_bytes,
                  nll_sum=nll.double().sum().item(), top1_hits=(predictions[:, 0] == targets).sum().item(),
                  top5_hits=(predictions == targets[:, None]).any(dim=-1).sum().item(),
                  nonfinite_logits=nonfinite, logits_elements=targets.numel() * vocab)


def check_comparable(golden, measurement):
    # 形状校验防止隐式广播。调用方需先按样本和位置对齐两组输入。
    if golden.shape != measurement.shape or golden.numel() == 0:
        raise ValueError("对照张量须配对且非空")


def kl_divergence(golden_logits, measured_logits):
    """返回逐目标 KL(golden ‖ measured)，输入 logits 的最后一维为词表。"""
    check_comparable(golden_logits, measured_logits)
    golden = golden_logits.float().log_softmax(dim=-1)
    measured = measured_logits.float().log_softmax(dim=-1)
    contributions = golden.exp() * (golden - measured)
    # Golden 中被屏蔽的项概率为 0，按 KL 的定义将其贡献置零。
    return contributions.masked_fill(golden.isneginf(), 0).sum(dim=-1).clamp_min(0)


def token_flip_rate(golden_top1, measured_top1):
    check_comparable(golden_top1, measured_top1)
    # 统计注入前后预测 ID 改变的比例，命中情况另按真实目标统计。
    return (golden_top1 != measured_top1).double().mean().item()


def ppl_degradation(golden_ppl, measured_ppl):
    if golden_ppl <= 0 or measured_ppl <= 0:
        raise ValueError("PPL 应为正")
    # relative 为无量纲比例，例如 0.05 表示 PPL 增加 5%。
    return {"absolute": measured_ppl - golden_ppl, "relative": measured_ppl / golden_ppl - 1}


def nan_inf_rate(tensor):
    if tensor.numel() == 0:
        raise ValueError("数值异常率需要非空张量")
    return (~tensor.isfinite()).sum().item() / tensor.numel()
