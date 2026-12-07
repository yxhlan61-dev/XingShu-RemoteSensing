"""使用项目内的原始模型权重和分词器，固定可复现实验设置。"""
import platform
import random

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.settings import local_asset

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def choose_device(requested):
    # auto 在 CUDA 不可用时回退 CPU，显式请求 CUDA 时检查设备是否可用。
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求了 CUDA，但 PyTorch 未检测到可用 CUDA")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("设备选项支持 auto、cpu、cuda 或 cuda:<编号>")
    return device


def configure_runtime(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    # 将默认 FP32 运算与 TF32 区分开，便于跨运行分析 logits 差异。
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"


def load_model(settings, device):
    directory, manifest = local_asset(settings.model)
    # 在加载权重前验证 CUDA 对 BF16 的支持。
    if settings.dtype == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"{device} 不支持 BF16")
    # 两个模型都按本地目录加载；safetensors 保留发行版全部推理参数。
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, dtype=DTYPES[settings.dtype],
        attn_implementation=settings.attention,
    ).to(device).eval()
    # eval() 关闭 Dropout 等训练期行为。清单随结果存档，便于定位模型版本。
    return model, tokenizer, manifest


# 记录复验所需的软件版本、设备及 FP32 矩阵运算精度设置。
def runtime_info(device):
    return {
        "python": platform.python_version(), "pytorch": torch.__version__,
        "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "device": str(device), "platform": platform.platform(),
        "fp32_matmul_precision": torch.backends.cuda.matmul.fp32_precision,
    }


def architecture(model, tokenizer):
    # 将 GPT-NeoX 与 GPT-2 的配置字段统一成报告使用的架构信息。
    config = model.config
    return {
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "layers": config.num_hidden_layers,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "weights_dtype": str(model.dtype),
        "hidden_size": config.hidden_size,
        "ffn_size": (config.intermediate_size if config.model_type == "gpt_neox"
                     else config.n_inner or 4 * config.hidden_size),
        "attention_heads": config.num_attention_heads,
        "head_dimension": config.hidden_size // config.num_attention_heads,
        "vocab_size": config.vocab_size,
        "tokenizer_size": len(tokenizer),
        "max_positions": config.max_position_embeddings,
        "attention_implementation": config._attn_implementation,
        "parallel_residual": config.model_type == "gpt_neox" and config.use_parallel_residual,
        "tied_embeddings": config.tie_word_embeddings,
    }
