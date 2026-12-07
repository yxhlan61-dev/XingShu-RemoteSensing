"""统一访问 Transformers Cache，提供缓存坐标和后续实验的挂钩。"""
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

# 用同宽整数视图读浮点数的原始位模式，此处的 dtype 映射不做数值转换。
INTEGER_VIEWS = {torch.float32: torch.int32, torch.float16: torch.int16,
                 torch.bfloat16: torch.int16}


@dataclass(frozen=True)
class CacheAddress:
    # 各坐标从 0 开始。bit 是元素位模式中的位编号，batch 为批次内序列下标。
    layer: int
    kind: Literal["key", "value"]
    head: int
    token: int
    dimension: int
    bit: int
    batch: int = 0


class CacheView:
    def __init__(self, cache):
        # 原样持有缓存容器，兼容新版 Cache 对象和旧版逐层 (K, V) 元组。
        if hasattr(cache, "layers") and hasattr(cache, "get_seq_length"):
            self._native = cache
        elif isinstance(cache, tuple):
            self._native = cache
        else:
            raise TypeError(f"不支持的 KV Cache 容器 {type(cache).__name__}")

    def __len__(self):
        return len(self._native)

    @property
    def length(self):
        if isinstance(self._native, tuple):
            return self.tensor(0, "key").shape[-2]
        return self._native.get_seq_length()

    def tensor(self, layer, kind):
        if kind not in ("key", "value"):
            raise ValueError(f"无效的 K/V 类型 {kind}")
        if not 0 <= layer < len(self):
            raise IndexError(f"KV 层下标越界 {layer}")
        if isinstance(self._native, tuple):
            tensor = self._native[layer][0 if kind == "key" else 1]
        else:
            item = self._native.layers[layer]
            tensor = item.keys if kind == "key" else item.values
        # 返回实时张量，逻辑轴为 [batch, head, token, head_dim]，避免转换时复制缓存。
        if tensor is None or tensor.ndim != 4:
            raise ValueError(f"第 {layer} 层 {kind} 缓存尚未初始化或形状不受支持")
        return tensor

    def read_bit(self, address):
        tensor = self.tensor(address.layer, address.kind)
        coordinate = (address.batch, address.head, address.token, address.dimension)
        if not all(0 <= index < size for index, size in zip(coordinate, tensor.shape)):
            raise IndexError(f"KV 元素下标越界 {coordinate}，形状 {tuple(tensor.shape)}")
        if not 0 <= address.bit < tensor.element_size() * 8:
            raise IndexError(f"KV 元素位下标越界 {address.bit}")
        # 按原 dtype 的整数位模式读取，bit 0 对应最低有效位。
        encoded = tensor[coordinate].reshape(1).view(INTEGER_VIEWS[tensor.dtype]).item()
        return (encoded >> address.bit) & 1

    def describe(self):
        # 统计各层 K/V 有效元素字节数。每序列每 token 的用量按 head × head_dim 计算。
        layers = []
        for layer in range(len(self)):
            entry = {"layer": layer}
            for kind in ("key", "value"):
                tensor = self.tensor(layer, kind)
                if tensor.shape[-2] != self.length:
                    raise ValueError(f"第 {layer} 层 {kind} 的序列轴与缓存长度不一致")
                entry[kind] = {
                    "shape": list(tensor.shape), "strides": list(tensor.stride()),
                    "dtype": str(tensor.dtype), "device": str(tensor.device),
                    "bytes": tensor.numel() * tensor.element_size(),
                    "bytes_per_token_per_sequence": tensor.shape[1] * tensor.shape[3] * tensor.element_size(),
                }
            layers.append(entry)
        return {
            "cache_class": type(self._native).__qualname__,
            "layer_class": (None if isinstance(self._native, tuple)
                            else type(self._native.layers[0]).__qualname__),
            "sequence_length": self.length,
            "batch_size": layers[0]["key"]["shape"][0],
            "logical_bytes": sum(layer[kind]["bytes"] for layer in layers for kind in ("key", "value")),
            "bytes_per_token_per_sequence": sum(
                layer[kind]["bytes_per_token_per_sequence"] for layer in layers for kind in ("key", "value")
            ),
            "layers": layers,
        }


@dataclass(frozen=True)
class CacheEvent:
    # sample_ids 的顺序对应缓存张量的 batch 轴。
    phase: Literal["after_prefill", "before_decode", "after_decode"]
    step: int
    sample_ids: tuple[int, ...]


class CacheHook(Protocol):
    def __call__(self, event: CacheEvent, cache: CacheView) -> None: ...


@dataclass(frozen=True)
class StorageLayout:
    # 编解码所需的张量形状、数值类型和元素字节序。
    shape: tuple[int, ...]
    dtype: str
    byte_order: Literal["little", "big"]


@dataclass(frozen=True)
class DecodeStatus:
    # 由具体编解码器返回三类计数，计数单位由实现约定。
    detected: int
    corrected: int
    uncorrectable: int


class TensorCodec(Protocol):
    # 约定编解码器的数据契约，后续可由实验挂钩调用。
    def encode(self, tensor: torch.Tensor, layout: StorageLayout) -> torch.Tensor: ...
    def decode(self, encoded: torch.Tensor, layout: StorageLayout) -> tuple[torch.Tensor, DecodeStatus]: ...
