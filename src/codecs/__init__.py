"""Interfaces for future fault-tolerant coding. See docs/EXTENSIONS.md."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class StorageLayout:
    # 描述原始张量的形状和数值表示，供编码与解码统一解释位布局。
    shape: tuple[int, ...]
    dtype: str
    byte_order: Literal["little", "big"]


@dataclass(frozen=True)
class DecodeStatus:
    # 返回保护过程的统计计数，供实验汇总检测、纠正和不可纠正事件。
    detected: int
    corrected: int
    uncorrectable: int


class TensorCodec(Protocol):
    # 约定编解码接口，具体保护格式和实现由各编码方案定义。
    def encode(self, tensor: Tensor, layout: StorageLayout) -> Tensor: ...

    def decode(self, encoded: Tensor, layout: StorageLayout) -> tuple[Tensor, DecodeStatus]: ...
