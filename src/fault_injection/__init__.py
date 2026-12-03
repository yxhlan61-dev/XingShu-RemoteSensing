"""Interfaces for future fault experiments. See docs/EXTENSIONS.md."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class CacheEvent:
    # 记录关联的运行、样本和张量元数据，便于定位一次候选注入事件。
    run_id: str
    sample_id: str
    layer: int
    kind: Literal["key", "value"]
    phase: str
    step: int
    beam_id: int
    shape: tuple[int, ...]
    dtype: str
    device: str


@dataclass(frozen=True)
class FaultSpec:
    # coordinate 指向张量元素，bit_index 指向该元素表示中的位。
    coordinate: tuple[int, ...]
    bit_index: int


@dataclass(frozen=True)
class FaultRecord:
    spec: FaultSpec
    applied: bool


class FaultInjector(Protocol):
    # 先根据事件和随机种子制定方案，再对缓冲区应用方案并记录实际结果。
    def plan(self, event: CacheEvent, seed: int) -> tuple[FaultSpec, ...]: ...

    def apply(self, buffer: Tensor, specs: tuple[FaultSpec, ...]
              ) -> tuple[Tensor, tuple[FaultRecord, ...]]: ...
