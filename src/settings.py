"""统一读取实验默认值、模型配置和已下载的资产清单。"""
from dataclasses import dataclass
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    # 长度和步长均按 token 计，atol/rtol 分别是 logits 的绝对和相对容差。
    model: str
    split: str
    batch_size: int
    prefill_length: int
    decode_steps: int
    sample_count: int
    seed: int
    dtype: str
    device: str
    context_length: int
    stride: int
    attention: str
    atol: float
    rtol: float

    def validate(self, max_positions, mode):
        if self.batch_size < 1:
            raise ValueError("batch_size 必须为正")
        # 滑窗步长不得大于窗口上下文，保证连续目标均可覆盖。
        if mode in ("all", "parallel"):
            if not 1 <= self.stride <= self.context_length <= max_positions:
                raise ValueError(f"并行推理需要 1 ≤ stride ≤ context_length ≤ {max_positions}")
        # Prefill 与 Decode 共用序列位置，二者输入长度之和受模型上限约束。
        if mode in ("all", "cache"):
            if min(self.prefill_length, self.decode_steps, self.sample_count) < 1:
                raise ValueError("prefill_length、decode_steps 和 sample_count 必须为正")
            if self.prefill_length + self.decode_steps > max_positions:
                raise ValueError(f"Prefill 和 Decode 的输入总长不得超过 {max_positions}")
        if self.atol < 0 or self.rtol < 0:
            raise ValueError("一致性比较的容差必须为非负")


def read_config(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def local_asset(name):
    # 以项目固定的仓库和修订版核对本地资产，再按清单检查预期文件大小。
    with (ROOT / "configs/assets.json").open(encoding="utf-8") as file:
        expected = json.load(file)[name]
    directory = ROOT / expected["directory"]
    try:
        with (directory / "manifest.json").open(encoding="utf-8") as file:
            manifest = json.load(file)
        if (manifest["repo"], manifest["revision"]) != (expected["repo"], expected["revision"]):
            raise ValueError(f"{name} 的本地版本与 configs/assets.json 不符")
        for filename in expected["files"]:
            path = directory / filename
            if expected["type"] == "dataset" and filename == "README.md":
                # 校验英文原始数据卡。旧版资产仍可能使用上游文件名。
                upstream = path.with_suffix(".upstream.md")
                if upstream.is_file():
                    path = upstream
            if path.stat().st_size != manifest["files"][filename]["bytes"]:
                raise ValueError(f"本地资产大小不符 {path}")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"本地资产缺失，请运行 python -m scripts.download_assets {name}") from error
    return directory, manifest
