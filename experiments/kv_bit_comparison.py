"""DistilGPT2 BF16 K/V 按位置、位和地址配对遍历。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.k_bit_sweep import (
    ANCHOR_EVENT, CACHE_POSITIONS, HORIZON, load_experiment, prepare_window, sweep_window,
)
from src.results_io import write_json


KINDS = ("key", "value")
BITS = (6, 13, 14)


@torch.inference_mode()
def run(output, device_name):
    batch_size = 128
    model, stream, device, config = load_experiment(batch_size, device_name)
    offsets = config["input_starts"]
    config.update(kinds=list(KINDS), bits=list(BITS), cache_positions_one_based=list(CACHE_POSITIONS),
                  stats_columns=["valid", "kl", "top1_changed", "delta_nll"])
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("输出目录已有不同配置，请更换目录")
    else:
        write_json(config_path, config)

    started = perf_counter()
    for index, start in enumerate(offsets):
        sequence = stream.ids[start:start + ANCHOR_EVENT + HORIZON + 1].to(device)
        window = prepare_window(model, sequence, batch_size)
        for position in CACHE_POSITIONS:
            for kind in KINDS:
                directory = output / kind / f"token-{position:03}"
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"window-{index:02}.npz"
                if path.is_file():
                    continue
                # 同一快照分别注入 K 和 V。保留 [位, 地址, 预测步, 指标] 以恢复共同有效掩码。
                original, damaged, stats = sweep_window(
                    model, window, position - 1, kind=kind, bits=BITS, keep_steps=True,
                )
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as file:
                    np.savez_compressed(file, original=original, damaged=damaged, stats=stats)
                temporary.replace(path)
            print(f"window {index + 1}/{len(offsets)} token {position:3} K/V "
                  f"{perf_counter() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.output, args.device)


if __name__ == "__main__":
    main()
