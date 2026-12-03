"""Capture process/runtime metadata for each experiment."""
from importlib import metadata
import os
import platform
import subprocess
import sys


def command_output(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10,
                                encoding="utf-8", errors="replace")
        # 有些工具会把版本写到 stderr，例如 java -version。
        return (result.stdout + result.stderr).strip() or f"exit={result.returncode}"
    except (OSError, subprocess.TimeoutExpired) as error:
        # 工具缺失或超时仍留下记录，方便定位不同实验环境的差异。
        return str(error)


def capture():
    lines = [
        f"Python: {sys.version}", f"Executable: {sys.executable}",
        f"Platform: {platform.platform()}", f"CUDA_VISIBLE_DEVICES: {os.getenv('CUDA_VISIBLE_DEVICES')}",
        f"PYTORCH_ALLOC_CONF: {os.getenv('PYTORCH_ALLOC_CONF')}",
        f"DISABLE_ADDMM_CUDA_LT: {os.getenv('DISABLE_ADDMM_CUDA_LT')}",
        "GPU driver / VRAM:", command_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"]
        ),
        "Java:", command_output(["java", "-version"]),
        "Installed distributions:",
        *sorted(f"{package.metadata['Name']}=={package.version}"
                for package in metadata.distributions() if package.metadata["Name"]),
    ]
    return "\n".join(lines) + "\n"
