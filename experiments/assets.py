"""Download pinned upstream assets with resumable, verified byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT / "configs/assets.json").read_text(encoding="utf-8"))
CHUNK_SIZE = 16 * 1024**2


def verify(path, asset):
    if not path.is_file() or path.stat().st_size != asset["bytes"]:
        raise ValueError(f"Size mismatch or missing file: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != asset["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return digest


def fetch_chunk(url, size, parts, start):
    end = min(size, start + CHUNK_SIZE) - 1
    path = parts / str(start)
    length = end - start + 1
    if path.is_file() and path.stat().st_size == length:
        return path
    partial = path.with_suffix(".part")
    tail = path.with_suffix(".tail")
    for _ in range(4):
        received = partial.stat().st_size if partial.exists() else 0
        if received == length:
            partial.replace(path)
            return path
        position = start + received
        result = subprocess.run(
            ["curl.exe", "-fsSL", "--connect-timeout", "15", "--max-time", "90",
             "--range", f"{position}-{end}", "--max-filesize", str(length - received),
             "--write-out", "%{http_code}|%header{content-range}",
             "--output", str(tail), url],
            capture_output=True, text=True,
        )
        expected = f"206|bytes {position}-{end}/{size}"
        if result.stdout.strip() == expected and tail.is_file() and result.returncode in (0, 28):
            with partial.open("ab") as output, tail.open("rb") as source:
                shutil.copyfileobj(source, output, 1024**2)
            tail.unlink()
            if partial.stat().st_size == length:
                partial.replace(path)
                return path
    raise RuntimeError(f"Range {start}-{end}: {result.stderr.strip()} {result.stdout.strip()}")


def download(asset, workers):
    path = ROOT / asset["path"]
    if path.exists():
        verify(path, asset)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = path.with_name(path.name + ".ranges")
    parts.mkdir(exist_ok=True)
    size = asset["bytes"]
    if shutil.disk_usage(path.parent).free < 2 * size:
        raise OSError(f"Insufficient disk space for {path.name} and its temporary ranges")
    starts = range(0, size, CHUNK_SIZE)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(fetch_chunk, asset["url"], size, parts, start): start for start in starts}
        completed = {}
        errors = []
        for task in as_completed(tasks):
            try:
                completed[tasks[task]] = task.result()
                if len(completed) % 10 == 0:
                    print(f"{path.name}: {len(completed)}/{len(starts)} ranges ready", flush=True)
            except RuntimeError as error:
                errors.append(str(error))
                print(error, flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} failed ranges for {path.name}; rerun to resume")
    ordered = [completed[start] for start in starts]
    staging = path.with_suffix(path.suffix + ".assembling")
    with staging.open("wb") as target:
        for chunk in ordered:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, target, 1024**2)
    verify(staging, asset)
    staging.replace(path)
    for chunk in ordered:
        chunk.unlink()
    parts.rmdir()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=ASSETS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--direct", action="store_true", help="Resume one full HTTP download")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.extract and args.asset != "dataset":
        parser.error("--extract is only available for the dataset")
    asset = ASSETS[args.asset]
    path = ROOT / asset["path"]
    if args.verify_only:
        verify(path, asset)
    elif args.direct and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < asset["bytes"]:
            raise OSError(f"Insufficient disk space for {path.name}")
        staging = path.with_name(path.name + ".part")
        if not staging.is_file() or staging.stat().st_size != asset["bytes"]:
            subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "-C", "-",
                            "--output", str(staging), asset["url"]], check=True)
        verify(staging, asset)
        staging.replace(path)
    else:
        path = download(asset, args.workers)
    print(f"Verified {path.name} SHA-256={asset['sha256']}", flush=True)
    if args.extract:
        destination = ROOT / "datasets/LEVIR-CC"
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
        print(f"Extracted to {destination}", flush=True)


if __name__ == "__main__":
    main()
