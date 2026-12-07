"""下载固定修订版，为本地资产写入经过验证的来源清单。"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from time import time_ns, sleep

import requests

ROOT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co"


def digest(path, metadata):
    # LFS 文件按内容计算 SHA-256，小文件按 Git blob 的对象格式计算 SHA-1。
    if path.stat().st_size != metadata["size"]:
        return None
    with path.open("rb") as data:
        if "lfs" in metadata:
            return hashlib.file_digest(data, "sha256").hexdigest()
        blob = hashlib.sha1(f'blob {metadata["size"]}\0'.encode())
        while chunk := data.read(1024 * 1024):
            blob.update(chunk)
        return blob.hexdigest()


def fetch_range(url, size, directory, start):
    stop = min(size, start + 16 * 1024**2)
    part = directory / str(start)
    for attempt in range(5):
        position = start + (part.stat().st_size if part.exists() else 0)
        if position == stop:
            return part
        expected = f"bytes {position}-{stop - 1}/{size}"
        try:
            # 每次按当前长度续传，校验 Content-Range 后才追加字节。
            with requests.get(url, params={"download": "true", "range_id": time_ns()},
                              headers={"Range": f"bytes={position}-{stop - 1}"},
                              stream=True, timeout=(15, 45)) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"HTTP {response.status_code}，预期 Content-Range {expected}")
                with part.open("ab") as file:
                    for chunk in response.iter_content(256 * 1024):
                        file.write(chunk)
            if part.stat().st_size == stop - start:
                print(f"Verified range {start:,}–{stop - 1:,}", flush=True)
                return part
        except (requests.RequestException, ValueError) as error:
            if attempt == 4:
                raise RuntimeError(f"下载范围 {start}-{stop - 1} 失败：{type(error).__name__}") from None
        sleep(2 ** attempt)
    raise RuntimeError(f"下载范围 {start}-{stop - 1} 不完整")


def download_ranged(url, destination, metadata, expected):
    size = metadata["size"]
    ranges = destination.with_name(destination.name + ".ranges")
    ranges.mkdir(exist_ok=True)
    temporary = destination.with_name(destination.name + ".assembling")
    with ThreadPoolExecutor(max_workers=10) as pool:
        starts = range(0, size, 16 * 1024**2)
        parts = list(pool.map(lambda start: fetch_range(url, size, ranges, start), starts))
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
    if digest(temporary, metadata) != expected:
        raise ValueError(f"分块组装后的文件校验失败 {destination.name}")
    temporary.replace(destination)
    for part in parts:
        part.unlink()
    ranges.rmdir()


def download(url, destination, metadata):
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = metadata["lfs"]["sha256"] if "lfs" in metadata else metadata["blobId"]
    if destination.is_file() and digest(destination, metadata) == expected:
        return expected
    if metadata["size"] >= 64 * 1024**2:
        download_ranged(url, destination, metadata, expected)
        print(f"Verified {destination.name} ({metadata['size']:,} bytes)", flush=True)
        return expected
    temporary = destination.with_name(destination.name + ".part")
    for attempt in range(3):
        try:
            # 重试时重新获取 CDN 签名 URL，避免沿用过期的缓存跳转。
            params = {"download": "true", "retry": time_ns()} if attempt else {"download": "true"}
            with requests.get(url, params=params, stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                with temporary.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
            if digest(temporary, metadata) != expected:
                raise ValueError(f"文件校验失败 {destination.name}")
            temporary.replace(destination)
            print(f"Verified {destination.name} ({metadata['size']:,} bytes)", flush=True)
            return expected
        except (requests.RequestException, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"下载失败 {url}: {type(error).__name__}") from None
            sleep(2 ** attempt)


def install(asset):
    repo, revision = asset["repo"], asset["revision"]
    kind = asset["type"]
    response = requests.get(f"{HUB}/api/{kind}s/{repo}/revision/{revision}",
                            params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    index = response.json()
    if index["sha"] != revision:
        raise ValueError(f"修订版不符 {repo}")
    metadata = {entry["rfilename"]: entry for entry in index["siblings"]}
    prefix = "datasets/" if kind == "dataset" else ""
    destination = ROOT / asset["directory"]
    files = {}
    for name in asset["files"]:
        url = f"{HUB}/{prefix}{repo}/resolve/{revision}/{name}"
        entry = metadata[name]
        path = destination / name
        # 原始数据卡单独保存，重跑下载时保留项目提供的本地说明。
        if kind == "dataset" and name == "README.md":
            path = path.with_suffix(".upstream.md")
        files[name] = {"bytes": entry["size"], "digest": download(url, path, entry),
                       "algorithm": "sha256" if "lfs" in entry else "git-blob-sha1"}
    manifest = {**asset, "files": files}
    temporary = destination / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination / "manifest.json")
    print(f"Ready {repo}@{revision}", flush=True)


def main():
    assets = json.loads((ROOT / "configs/assets.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="*", metavar="ASSET", help=", ".join(assets))
    names = parser.parse_args().assets or list(assets)
    unknown = set(names) - assets.keys()
    if unknown:
        parser.error(f"未知资源 {sorted(unknown)}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(install, (assets[name] for name in dict.fromkeys(names))))


if __name__ == "__main__":
    main()
