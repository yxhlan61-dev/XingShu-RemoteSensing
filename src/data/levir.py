"""LEVIR-CC manifest and image-pair preprocessing."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Pair:
    # A 和 B 共享文件名，分别表示变化前和变化后。参考句保留标注原文。
    sample_id: str
    before: Path
    after: Path
    references: tuple[str, ...]


def locate_images(dataset: Path) -> Path:
    if (dataset / "images/test/A").is_dir():
        return dataset / "images"
    # 也支持解压后多套一层目录的布局，要求图像根目录唯一。
    candidates = [path for path in dataset.rglob("images") if (path / "test/A").is_dir()]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one LEVIR-CC images/test/A directory in {dataset}")
    return candidates[0]


def read_split(annotation: Path, dataset: Path, split: str) -> list[Pair]:
    images = locate_images(dataset)
    records = json.loads(annotation.read_text(encoding="utf-8"))["images"]
    pairs = []
    for record in records:
        if record["split"] != split:
            continue
        filename = record["filename"]
        if filename != Path(filename).name:
            raise ValueError(f"Invalid image filename: {filename}")
        # 评分使用标注中的五条参考句，并保留原有顺序。
        references = tuple(sentence["raw"] for sentence in record["sentences"])
        if len(references) != 5 or any(not ref.strip() for ref in references):
            raise ValueError(f"Expected 5 nonempty references for {filename}")
        pairs.append(Pair(filename, images / split / "A" / filename,
                          images / split / "B" / filename, references))
    # 按文件名排序，让不同规模的实验可从同一序列取前 N 对。
    pairs.sort(key=lambda pair: pair.sample_id)
    if not pairs or len({pair.sample_id for pair in pairs}) != len(pairs):
        raise ValueError(f"Missing or duplicate samples in split {split}")
    return pairs


def preprocess_pair(pair, transform):
    import torch
    from PIL import Image

    with Image.open(pair.before) as before, Image.open(pair.after) as after:
        # 先沿时相维拼接 A、B，再加批次维，得到 [1, 2, C, H, W]。
        return torch.stack((transform(before), transform(after))).unsqueeze(0)
