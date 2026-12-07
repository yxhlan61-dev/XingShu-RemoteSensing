"""读取 WikiText 原始行，建立用于评分的 token 与 UTF-8 字节坐标。"""
from array import array
from dataclasses import dataclass
from itertools import accumulate
import hashlib
import random

import pyarrow.parquet as parquet
import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from src.settings import local_asset


@dataclass(frozen=True)
class TokenStream:
    # ids 为 CPU 上的一维 long 张量。byte_offsets[i] 是第 i 个 token 的起始字节。
    # 最后一项是全文末尾字节位置，因此偏移表比 token 流多一项。
    ids: torch.Tensor
    byte_offsets: array
    text_sha256: str
    rows: int

    def bytes_in(self, start, stop):
        # 偏移对应未规范化的 UTF-8 原始文本，包含作为上下文输入的分隔符。
        return self.byte_offsets[stop] - self.byte_offsets[start]


def encode_rows(rows, tokenizer):
    # 两个模型共享同样的行顺序和双换行分隔协议，各用自己的 byte-level BPE。
    text = "\n\n".join(rows)
    raw = text.encode("utf-8")
    ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    inverse = {symbol: value for value, symbol in bytes_to_unicode().items()}
    # NeoX 还含直接匹配原文的连续空白 AddedToken，内容已经是原始字符。
    added_tokens = tokenizer.added_tokens_decoder
    vocabulary = {
        token_id: (added_tokens[token_id].content.encode("utf-8") if token_id in added_tokens
                   else bytes(inverse[symbol] for symbol in tokenizer.convert_ids_to_tokens(token_id)))
        for token_id in set(ids)
    }
    pieces = [vocabulary[token_id] for token_id in ids]
    # 字节级 token 可以跨 UTF-8 字符的内部边界。逐 token 解码或字符 offsets 会失真。
    if b"".join(pieces) != raw:
        raise ValueError("BPE 字节未逐字节还原原文，无法计算 BPB")
    offsets = array("Q", accumulate(map(len, pieces), initial=0))
    return TokenStream(torch.tensor(ids, dtype=torch.long), offsets, hashlib.sha256(raw).hexdigest(), len(rows))


def load_split(split, tokenizer):
    # split 对应一个本地 Parquet 文件，只读取用于分词的 text 列。
    directory, manifest = local_asset("wikitext-2-raw")
    file = directory / manifest["configuration"] / f"{split}-00000-of-00001.parquet"
    rows = parquet.read_table(file, columns=["text"])["text"].to_pylist()
    return encode_rows(rows, tokenizer), manifest


@dataclass(frozen=True)
class Span:
    # 坐标基于整条 token 流，从 0 开始，目标区间为 [target_start, target_stop)。
    input_start: int
    target_start: int
    target_stop: int


def sliding_spans(tokens, context, stride):
    # 输入到最后一个目标的前一位，中间窗口只计算上一次尚未覆盖的目标。
    start = 1
    stop = min(tokens, context + 1)
    # 回看 context 个输入 token，末窗按语料实际剩余长度缩短。
    while start < stop:
        yield Span(max(0, stop - 1 - context), start, stop)
        start = stop
        stop = min(tokens, start + stride)


def sampled_spans(tokens, prefill, steps, count, seed):
    # 输入区间 [start, start + prefill + steps)，最后一个目标还需额外读取一个 token。
    candidate_count = tokens - prefill - steps
    if count > candidate_count:
        raise ValueError(f"数据只有 {max(0, candidate_count)} 个符合长度的采样起点")
    # 固定种子下从全部合法起点无放回抽样。同一配置复跑时起点及其顺序相同。
    # 第一个计分目标位于第一个 Decode 输入的后一位，Prefill 输出不计分。
    return [
        Span(start, start + prefill + 1, start + prefill + steps + 1)
        for start in random.Random(seed).sample(range(candidate_count), count)
    ]
