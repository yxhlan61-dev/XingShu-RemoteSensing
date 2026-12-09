"""BF16 数据字的编码存储、单比特翻转与读出。"""
from dataclasses import dataclass

import torch

# 汉明位置用 1–21 编号，位置 22 保存整体偶校验。张量掩码从 0 开始。
PARITY = (1, 2, 4, 8, 16)
DATA = tuple(position for position in range(1, 22) if position not in PARITY)


@dataclass
class StoredWord:
    """raw 和 SECDED 以相同 BF16 数据位作为故障坐标。"""

    mode: str
    word: torch.Tensor

    @classmethod
    def encode(cls, data, mode):
        # 用 int32 装载 16 或 22 位字，避免对符号位做浮点转换。
        data = data.to(torch.int32) & 0xffff
        if mode == "raw":
            return cls(mode, data)
        if mode != "secded":
            raise ValueError(f"未知存储格式 {mode}")
        word = torch.zeros_like(data)
        for bit, position in enumerate(DATA):
            word |= ((data >> bit) & 1) << (position - 1)
        for position in PARITY:
            word |= parity(word, position) << (position - 1)
        word |= parity(word, 0) << 21
        return cls(mode, word)

    def flip_payload(self, bit):
        position = bit if self.mode == "raw" else DATA[bit] - 1
        self.word ^= 1 << position

    def decode(self):
        if self.mode == "raw":
            return self.word.to(torch.int16), torch.zeros_like(self.word, dtype=torch.bool)
        syndrome = torch.zeros_like(self.word)
        for position in PARITY:
            syndrome |= parity(self.word, position) * position
        odd = parity(self.word, 0).bool()
        if torch.any((~odd & syndrome.ne(0)) | (syndrome > 21)):
            raise ValueError("SECDED 检测到不可纠正的码字")
        # syndrome 为 0 且整体校验失败时，错误在整体校验位。
        shifted = torch.where(syndrome == 0, 21, syndrome - 1)
        repaired = self.word ^ (odd.to(torch.int32) << shifted)
        data = torch.zeros_like(self.word)
        for bit, position in enumerate(DATA):
            data |= ((repaired >> (position - 1)) & 1) << bit
        return data.to(torch.int16), odd


def parity(word, check):
    # check 为 0 时覆盖整个 22 位码字，否则仅覆盖该汉明校验组。
    result = torch.zeros_like(word)
    for position in range(1, 23 if check == 0 else 22):
        if check == 0 or position & check:
            result ^= (word >> (position - 1)) & 1
    return result


def flip_storage(data, bit, encoded):
    """从同一数据字建立两条存储支路，返回解码后的原始 BF16 位模式。"""
    raw = StoredWord.encode(data, "raw")
    raw.flip_payload(bit)
    altered, _ = raw.decode()
    if not encoded:
        return altered, None
    protected = StoredWord.encode(data, "secded")
    protected.flip_payload(bit)
    repaired, corrected = protected.decode()
    if not torch.equal(repaired, data) or not bool(corrected.all()):
        raise RuntimeError("单比特编码支路未还原原始数据")
    return altered, repaired
