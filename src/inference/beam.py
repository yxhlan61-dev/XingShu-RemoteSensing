"""Observe the winning token IDs emitted by the unmodified author beam loop."""
from types import SimpleNamespace


class TokenRecorder:
    # 上游将获胜序列转成 token 字符串时，顺便保留原始 token ID 供评分使用。
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.token_ids = None

    def encode(self, *args, **kwargs):
        return self.tokenizer.encode(*args, **kwargs)

    def convert_ids_to_tokens(self, token_ids):
        self.token_ids = list(token_ids)
        return self.tokenizer.convert_ids_to_tokens(token_ids)


def describe(backend, image_tensor, beam_size):
    recorder = TokenRecorder(backend.tokenizer)
    args = SimpleNamespace(beam_size=beam_size, dataset_name="LEVIR_CC")
    # 作者的解码循环每步重新计算完整前缀，当前入口没有跨步复用 KV Cache。
    backend.evaluate(args, image_tensor, recorder, backend.model)
    if recorder.token_ids is None:
        raise RuntimeError("The upstream beam loop returned no winning token sequence")
    # 直接把获胜序列解码为展示文本，评分仍使用原始 ID。
    text = backend.tokenizer.decode(recorder.token_ids, clean_up_tokenization_spaces=False)
    return text, recorder.token_ids
