"""PromptCC-compatible caption metrics for saved predictions."""
from unittest.mock import patch

from src.evaluation.meteor import Meteor


def reference_ids(tokenizer, text):
    # 沿用作者的标注预处理：清理句点后补一个句点，截断到 50 个 token，再去掉终止符。
    tokens = tokenizer.encode(text.replace(" .", "").replace(".", "") + ".")[:50]
    period = tokenizer.encode(".")[0]
    return tokens[:tokens.index(period)] if period in tokens else tokens


def score_ids(references, hypotheses, upstream, jar, run_dir=None):
    import sys

    sys.path.insert(0, str(upstream))
    import utils

    mapping = {
        "Bleu_1": "BLEU-1", "Bleu_2": "BLEU-2", "Bleu_3": "BLEU-3", "Bleu_4": "BLEU-4",
        "METEOR": "METEOR", "ROUGE_L": "ROUGE-L", "CIDEr": "CIDEr",
    }
    paraphrase = upstream / "eval_func/meteor/data/paraphrase-en.gz"
    # 使用作者的指标汇总逻辑，并在本次调用期间接入平台的 METEOR 进程管理。
    with patch.object(utils, "Meteor", lambda: Meteor(jar, paraphrase, run_dir)):
        score = utils.get_eval_score(references, hypotheses)
    return {mapping[key]: float(score[key]) for key in mapping}


def score_predictions(predictions, tokenizer, upstream, jar, run_dir=None):
    if not predictions:
        return {}
    references = [[reference_ids(tokenizer, ref) for ref in row["references"]]
                  for row in predictions]
    # 预测直接使用 beam search 记录的 ID，避免解码成文本后再分词。
    hypotheses = [row["token_ids"] for row in predictions]
    return score_ids(references, hypotheses, upstream, jar, run_dir)
