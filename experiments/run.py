"""Run or preflight a PromptCC Golden Run."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from time import perf_counter
import uuid

from experiments.assets import ASSETS, verify
from src.data.levir import read_split, preprocess_pair
from src.evaluation.caption import score_predictions
from src.inference.beam import describe
from src.models.promptcc import activation_dtypes, load_backend
from src.utils.environment import capture
from src.utils.report import finish, write_json

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("promptcc")
CHINA = timezone(timedelta(hours=8))
PROMPTCC_COMMIT = "082d055974180fb80361b71539cd766dfb29d0e3"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(config):
    expected = ROOT / config["upstream"]
    missing = [str(path) for path in (
        expected / "models_CC.py", expected / "caption_beams.py", expected / "utils.py",
        expected / "eval_func/meteor/data/paraphrase-en.gz",
        ROOT / config["meteor_jar"], ROOT / config["annotation"],
        ROOT / config["dataset"], ROOT / config["checkpoint"],
        ROOT / config["tokenizer"] / "vocab.json", ROOT / config["tokenizer"] / "merges.txt",
        ROOT / config["clip_source"] / "clip/model.py",
    ) if not path.exists()]
    if missing:
        raise FileNotFoundError("Required resources missing:\n" + "\n".join(missing))
    actual_commit = subprocess.run(
        ["git", "-C", str(expected), "rev-parse", "HEAD"], check=True,
        capture_output=True, text=True).stdout.strip()
    if actual_commit != PROMPTCC_COMMIT:
        raise ValueError(f"Expected PromptCC commit {PROMPTCC_COMMIT}, found {actual_commit}")
    pairs = read_split(ROOT / config["annotation"], ROOT / config["dataset"], config["split"])
    missing_images = [str(path) for pair in pairs for path in (pair.before, pair.after)
                      if not path.is_file()]
    if missing_images:
        raise FileNotFoundError(f"{len(missing_images)} missing images, first {missing_images[:5]}")
    verified = verify(ROOT / config["checkpoint"], ASSETS["caption"])
    config["provenance"] = {
        "checkpoint_sha256": verified,
        "upstream_commit": actual_commit,
        "clip_commit": "d50d76daa670286dd6cacf3bcd80b5e4823fc8e1",
        "gpt2_tokenizer_revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "meteor_jar_sha256": digest(ROOT / config["meteor_jar"]),
        "official_asset_manifest": ASSETS,
        "annotations_sha256": digest(ROOT / config["annotation"]),
        "upstream_code_sha256": {name: digest(expected / name) for name in
                                 ("caption_beams.py", "models_CC.py", "load_clsmodel.py", "utils.py")},
        "tokenizer_sha256": {name: digest(ROOT / config["tokenizer"] / name) for name in
                              ("vocab.json", "merges.txt")},
    }
    return pairs


def run_sample(pair, backend, config, sync):
    row = {
        "sample_id": pair.sample_id,
        "before": pair.before.relative_to(ROOT).as_posix(),
        "after": pair.after.relative_to(ROOT).as_posix(),
        "references": list(pair.references),
        "caption": None, "token_ids": None, "generated_tokens": None,
        "latency_ms": None, "status": "error", "error": None,
    }
    try:
        image = preprocess_pair(pair, backend.transform)
        sync()
        start = perf_counter()
        caption, ids = describe(backend, image, config["beam_size"])
        sync()
        row.update(caption=caption, token_ids=ids, generated_tokens=len(ids),
                   latency_ms=(perf_counter() - start) * 1000, status="ok")
    except Exception as error:
        LOG.exception("Failed sample %s", pair.sample_id)
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def run(config, result_dir, predictions, rows, metrics, preflight_only):
    pairs = preflight(config)
    limit = config["limit"]
    if limit is not None and limit > len(pairs):
        raise ValueError(f"Requested {limit} pairs but only {len(pairs)} exist")
    pairs = pairs[:limit]
    config["selected_sample_ids"] = [pair.sample_id for pair in pairs]
    metrics["selected_pairs"] = len(pairs)
    write_json(result_dir / "config.json", config)
    if preflight_only:
        metrics["status"] = "preflight_ok"
        return

    import numpy as np
    import torch

    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    if device.type == "cpu":
        torch.set_num_threads(config.get("cpu_threads", 4))
    backend = load_backend(config, ROOT, device)
    config["runtime_model"] = backend.compatibility
    config["effective_decode"] = {
        "entrypoint": "caption_beams.evaluate",
        "batch_size": 1,
        "beam_size": config["beam_size"],
        "stop_token": ".",
        "stop_token_id": backend.tokenizer.encode(".")[0],
        "max_forward_steps": 51,
        "completed_beam_rank": "cumulative_log_probability / beam_length",
        "change_prompt": "predicted",
        "cross_step_kv_reuse": False,
    }
    write_json(result_dir / "config.json", config)

    params = Counter()
    placement = Counter()
    for parameter in backend.model.parameters():
        params[str(parameter.dtype)] += parameter.numel()
        placement[str(parameter.device)] += parameter.numel()
    metrics["parameters"] = sum(params.values())
    metrics["parameters_by_dtype"] = dict(params)
    metrics["parameters_by_device"] = dict(placement)
    metrics["decoder_dtype"] = str(backend.model.gpt_decoder.transformer.wte.weight.dtype)
    metrics["vision_dtype"] = str(backend.model.Image_Encoder.clip_model.dtype)
    metrics["inference_device"] = str(device)
    with (result_dir / "environment.txt").open("a", encoding="utf-8") as stream:
        stream.write(f"\nPyTorch runtime: {torch.__version__}\nCUDA runtime: {torch.version.cuda}\n"
                     f"cuDNN: {torch.backends.cudnn.version()}\n"
                     f"CPU threads: {torch.get_num_threads()}\n"
                     f"DISABLE_ADDMM_CUDA_LT: {os.getenv('DISABLE_ADDMM_CUDA_LT')}\n"
                     f"CUDA TF32 matmul allowed: {torch.backends.cuda.matmul.allow_tf32}\n"
                     f"cuDNN TF32 allowed: {torch.backends.cudnn.allow_tf32}\n")
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for index, pair in enumerate(pairs):
        if index == 0:
            with activation_dtypes(backend.model) as observed:
                row = run_sample(pair, backend, config, sync)
            metrics["first_sample_activation_dtypes"] = observed
        else:
            row = run_sample(pair, backend, config, sync)
        rows.append(row)
        predictions.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        predictions.flush()
        LOG.info("%d/%d %s %s", len(rows), len(pairs), pair.sample_id, row["status"])
    if device.type == "cuda":
        metrics["peak_gpu_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
        metrics["peak_gpu_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 1024**2
    successful = [row for row in rows if row["status"] == "ok"]
    metrics["successful_pairs"] = len(successful)
    metrics["execution_success_rate"] = len(successful) / len(pairs)
    tokenizer = backend.tokenizer
    del backend
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if successful:
        metrics["mean_inference_latency_ms"] = mean(row["latency_ms"] for row in successful)
        scores = score_predictions(successful, tokenizer, ROOT / config["upstream"],
                                   ROOT / config["meteor_jar"], result_dir)
        metrics.update(scores)
        LOG.info("Corpus scores for %d pairs: %s", len(successful), scores)
    metrics["status"] = "complete" if len(successful) == len(pairs) else "sample_errors"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/golden.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int)
    group.add_argument("--full", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--java-bin", type=Path)
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--checkpoint-mmap", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.full:
        config["limit"] = None
    elif args.limit is not None:
        config["limit"] = args.limit
    if args.device:
        config["device"] = args.device
    if args.java_bin:
        config["java_bin"] = str(args.java_bin)
    if args.cudnn_benchmark is not None:
        config["cudnn_benchmark"] = args.cudnn_benchmark
    if args.checkpoint_mmap is not None:
        config["checkpoint_mmap"] = args.checkpoint_mmap
    if config["limit"] is not None and config["limit"] < 1:
        parser.error("limit must be positive")
    if not 1 <= config["beam_size"] <= 50257:
        parser.error("beam_size must be between 1 and 50257")
    if (config["mode"], config["selection"], config["upstream_step_limit"]) != (
        "golden", "filename_sorted_prefix", 50
    ):
        parser.error("unsupported mode, sampling rule or author step limit")
    config["preflight_only"] = args.preflight
    if config.get("java_bin"):
        os.environ["PATH"] = str(Path(config["java_bin"]).resolve()) + os.pathsep + os.environ["PATH"]
    if config.get("disable_addmm_cuda_lt"):
        os.environ["DISABLE_ADDMM_CUDA_LT"] = "1"
    now = datetime.now(CHINA)
    result_dir = ROOT / config["results"] / f'{now:%Y%m%dT%H%M%S%z}-{uuid.uuid4().hex[:8]}'
    result_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(result_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    LOG.info("Run directory: %s", result_dir)
    write_json(result_dir / "config.json", config)
    (result_dir / "environment.txt").write_text(capture(), encoding="utf-8")
    rows = []
    metrics = dict(status="started", split=config["split"], selection=config["selection"],
                   requested_limit=config["limit"], selected_pairs=None, successful_pairs=None,
                   execution_success_rate=None, mean_inference_latency_ms=None,
                   peak_gpu_allocated_mib=None, peak_gpu_reserved_mib=None, parameters=None,
                   **dict.fromkeys(("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4",
                                   "METEOR", "ROUGE-L", "CIDEr")))
    try:
        with (result_dir / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
            run(config, result_dir, predictions, rows, metrics, args.preflight)
    except Exception as error:
        LOG.exception("Experiment failed")
        metrics.update(status="error", error=f"{type(error).__name__}: {error}")
    finish(result_dir, ROOT, rows, metrics)
    LOG.info("Final status: %s", metrics["status"])
    return 0 if metrics["status"] in {"complete", "preflight_ok"} else 1


if __name__ == "__main__":
    sys.exit(main())
