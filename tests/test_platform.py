"""Regression checks for the run's data and reporting contracts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from src.data.levir import read_split
from src.inference.beam import describe
from src.utils.report import finish


class PlatformTests(unittest.TestCase):
    def test_selection_preserves_reference_order_and_sorts_by_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images/test/A").mkdir(parents=True)
            annotations = root / "annotations.json"
            refs = [f"Reference {index}." for index in range(5)]
            annotations.write_text(json.dumps({"images": [
                {"split": "test", "filename": filename,
                 "sentences": [{"raw": ref} for ref in refs]}
                for filename in ("test_000002.png", "test_000001.png")
            ]}), encoding="utf-8")
            pairs = read_split(annotations, root, "test")
            self.assertEqual([p.sample_id for p in pairs], ["test_000001.png", "test_000002.png"])
            self.assertEqual(pairs[0].references, tuple(refs))
            self.assertEqual(pairs[0].after, root / "images/test/B/test_000001.png")

    def test_decoder_observes_winner_ids_without_reencoding(self):
        tokenizer = SimpleNamespace(
            convert_ids_to_tokens=lambda ids: ["a", "Ġroad"],
            decode=lambda ids, **kwargs: "a road",
        )
        backend = SimpleNamespace(tokenizer=tokenizer, model=object(),
                                  evaluate=lambda args, image, recorder, model:
                                  recorder.convert_ids_to_tokens([64, 2975]))
        self.assertEqual(describe(backend, object(), 3), ("a road", [64, 2975]))

    def test_report_escapes_text_and_encodes_image_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "results/run"
            run.mkdir(parents=True)
            row = dict(sample_id="sample<&>", before="datasets/image A.png",
                       after="datasets/image B.png", references=["reference <example>"],
                       caption="caption & result", status="ok", latency_ms=1.0,
                       generated_tokens=3, error=None)
            finish(run, root, [row], {"status": "complete", "BLEU-4": 0.5})
            viewer = (run / "index.html").read_text(encoding="utf-8")
            self.assertIn("../../datasets/image%20A.png", viewer)
            self.assertIn("caption &amp; result", viewer)
            self.assertIn("reference &lt;example&gt;", viewer)
            self.assertEqual(json.loads((run / "metrics.json").read_text())["BLEU-4"], 0.5)


if __name__ == "__main__":
    unittest.main()
