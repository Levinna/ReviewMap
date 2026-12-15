import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import aggregate_v2 as agg


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PanelInputsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "inputs"
        self.input.mkdir()
        self.ids = ("one", "two")
        self.rows = [dict(paper_id=pid, reviewer_id="Reviewer_A", comment_id="S1", code="FLAG",
                          comment_section="review") for pid in self.ids]
        self.labels = "".join(json.dumps(row) + "\n" for row in self.rows)
        (self.input / "segmented_comments.jsonl").write_text(self.labels)
        self.hashes = {}
        for pid in self.ids:
            data = (pid + " with headers").encode()
            (self.input / f"paper_{pid}.json").write_bytes(data)
            self.hashes[pid] = sha(data)
        save(self.input / "run_settings.json", {"headers": "include"})
        save(self.input / "manifest.json", [dict(paper_id=pid, num_comments=1, sha256=self.hashes[pid])
                                             for pid in self.ids])
        self.config = {"condition": "panel", "comments": ["inputs/segmented_comments.jsonl"],
                       "models": [dict(name=name, dirs=[name]) for name in ("M1", "M2", "M3")]}
        self.output = self.root / "result"
        for model in self.config["models"]:
            for number in (1, 2, 3):
                path = self.root / model["name"] / f"run_{number}"
                path.mkdir(parents=True)
                (path / "all_codings.jsonl").write_text(self.labels)
                self.save_batch(path)

    def records(self):
        return [dict(paper_id=pid, num_comments=1, prompt_sha256=self.hashes[pid]) for pid in self.ids]

    def save_batch(self, path, headers="include"):
        save(path / "corpus_run.json", {"condition": {"headers": headers}, "papers": self.records()})

    def test_mixed_implementations_match_and_track_inventory(self):
        path = self.root / "M2/run_1"
        records = self.records()
        save(path / "packet_manifest.json", {"papers": list(reversed(records))})
        save(path / "corpus_run.json", {"valid": True, "mode": "manual",
             "packet_manifest_sha256": sha((path / "packet_manifest.json").read_bytes()),
             "papers": [dict(paper_id=r["paper_id"], expected_comments=1,
                            prompt_sha256=r["prompt_sha256"], valid=True) for r in records]})
        # A model can also be supplied as one single-paper chat import per partition.
        model = self.config["models"][2]
        model["dirs"] = ["single-" + pid for pid in self.ids]
        for pid, row in zip(self.ids, self.rows):
            for number in (1, 2, 3):
                path = self.root / ("single-" + pid) / f"run_{number}"
                path.mkdir(parents=True)
                (path / "all_codings.jsonl").write_text(json.dumps(row) + "\n")
                save(path / "run.json", dict(paper_id=pid, expected_comments=1,
                     valid=True, prompt_sha256=self.hashes[pid]))
        report = agg.run(self.config, self.output, self.root)
        proof = report["prompt_provenance"]
        self.assertEqual(proof["status"], "complete")
        self.assertEqual(proof["headers"], "include")
        self.assertEqual(proof["run_inputs_with_records"], 12)
        self.assertEqual(proof["papers_with_prompt_hash"], 2)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["prompt_provenance"], proof)
        self.assertIn("M2/run_1/packet_manifest.json", {p["path"] for p in manifest["inputs"]})

    def test_detects_mixed_or_wrong_for_selected_corpus_before_publishing(self):
        folder = self.root / "M3/run_3"
        self.save_batch(folder, headers="remove")
        with self.assertRaisesRegex(ValueError, "mix include/remove"):
            agg.run(self.config, self.output, self.root)
        rows = self.records()
        rows[1]["prompt_sha256"] = sha(b"different")
        save(folder / "corpus_run.json", {"papers": rows})
        with self.assertRaisesRegex(ValueError, "prompt SHA-256 differs for 'two'"):
            agg.run(self.config, self.output, self.root)
        self.save_batch(folder)
        save(self.input / "run_settings.json", {"headers": "remove"})
        with self.assertRaisesRegex(ValueError, "mix include/remove"):
            agg.run(self.config, self.output, self.root)
        save(self.input / "run_settings.json", {"headers": "include"})
        (self.input / "paper_one.json").write_bytes(b"other text")
        with self.assertRaisesRegex(ValueError, "content differs"):
            agg.run(self.config, self.output, self.root)
        self.assertFalse(self.output.exists())

    def test_panel_rejects_reassigned_comment_ids_and_identifies_verified_segments(self):
        rows = [dict(row, comment_text=f"Source text for {row['paper_id']}.") for row in self.rows]
        digest = agg.segment_inventory_sha256(rows)
        for path in self.root.glob("M*/run_*/corpus_run.json"):
            state = json.loads(path.read_bytes())
            save(path, {**state, "segment_inventory_sha256": digest})
        inventory = self.input / "segmented_comments.jsonl"
        def supply(items):
            inventory.write_text("".join(json.dumps(row) + "\n" for row in items))
        supply([dict(rows[0], comment_text=rows[1]["comment_text"]), rows[1]])
        with self.assertRaisesRegex(ValueError, "segment inventory differs"):
            agg.run(self.config, self.output, self.root)
        self.assertFalse(self.output.exists())
        supply(reversed(rows))
        report = agg.run(self.config, self.output, self.root)
        self.assertEqual(report["prompt_provenance"]["run_inputs_with_verified_segments"], 9)
        manifest = json.loads((self.output / "manifest.json").read_bytes())
        self.assertEqual(manifest["segment_inventory_sha256"], digest)
        self.assertEqual(manifest["segment_inventory_papers"], list(self.ids))

    def test_prevents_incomplete_or_damaged_chat_manifest(self):
        folder = self.root / "M1/run_1"
        save(folder / "corpus_run.json", {"papers": self.records()[:1]})
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            agg.run(self.config, self.output, self.root)
        self.save_batch(folder)
        save(folder / "packet_manifest.json", {"papers": []})
        with self.assertRaisesRegex(ValueError, "packet manifest differs"):
            agg.run(self.config, self.output, self.root)
        (folder / "packet_manifest.json").unlink()
        save(folder / "corpus_run.json", {"papers": self.records(), "codings_sha256": sha(b"other votes")})
        with self.assertRaisesRegex(ValueError, "saved labels differ"):
            agg.run(self.config, self.output, self.root)
        self.assertFalse(self.output.exists())

    def test_unrecorded_legacy_and_partial_coverage(self):
        (self.root / "M3/run_1/corpus_run.json").unlink()
        proof = agg.run(self.config, self.output, self.root)["prompt_provenance"]
        self.assertEqual(proof["status"], "partial")
        self.assertEqual(proof["run_inputs_without_records"], 1)
        for path in self.root.glob("M*/run_*/corpus_run.json"):
            path.unlink()
        historical = agg.run(self.config, self.root / "historical", self.root)
        self.assertNotIn("prompt_provenance", historical)
        self.assertEqual(historical["corpus"]["comments"], 2)


if __name__ == "__main__":
    unittest.main()
