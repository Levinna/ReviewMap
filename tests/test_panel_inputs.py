from argparse import Namespace
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import aggregate_v2 as agg
from scripts import build_prompts, chat_annotation, validate_annotations


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class AgreementTest(unittest.TestCase):
    def test_fleiss_agreement_is_stable_with_pre_312_float_summation(self):
        def sequential_sum(values):
            total = 0
            for value in values:
                total += value
            return total

        # Three unanimous triples and two split triples, with 13, 1 and 1 votes overall.
        labels = [("ASM", "ASM", "ASM")] * 3 + [("ASM", "ASM", "CAL"), ("ASM", "ASM", "FLAG")]
        with patch.object(agg, "sum", sequential_sum, create=True):
            result = agg.agreement(labels, "fleiss")
        self.assertEqual(result["agreement"], 11 / 15)
        self.assertEqual(result["chance_agreement"], 19 / 25)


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

    def test_run_files_must_be_distinct_even_without_receipts(self):
        for path in self.root.glob("M*/run_*/corpus_run.json"):
            path.unlink()
        # Nine independently written files have exactly the same labels.
        agg.run(self.config, self.root / "independent", self.root)
        for folder in ("M1", "M3/../M1"):
            self.config["models"][2]["dirs"] = [folder]
            with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "Duplicate run file"):
                agg.run(self.config, self.output, self.root)
        self.config["models"][2]["dirs"] = ["M3"]
        source = self.root / "M3/run_1/all_codings.jsonl"
        target = self.root / "M3/run_3/all_codings.jsonl"
        for link in (target.symlink_to, target.hardlink_to):
            with self.subTest(link=link):
                target.unlink(missing_ok=True)
                try:
                    link(source)
                except (OSError, NotImplementedError) as error:
                    self.skipTest(f"File links unavailable: {error}")
                with self.assertRaisesRegex(ValueError, "Duplicate run file"):
                    agg.run(self.config, self.output, self.root)
        self.assertFalse(self.output.exists())

    def test_single_paper_from_prepared_batch_binds_only_its_segments(self):
        rows = [dict(row, comment_text="Original " + row["paper_id"]) for row in self.rows]
        papers = [dict(paper_id=pid, paper_title=pid, paper_abstract="Abstract.") for pid in self.ids]
        for name, data in (("papers", papers), ("reviews_metadata", rows), ("segmented_comments", rows)):
            (self.input / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
        prompts = self.root / "prepared"
        build_prompts.prepare_prompts(prompts, data_dir=self.input, headers="remove")
        reply = self.root / "reply.md"
        reply.write_text("| " + " | ".join(chat_annotation.COLUMNS) + " |\n| A_S1 | FLAG | NA | NA | NA | |\n")
        source = self.root / "source.jsonl"
        self.config["comments"] = [source.name]
        selected = rows[1]
        prompt = prompts / "paper_two.json"
        for model in self.config["models"]:
            folder = "single-" + model["name"]
            model["dirs"] = [folder]
            for number in (1, 2, 3):
                directory = self.root / folder / f"run_{number}"
                args = Namespace(command="import", prompt=prompt, reply=reply, output=directory,
                                 roles="combined", repair_of=None, model=model["name"], model_revision=None)
                chat_annotation.run(args)
        state = json.loads((directory / "run.json").read_bytes())
        self.assertEqual(state["segment_inventory_sha256"], agg.segment_inventory_sha256([selected]))
        self.assertEqual(state["headers"], "remove")
        labels = directory / "all_codings.jsonl"
        for field in ("comment_text", "comment_section"):
            save(source, dict(selected, **{field: "changed"}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "segment inventory differs"):
                agg.run(self.config, self.output, self.root)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "fingerprint differs"):
                validate_annotations.compare([source], [labels], [source])
        save(source, selected)
        report = agg.run(self.config, self.output, self.root)
        self.assertEqual(report["prompt_provenance"]["run_inputs_with_verified_segments"], 9)
        validate_annotations.compare([source], [labels], [source])

        args.output = self.root / "damaged"
        original = prompt.read_bytes()
        prompt.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "prompt SHA-256 differs"):
            chat_annotation.run(args)
        prompt.write_bytes(original)
        save(prompts / "segmented_comments.jsonl", selected)
        with self.assertRaisesRegex(ValueError, "segment_inventory_sha256"):
            chat_annotation.run(args)
        self.assertFalse(args.output.exists())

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
