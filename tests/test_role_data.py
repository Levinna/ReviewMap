import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import aggregate_v2 as agg
from scripts.role_data import load_paper


class StudyPaperTest(unittest.TestCase):
    def test_split_vote_with_exact_text_score_and_conditional_grounding(self):
        paper = load_paper("v2oYZJ7Exo")
        self.assertEqual(paper["models"], ["Qwen", "Nemotron", "Gemma"])
        self.assertTrue(paper["title"].startswith("From atom to space"))
        self.assertEqual(len(paper["comments"]), 40)
        row = next(r for r in paper["comments"]
                   if (r["reviewer_id"], r["comment_id"]) == ("Reviewer_LnWH", "W1"))
        self.assertTrue(row["comment_text"].startswith("- **Trivial target properties**"))
        self.assertEqual((row["comment_section"], row["score"]), ("Weakness", 2))
        self.assertEqual(row["votes"], ["ASM", "CAL", "CAL"])
        self.assertEqual(row["code"], "CAL")
        self.assertEqual(row["fields"], {"grounded": dict(value="yes", yes=2, no=0, eligible=2)})

    def test_last_raw_duplicate_and_missing_run(self):
        # Gemma runs 2 and 3 end with ASM after CAL. Nemotron has only run 2.
        for pid, reviewer, cid, index in (("oka09rPYGR", "Reviewer_7ybE", "W1", 2),
                                          ("CiZMMAFQR3", "Reviewer_5MwV", "S4", 1)):
            row = next(r for r in load_paper(pid)["comments"]
                       if (r["reviewer_id"], r["comment_id"]) == (reviewer, cid))
            self.assertEqual(row["votes"][index], "ASM")

    def test_unknown_paper_and_incomplete_arguments(self):
        with self.assertRaisesRegex(ValueError, "No comments"):
            load_paper("unknown")
        for kwargs in (dict(panel=ROOT), dict(comments=ROOT)):
            with self.assertRaisesRegex(ValueError, "together"):
                load_paper("v2oYZJ7Exo", **kwargs)


class PreparedPaperTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.comments = root / "segmented_comments.jsonl"
        self.panel = root / "panel"
        self.pid = "예시"
        rows = [dict(paper_id=pid, reviewer_id="review-A", comment_id=cid,
                     comment_text=f"Source {cid}.", comment_section="Discussion")
                for pid, cid in [(self.pid, "C2"), ("other", "C1"), (self.pid, "C1"), (self.pid, "C3")]]
        agg.write_jsonl(self.comments, rows)
        models = []
        for name, vote in (("alpha", "yes"), ("Beta", "no"), ("Third", None)):
            models.append(dict(name=name, dirs=[name]))
            labels = [dict(row, code="ASM", claim_relevant="yes", standard_relevant="no")
                      for row in rows[1:3]]
            if vote:
                labels.append(dict(rows[0], code="CAL", grounded=vote))
            for n in (1, 2, 3):
                path = root / name / f"run_{n}"
                path.mkdir(parents=True)
                agg.write_jsonl(path / "all_codings.jsonl", labels)
        agg.run(dict(condition="demo", comments=[str(self.comments)], models=models), self.panel, root)

    def load(self):
        return load_paper(self.pid, comments=self.comments, panel=self.panel)

    def test_source_order_unresolved_attribute_and_missing_votes(self):
        paper = self.load()
        self.assertEqual(paper["models"], ["alpha", "Beta", "Third"])
        self.assertEqual(paper["title"], "")
        self.assertEqual([row["comment_id"] for row in paper["comments"]], ["C2", "C1", "C3"])
        cal, asm, missing = paper["comments"]
        self.assertIsNone(cal["score"])
        self.assertEqual(cal["reviewer_id"], "review-A")
        self.assertEqual(cal["votes"], ["CAL", "CAL", None])
        self.assertEqual(cal["fields"], {"grounded": dict(value="unresolved", yes=1, no=1, eligible=2)})
        self.assertEqual(set(asm["fields"]), {"claim_relevant", "standard_relevant"})
        self.assertEqual(missing["votes"], [None] * 3)
        self.assertIsNone(missing["code"])
        self.assertEqual(missing["fields"], {})

    def test_same_ids_different_source(self):
        self.comments.write_bytes(self.comments.read_bytes().replace(b"Source", b"Different"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load()

    def test_wrong_segment_digest(self):
        path = self.panel / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest.update(segment_inventory_sha256="0" * 64, segment_inventory_papers=["other", self.pid])
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Segment inventory"):
            self.load()

    def test_mismatched_model_order(self):
        path = self.panel / "summary.json"
        summary = json.loads(path.read_bytes())
        summary["model_order"].reverse()
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "ordered models"):
            self.load()

    def test_changed_model_or_final_disagrees_with_votes(self):
        for filename in ("models/alpha.jsonl", "final_consensus.jsonl"):
            path = self.panel / filename
            original = path.read_bytes()
            path.write_bytes(original.replace(b'"code": "CAL"', b'"code": "ASM"'))
            with self.assertRaisesRegex(ValueError, "consensus"):
                self.load()
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
