import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chat_corpus as corpus


def answer(uid, newline="\n"):
    return newline.join(("## Claims", "1. A claim.",
                         "| comment_id | code | claim_relevant | standard_relevant | grounded | note |",
                         f"| {uid} | FLAG | NA | NA | NA | 어려움 |", ""))


class ManualCorpusTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.prompts = self.work / "prompts"
        self.prompts.mkdir()
        (self.prompts / "run_settings.json").write_text('{"headers":"include"}')
        self.packets = self.work / "chat"
        self.replies = self.packets / "replies"
        self.run = self.work / "run"
        for pid in ("A", "B"):
            prompt = dict(paper_id=pid, system_message="Instructions", user_message="Score: 6",
                          num_comments=1, expected_comment_ids=[pid + "_Q1"])
            (self.prompts / f"paper_{pid}.json").write_bytes(corpus.json_bytes(prompt))
        corpus.export_packets(self.prompts, self.packets)
        for pid in ("A", "B"):
            (self.replies / f"paper_{pid}.md").write_bytes(answer(pid + "_Q1", "\r\n").encode())

    def test_complete_run_is_portable_and_preserves_source_bytes(self):
        expected = (self.prompts / "paper_A.json").read_bytes()
        shutil.rmtree(self.prompts)
        corpus.import_replies(self.packets, self.replies, self.run, "My model", "separate", "r3")
        rows = [json.loads(line) for line in (self.run / "all_codings.jsonl").read_text().splitlines()]
        self.assertEqual([(r["paper_id"], r["reviewer_id"], r["code"]) for r in rows],
                         [("A", "Reviewer_A", "FLAG"), ("B", "Reviewer_B", "FLAG")])
        packet = self.packets / "paper_A"
        self.assertEqual((packet / "prompt.json").read_bytes(), expected)
        self.assertEqual((packet / "system.txt").read_text(), "Instructions")
        self.assertIn("Score: 6", (packet / "combined.txt").read_text())
        record = json.loads((self.run / "corpus_run.json").read_text())
        self.assertTrue(record["valid"])
        self.assertEqual(record["codings_sha256"], corpus.digest((self.run / "all_codings.jsonl").read_bytes()))
        self.assertEqual(record["headers"], "include")
        self.assertEqual(record["packet_manifest_sha256"], (self.replies / corpus.STAMP).read_text().strip())
        paper = self.run / "papers/paper_A"
        raw = (paper / "source_reply.md").read_bytes()
        self.assertEqual(raw, (self.replies / "paper_A.md").read_bytes())
        self.assertEqual(record["papers"][0]["source_reply_sha256"], corpus.digest(raw))
        status = json.loads((paper / "run.json").read_text())
        self.assertEqual(status["prompt_sha256"], corpus.digest(expected))
        self.assertEqual((status["model"], status["model_revision"], status["roles"]), ("My model", "r3", "separate"))
        with self.assertRaisesRegex(ValueError, "not empty"):
            corpus.import_replies(self.packets, self.replies, self.run, "My model")

    def test_rejects_wrong_condition_and_edited_exported_packet(self):
        first = self.prompts / "paper_A.json"
        prompt = json.loads(first.read_text())
        prompt["user_message"] = "Score removed"
        first.write_bytes(corpus.json_bytes(prompt))
        other = self.work / "without_headers"
        corpus.export_packets(self.prompts, other)
        with self.assertRaisesRegex(ValueError, "ID of the exported packets"):
            corpus.import_replies(other, self.replies, self.run, "fixture")
        self.assertFalse(self.run.exists())
        for name in ("combined.txt", "prompt.json"):
            with self.subTest(name=name):
                file = self.packets / "paper_B" / name
                original = file.read_bytes()
                file.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "differs from its manifest"):
                    corpus.import_replies(self.packets, self.replies, self.run, "fixture")
                self.assertFalse(self.run.exists())
                file.write_bytes(original)

    def test_packet_binds_segment_inventory_to_imported_run(self):
        fingerprint = "3" * 64
        (self.prompts / "run_settings.json").write_text(json.dumps(dict(segment_inventory_sha256=fingerprint)))
        packets = self.work / "with-inventory"
        corpus.export_packets(self.prompts, packets)
        manifest_path = packets / corpus.MANIFEST
        manifest = json.loads(manifest_path.read_bytes())
        self.assertEqual(manifest["segment_inventory_sha256"], fingerprint)
        replies = packets / "replies"
        for reply in self.replies.glob("*.md"):
            shutil.copyfile(reply, replies / reply.name)
        corpus.import_replies(packets, replies, self.run, "fixture")
        self.assertEqual(json.loads((self.run / "corpus_run.json").read_bytes())["segment_inventory_sha256"],
                         fingerprint)
        manifest["segment_inventory_sha256"] = "invalid"
        payload = corpus.json_bytes(manifest)
        manifest_path.write_bytes(payload)
        (replies / corpus.STAMP).write_text(corpus.digest(payload))
        with self.assertRaisesRegex(ValueError, "segment_inventory_sha256"):
            corpus.import_replies(packets, replies, self.work / "invalid-run", "fixture")

    def test_missing_extra_or_swapped_replies(self):
        a = self.replies / "paper_A.md"
        a.rename(self.replies / "paper_wrong.md")
        with self.assertRaisesRegex(ValueError, "missing .*paper_A.md.*extra .*paper_wrong.md"):
            corpus.import_replies(self.packets, self.replies, self.run, "fixture")
        self.assertFalse(self.run.exists())
        (self.replies / "paper_wrong.md").rename(a)
        b = self.replies / "paper_B.md"
        original = a.read_bytes()
        a.write_bytes(b.read_bytes())
        b.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "Invalid replies for paper_A, paper_B"):
            corpus.import_replies(self.packets, self.replies, self.run, "fixture")
        self.assertFalse((self.run / "all_codings.jsonl").exists())
        report = json.loads((self.run / "corpus_run.json").read_text())
        self.assertFalse(report["valid"])
        self.assertNotIn("codings_sha256", report)
        for result in report["papers"]:
            dest = self.run / "papers" / ("paper_" + result["paper_id"])
            self.assertFalse(result["valid"])
            self.assertIn("Missing IDs", result["issue"])
            self.assertTrue((dest / "reply.md").exists())
            self.assertTrue((dest / "format-request.txt").exists())
            self.assertFalse((dest / "all_codings.jsonl").exists())

    def test_one_invalid_preserves_successes_and_raw_failed_reply(self):
        (self.replies / "paper_B.md").write_bytes(b"bad-\xff")
        with self.assertRaisesRegex(ValueError, "Invalid replies for paper_B"):
            corpus.import_replies(self.packets, self.replies, self.run, "fixture")
        self.assertFalse((self.run / "all_codings.jsonl").exists())
        self.assertTrue((self.run / "papers/paper_A/all_codings.jsonl").is_file())
        self.assertEqual((self.run / "papers/paper_B/source_reply.md").read_bytes(), b"bad-\xff")
        self.assertFalse(json.loads((self.run / "papers/paper_B/run.json").read_text())["valid"])


if __name__ == "__main__":
    unittest.main()
