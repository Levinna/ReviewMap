import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gui_sources as sources, iclr_corpus


class StudyTest(unittest.TestCase):
    def test_index_contains_both_study_batches_and_only_display_fields(self):
        rows = sources.study_index()
        self.assertEqual(len(rows), 500)
        self.assertEqual(len({r["paper_id"] for r in rows}), 500)
        self.assertTrue(all(set(r) == {"paper_id", "title"} and r["title"] for r in rows))
        self.assertTrue(next(r for r in rows if r["paper_id"] == "v2oYZJ7Exo")["title"].startswith("From atom"))

    def test_verification_uses_fresh_report_and_cleans_up(self):
        report = {
            "main_corpus": dict(papers=2, comments=9, reviewer_paper_instances=4,
                                act_distribution=dict(ASM=5, CAL=3, FLAG=1), zero_CAL_reviews=1),
            "human_validation": {"comments": 3},
            "header_sensitivity": {"final_act_agreement_percent": 90.0},
        }
        outputs = []

        def run(args, **kwargs):
            self.assertTrue(kwargs["check"])
            self.assertIn(str(ROOT / "reproduce.py"), args)
            output = Path(args[args.index("--output") + 1])
            outputs.append(output)
            output.mkdir()
            (output / "results.json").write_text(json.dumps(report), encoding="utf-8")

        with patch.object(subprocess, "run", side_effect=run):
            result = sources.reproduce_study()
        self.assertEqual(result, dict(completed=True, matched=True, papers=2, comments=9, reviews=4,
                                      acts=dict(ASM=5, CAL=3, FLAG=1), zero_cal=1, dev_comments=3,
                                      final_act_agreement_percent=90.0))
        self.assertFalse(outputs[0].parent.exists())

    def test_failed_verification_hides_paths_and_removes_temporary_output(self):
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "private")) as run:
            with self.assertRaisesRegex(ValueError, "verification failed") as failure:
                sources.reproduce_study()
        output = Path(run.call_args.args[0][-1])
        self.assertFalse(output.parent.exists())
        self.assertNotIn("private", str(failure.exception))
        self.assertNotIn(str(ROOT), str(failure.exception))


class PublicForumTest(unittest.TestCase):
    def setUp(self):
        self.fixture = ROOT / "examples/iclr2024.json"
        self.note = json.loads(self.fixture.read_bytes())["notes"][0]
        self.empty = dict(self.note, id="Empty", forum="Empty", details={"directReplies": []})

    def test_first_eligible_matches_cli_and_closes_the_snapshot(self):
        closed = []

        def stream():
            try:
                yield self.empty
                yield self.note
                self.fail("Reader continued after finding a reviewed paper")
            finally:
                closed.append(True)

        with patch.object(iclr_corpus, "snapshot_records", return_value=stream()) as read:
            result = sources.iclr_record("2024", " ")
        read.assert_called_once_with(iclr_corpus.snapshot_source(2024)["url"])
        self.assertTrue(closed)
        expected = next(iclr_corpus.iter_forums(2024, notes_file=self.fixture))
        self.assertEqual(result, iclr_corpus.normalize_forum(2024, expected))
        self.assertEqual([c["comment_id"] for c in result[3]], ["S1", "W1"])

    def test_explicit_forum_keeps_only_public_official_review_fields(self):
        replies = self.note["details"]["directReplies"]
        replies.append(dict(replies[0], id="Private", readers=["restricted"]))
        replies[0]["content"]["weaknesses"]["readers"] = ["restricted"]
        records = (n for n in [self.empty, self.note])
        with patch.object(iclr_corpus, "snapshot_records", return_value=records):
            paper, meta, raw, comments = sources.iclr_record(2024, " Demo2024 ")
        self.assertEqual(paper["paper_id"], "Demo2024")
        self.assertEqual([r["review_id"] for r in meta], ["DemoRev1"])
        self.assertEqual(list(raw[0]["source_fields"]), ["strengths"])
        self.assertEqual([c["comment_id"] for c in comments], ["S1"])

    def test_missing_or_empty_forum_never_substitutes_another_one(self):
        for forum_id in ("Unknown", "Empty"):
            with self.subTest(forum_id=forum_id):
                records = (n for n in [self.note, self.empty])
                with patch.object(iclr_corpus, "snapshot_records", return_value=records):
                    with self.assertRaises(ValueError):
                        sources.iclr_record(2024, forum_id)

    def test_invalid_input_rejected_before_opening_a_stream(self):
        with patch.object(iclr_corpus, "snapshot_records") as read:
            for year in (None, "", 2015, 2016, 2027, 2024.0, True, "2024/invalid"):
                with self.subTest(year=year), self.assertRaises(ValueError):
                    sources.iclr_record(year)
            for forum_id in ("https://example.org", "../record", ["Demo2024"], 42):
                with self.subTest(forum_id=forum_id), self.assertRaises(ValueError):
                    sources.iclr_record(2024, forum_id)
        read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
