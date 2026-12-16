import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_prompts, chat_annotation, corpus_adapter, gui_coding as gui, role_views


RECORD = dict(paper_id="example", title="Example", abstract="We report an improvement.", reviews=[
    dict(reviewer_id="Reviewer_A_1", score=0, confidence=3, sections={
        "Review": "Paper Summary: omitted\nStrengths:\n- A | B\n- Evidence."}),
    dict(reviewer_id="B", sections={"Other": "Unclear."})])
REPLY = r"""| comment_id | code | claim_relevant | standard_relevant | grounded | note |
|---|---|---|---|---|---|
| B_C1 | FLAG | NA | NA | NA | |
| A_1_C2 | CAL | NA | NA | no | |
| A_1_C1 | ASM | yes | no | NA | A \| B |
"""


class GuiCodingTests(unittest.TestCase):
    def test_preview_preserves_source_order_and_matches_cli_prompt(self):
        preview = gui.prepare(RECORD)
        rows = preview["comments"]
        self.assertEqual([row["id"] for row in rows], ["A_1_C1", "A_1_C2", "B_C1"])
        self.assertEqual(rows[0], dict(id="A_1_C1", reviewer_id="Reviewer_A_1", comment_id="C1",
                                       comment_section="Strength", comment_text="- A | B", score=0))
        self.assertIsNone(rows[2]["score"])
        self.assertIn(r"- A \| B", preview["prompt"])
        self.assertNotIn("(score:", preview["prompt"])
        self.assertIn("(score: 0, confidence: 3)", gui.prepare(RECORD, "include")["prompt"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_adapter.write_corpus(root / "corpus", [corpus_adapter.normalize_sections(RECORD)], provenance={})
            build_prompts.prepare_prompts(root / "prompts", data_dir=root / "corpus", headers="remove")
            cli = chat_annotation.load_prompt(root / "prompts/paper_example.json")
            self.assertEqual(preview["prompt"], chat_annotation.combined_message(cli))

    def test_empty_or_invalid_input(self):
        summary = [{"reviewer_id": "A", "sections": {"Review": "Paper Summary: Synopsized."}}]
        for record in (None, {}, dict(RECORD, reviews=summary), dict(RECORD, reviews=[]),
                       dict(RECORD, reviews=[{}]), dict(RECORD, paper_id="../example")):
            with self.subTest(record=record), self.assertRaises(ValueError):
                gui.prepare(record)
        with self.assertRaisesRegex(ValueError, "headers"):
            gui.prepare(RECORD, "other")

    def test_chat_and_manual_reorder_the_reply_and_keep_only_one_vote(self):
        for source in ("chat", "manual"):
            paper = gui.classify(RECORD, answer=REPLY, source=source)
            self.assertEqual(paper["coding_source"], source)
            self.assertEqual(len(paper["models"]), 1)
            self.assertNotIn("answer", paper)
            asm, cal, flag = paper["comments"]
            self.assertEqual([r["votes"] for r in paper["comments"]], [["ASM"], ["CAL"], ["FLAG"]])
            self.assertEqual(asm["note"], "A | B")
            self.assertEqual(asm["fields"]["standard_relevant"], dict(value="no", yes=0, no=1, eligible=1))
            self.assertEqual(cal["fields"], {"grounded": dict(value="no", yes=0, no=1, eligible=1)})
            self.assertEqual(flag["fields"], {})
            self.assertIn("Reviewer_A_1", role_views.render(paper))

    def test_rejects_incomplete_or_invalid_answers(self):
        for bad in (None, [], "", REPLY.replace("A_1_C1", "A_1_C2"), REPLY.replace("ASM | yes", "ASM | no"),
                    REPLY.replace("CAL | NA", "CAL | yes"), REPLY.replace("B_C1", "B_C9")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gui.classify(RECORD, answer=bad, source="manual")
        with self.assertRaisesRegex(ValueError, "Extra IDs"):
            gui.classify(dict(RECORD, reviews=RECORD["reviews"][:1]), answer=REPLY)

    def test_demo_keeps_original_iclr_ids_and_applies_only_to_original_input(self):
        normalized = gui.demo_normalized()
        preview = gui.prepare_normalized(normalized, "include")
        self.assertEqual([r["comment_id"] for r in preview["comments"]], ["S1", "W1"])
        self.assertIn("(score: 6, confidence: 3)", preview["prompt"])
        original = chat_annotation.load_prompt(gui.EXAMPLES / "demo_prompt.json")
        self.assertNotEqual(chat_annotation.combined_message(original), preview["prompt"])
        with patch.object(chat_annotation, "coding_rows", wraps=chat_annotation.coding_rows) as parse:
            paper = gui.classify_normalized(normalized, "include", source="demo")
            parse.assert_called_once_with(original, gui.demo_answer())
        self.assertEqual(paper["models"], ["Qwen3-4B-Instruct-2507"])
        self.assertEqual(paper["coding_source"], "demo")
        self.assertEqual([r["code"] for r in paper["comments"]], ["ASM", "CAL"])
        self.assertIn("practitioner", paper["comments"][1]["note"])
        with self.assertRaisesRegex(ValueError, "original example"):
            gui.classify_normalized(normalized, "remove", source="demo")
        with self.assertRaisesRegex(ValueError, "original example"):
            gui.classify_normalized(normalized, "include", source="demo", answer=gui.demo_answer() + "edited")
        normalized[3][0]["comment_text"] = "Unrelated text."
        with self.assertRaisesRegex(ValueError, "original example"):
            gui.classify_normalized(normalized, "include", source="demo")


class EndpointTests(unittest.TestCase):
    def args(self, *options):
        parser = argparse.ArgumentParser()
        parser.add_argument("--model")
        chat_annotation.add_endpoint_options(parser)
        return parser.parse_args(["--base-url", "https://example.invalid/v1", "--model", "test", *options])

    @patch.object(chat_annotation, "fetch_reply")
    def test_api_uses_separate_messages_and_returns_unmodified_reply(self, fetch):
        reply = REPLY.replace("\n", "\r\n")
        fetch.return_value = (reply, {"finish_reason": "stop"})
        args = self.args()
        paper = gui.classify(RECORD, args=args)
        self.assertEqual((paper["models"], paper["coding_source"], paper["files"]["reply.md"]), (["test"], "api", reply))
        self.assertTrue(json.loads(paper["files"]["run.json"])["valid"])
        options, messages, _ = fetch.call_args.args
        self.assertFalse(options.output.parent.exists())
        self.assertFalse(hasattr(args, "output"))
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("A_1_C1", messages[1]["content"])
        self.assertNotIn("(score:", messages[1]["content"])

    @patch.object(chat_annotation, "fetch_reply")
    def test_rejects_ambiguous_and_truncated_requests_and_cleans_up(self, fetch):
        with self.assertRaises(ValueError):
            gui.classify(RECORD, args=self.args(), answer=REPLY)
        fetch.assert_not_called()
        fetch.return_value = (REPLY, {"finish_reason": "length"})
        with self.assertRaisesRegex(ValueError, "length") as caught:
            gui.classify(RECORD, args=self.args())
        self.assertEqual(caught.exception.files["reply.md"], REPLY)
        self.assertFalse(json.loads(caught.exception.files["run.json"])["valid"])
        self.assertFalse(fetch.call_args.args[0].output.parent.exists())

    @patch.object(chat_annotation, "fetch_reply")
    def test_only_explicit_retry_returns_the_corrected_reply(self, fetch):
        malformed = ("missing coding table", {"finish_reason": "stop"})
        fetch.return_value = malformed
        with self.assertRaises(chat_annotation.InvalidReply):
            gui.classify(RECORD, args=self.args())
        fetch.assert_called_once()
        fetch.reset_mock()
        fetch.side_effect = [malformed, (REPLY, {"finish_reason": "stop"})]
        paper = gui.classify(RECORD, args=self.args("--retry-format"))
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(paper["files"]["reply.md"], REPLY)
        self.assertEqual(paper["files"]["first-reply.md"], malformed[0])
        self.assertFalse(fetch.call_args.args[0].output.parent.exists())

    @patch.object(chat_annotation, "fetch_reply")
    def test_uses_cli_validation_for_structured_output(self, fetch):
        flag = dict(code="FLAG", claim_relevant="NA", standard_relevant="NA", grounded="NA", note="")
        answer = json.dumps(dict(claims=[], rows={uid: flag for uid in ("B_C1", "A_1_C2", "A_1_C1")}))
        fetch.return_value = (answer, {"finish_reason": "stop"})
        paper = gui.classify(RECORD, "include", args=self.args("--json-schema"))
        self.assertEqual(fetch.call_args.args[2]["type"], "json_schema")
        self.assertEqual([r["votes"] for r in paper["comments"]], [["FLAG"]] * 3)
        self.assertEqual(paper["files"]["reply.json"], answer)


if __name__ == "__main__":
    unittest.main()
