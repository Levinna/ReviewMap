from argparse import Namespace
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import annotate_corpus


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.prompts = self.work / "prompts"
        self.prompts.mkdir()
        self.out = self.work / "run_1"
        self.final = self.out / "all_codings.jsonl"
        self.requests = []
        self.replies = []
        for pid in ("a", "b"):
            prompt = {"paper_id": pid, "system_message": "Code the row.", "user_message": pid,
                      "expected_comment_ids": [pid + "_S1"], "num_comments": 1}
            (self.prompts / f"paper_{pid}.json").write_text(json.dumps(prompt))
        self.manifest = self.prompts / "manifest.json"
        self.manifest.write_text(json.dumps([dict(paper_id=pid, num_comments=1) for pid in ("a", "b")]))

        class Endpoint(BaseHTTPRequestHandler):
            def do_POST(handler):
                body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                self.requests.append(body)
                if not self.replies:
                    handler.send_error(503)
                    return
                reply = self.replies.pop(0)
                if isinstance(reply, dict):
                    handler.send_response(400)
                    handler.end_headers()
                    handler.wfile.write(json.dumps(reply).encode())
                    return
                model, content, *reason = reply
                response = json.dumps({"model": model, "choices": [{"message": {"content": content},
                                       "finish_reason": reason[0] if reason else "stop"}]})
                handler.send_response(200)
                handler.end_headers()
                handler.wfile.write(response.encode())

            def log_message(handler, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Endpoint)
        self.url = f"http://127.0.0.1:{server.server_port}/v1"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)

    def answer(self, pid, code="FLAG"):
        return json.dumps({"claims": [], "rows": {pid + "_S1": {"code": code, "claim_relevant": "NA",
                           "standard_relevant": "NA", "grounded": "NA", "note": "fixture"}}})

    def cli(self, *extra, mode="--json-schema"):
        return subprocess.run([sys.executable, str(ROOT / "scripts/annotate_corpus.py"),
                               "--prompts", str(self.prompts), "--output", str(self.out),
                               "--base-url", self.url, "--model", "fixture", mode, *extra],
                              timeout=10, text=True, capture_output=True)

    def test_endpoint_options_are_recorded_and_checked_on_resume(self):
        self.replies.extend([("fixture", self.answer(pid)) for pid in ("a", "b")])
        budget = ("--token-parameter", "max_completion_tokens", "--max-tokens", "800")
        options = (*budget, "--omit-temperature")
        result = self.cli(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        for payload in self.requests:
            self.assertEqual(payload["max_completion_tokens"], 800)
            self.assertNotIn("temperature", payload)
            self.assertNotIn("max_tokens", payload)
        record = json.loads((self.out / "corpus_run.json").read_text())
        self.assertEqual(record["condition"]["settings_requested"], {"max_completion_tokens": 800})
        self.assertEqual(self.cli(*options).returncode, 0)
        for changed in (budget, ("--omit-temperature", "--max-tokens", "800")):
            self.assertIn("run settings differ", self.cli(*changed, "--save-partial", "cached-only").stderr)
        for conflict in (("--temperature", "0", "--omit-temperature"), ("--omit-temperature", "--temperature", "0")):
            self.assertEqual(self.cli(*conflict).returncode, 2)
        self.assertEqual(len(self.requests), 2)

    def test_parameter_errors_do_not_echo_server_input(self):
        error = {"error": {"param": "max_tokens", "message": "unsupported field; echoed private data"}}
        self.replies.append(error)
        first = self.cli()
        self.assertIn("--token-parameter max_completion_tokens", first.stderr)
        self.assertNotIn("echoed private data", first.stderr)
        attempt = self.out / "papers/paper_a/attempt_1/run.json"
        record = json.loads(attempt.read_text())
        self.assertEqual(record["settings_requested"], {"max_tokens": 4096, "temperature": 0.0})
        self.assertIn("HTTP 400", record["request_error"])
        self.assertNotIn("echoed private data", attempt.read_text())
        self.assertNotIn("echoed private data", (self.out / "corpus_status.json").read_text())

    def test_endpoint_errors_keep_specific_diagnostics_without_guessing_a_field(self):
        self.replies.extend([{"error": {"code": "context_length_exceeded", "param": "max_tokens"}},
                             {"error": "Model does not support this request; echoed private data"}])
        context = self.cli()
        self.assertIn("context window", context.stderr)
        self.assertNotIn("--token-parameter", context.stderr)
        unknown = self.cli()
        self.assertIn("HTTP 400", unknown.stderr)
        self.assertNotIn("Parameter", unknown.stderr)
        self.assertNotIn("echoed private data", unknown.stderr)
        self.assertIn("HTTP 503", self.cli().stderr)

    def test_retry_preserves_valid_and_failed_attempts_then_publishes_complete_corpus(self):
        self.replies.extend([("fixture", self.answer("a")), ("fixture", self.answer("b", "bad"))])
        failed = self.cli()
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("paper_b.json failed", failed.stderr)
        self.assertFalse(self.final.exists())
        self.assertFalse((self.out / "partial_codings.jsonl").exists())
        a = self.out / "papers/paper_a/attempt_1"
        b = self.out / "papers/paper_b/attempt_1"
        valid_status = (a / "run.json").read_bytes()
        self.assertFalse(json.loads((b / "run.json").read_text())["valid"])
        self.assertEqual((b / "reply.json").read_text(), self.answer("b", "bad"))

        changed = self.cli("--temperature", "0.25")
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("settings differ", changed.stderr)
        self.assertEqual(len(self.requests), 2)
        self.replies.append(("fixture", self.answer("b")))
        success = self.cli()
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertEqual(len(self.requests), 3)

        self.assertEqual([r["messages"][1]["content"][0] for r in self.requests], ["a", "b", "b"])
        self.assertEqual((a / "run.json").read_bytes(), valid_status)
        self.assertTrue((b.parent / "attempt_2/run.json").exists())
        self.assertEqual([json.loads(line)["paper_id"] for line in self.final.read_text().splitlines()], ["a", "b"])
        completed = self.final.read_bytes()
        receipt = self.out / "corpus_run.json"
        self.assertEqual(json.loads(receipt.read_bytes())["codings_sha256"], sha256(completed).hexdigest())
        self.final.write_bytes(completed.replace(b'"FLAG"', b'"ASM"'))
        self.assertNotEqual(self.final.read_bytes(), completed)
        recovered = self.cli("--save-partial", "cached-only")
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        self.assertEqual(self.final.read_bytes(), completed)
        self.assertEqual(json.loads(receipt.read_bytes())["codings_sha256"], sha256(completed).hexdigest())
        self.assertEqual(self.cli().returncode, 0)
        self.assertEqual(self.final.read_bytes(), completed)
        self.assertEqual(len(self.requests), 3)

        with (self.prompts / "paper_b.json").open("a") as stream:
            stream.write("\n")
        changed = self.cli()
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("Prompts or run settings differ", changed.stderr)
        self.assertEqual(self.final.read_bytes(), completed)
        self.assertEqual(len(self.requests), 3)

    def test_truncation_partial_export_and_offline_recovery_account_for_all_requests(self):
        self.replies.extend([("fixture", self.answer("a")), ("fixture", self.answer("b"), "length")])
        failed = self.cli("--save-partial")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("finish_reason=length", failed.stderr)
        self.assertFalse(self.final.exists())
        partial = self.out / "partial_codings.jsonl"
        self.assertEqual(json.loads(partial.read_text())["paper_id"], "a")
        status = json.loads((self.out / "corpus_status.json").read_text())
        self.assertEqual(status["status"], "partial")
        self.assertEqual((status["expected_papers"], status["completed_papers"]), (2, 1))
        self.assertEqual((status["expected_comments"], status["completed_comments"]), (2, 1))
        self.assertEqual((status["paper_attempts"], status["request_attempts"], status["format_repair_requests"],
                          status["length_limited_replies"]), (2, 2, 0, 1))
        self.assertIn("finish_reason=length", status["papers"][1]["issue"])
        partial.unlink()
        offline = self.cli("--save-partial", "cached-only")
        self.assertEqual(offline.returncode, 0, offline.stderr)
        self.assertIn("Partial:", offline.stdout)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(status, json.loads((self.out / "corpus_status.json").read_text()))
        self.assertTrue(partial.is_file())
        self.replies.append(("fixture", self.answer("b")))
        done = self.cli()
        self.assertEqual(done.returncode, 0, done.stderr)
        status = json.loads((self.out / "corpus_status.json").read_text())
        self.assertEqual((status["status"], status["completed_papers"], status["completed_comments"],
                          status["request_attempts"], status["length_limited_replies"]), ("complete", 2, 2, 3, 1))
        self.assertEqual(status["labels_file"], self.final.name)
        self.assertFalse(partial.exists())

    def test_unsuccessful_format_request_counts_even_without_second_reply(self):
        self.replies.extend([("fixture", "invalid"),
                             {"error": {"message": "temperature unsupported; echoed private data"}}])
        failed = self.cli("--save-partial", "--token-parameter", "max_completion_tokens", mode="--retry-format")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("--omit-temperature", failed.stderr)
        self.assertNotIn("echoed private data", failed.stderr)
        self.assertEqual([r["max_completion_tokens"] for r in self.requests], [4096, 4096])
        attempt = (self.out / "papers/paper_a/attempt_1/run.json").read_text()
        self.assertIn("--omit-temperature", json.loads(attempt)["repair_request_error"])
        self.assertNotIn("echoed private data", attempt)
        report = json.loads((self.out / "corpus_status.json").read_text())
        self.assertEqual((report["request_attempts"], report["format_repair_requests"], report["paper_attempts"]),
                         (2, 1, 1))
        self.assertEqual([p["status"] for p in report["papers"]], ["incomplete", "unattempted"])
        self.assertEqual(report["completed_comments"], 0)
        self.assertEqual((self.out / "partial_codings.jsonl").read_bytes(), b"")

    def test_partial_run_continues_after_invalid_middle_paper_and_retries_only_that_paper(self):
        third = json.loads((self.prompts / "paper_b.json").read_bytes())
        third.update(paper_id="c", user_message="c", expected_comment_ids=["c_S1"])
        (self.prompts / "paper_c.json").write_text(json.dumps(third))
        entries = json.loads(self.manifest.read_bytes())
        self.manifest.write_text(json.dumps(entries + [{"paper_id": "c", "num_comments": 1}]))
        self.replies.extend([("fixture", self.answer("a")), ("fixture", "malformed"), ("fixture", self.answer("c"))])
        failed = self.cli("--save-partial")
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse(self.final.exists())
        partial = self.out / "partial_codings.jsonl"
        self.assertEqual([json.loads(line)["paper_id"] for line in partial.read_text().splitlines()], ["a", "c"])
        report = json.loads((self.out / "corpus_status.json").read_bytes())
        self.assertEqual([p["status"] for p in report["papers"]], ["complete", "incomplete", "complete"])
        self.replies.append(("fixture", self.answer("b")))
        resumed = self.cli("--save-partial")
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual([r["messages"][1]["content"][0] for r in self.requests], ["a", "b", "c", "b"])
        self.assertEqual([json.loads(line)["paper_id"] for line in self.final.read_text().splitlines()],
                         ["a", "b", "c"])
        self.assertFalse(partial.exists())

    def test_damaged_cache_and_changed_served_model_do_not_publish(self):
        self.replies.extend([("fixture", self.answer("a")), ("changed-model", self.answer("b"))])
        changed = self.cli()
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("reported different models", changed.stderr)
        self.assertFalse(self.final.exists())
        (self.out / "papers/paper_a/attempt_1/all_codings.jsonl").write_text("{}\n")
        damaged = self.cli()
        self.assertNotEqual(damaged.returncode, 0)
        self.assertIn("Saved labels or provenance differ", damaged.stderr)
        self.assertFalse(self.final.exists())
        self.assertEqual(len(self.requests), 2)

    def test_recovers_interrupted_publication_and_checks_saved_reply(self):
        self.replies.extend([("fixture", self.answer("a")), ("fixture", self.answer("b"))])
        done = self.cli()
        self.assertEqual(done.returncode, 0, done.stderr)
        complete = self.final.read_bytes()
        a = self.out / "papers/paper_a/attempt_1"
        (a / "all_codings.jsonl").replace(a / "all_codings.tmp")
        self.final.unlink()
        resumed = self.cli()
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(self.final.read_bytes(), complete)
        self.assertTrue((a / "all_codings.jsonl").is_file())
        (a / "reply.json").write_text("{}")
        corrupted = self.cli()
        self.assertNotEqual(corrupted.returncode, 0)
        self.assertIn("Saved reply differs", corrupted.stderr)
        self.assertFalse(self.final.exists())
        self.assertEqual((self.out / ".all_codings.previous").read_bytes(), complete)
        self.assertNotIn("codings_sha256", json.loads((self.out / "corpus_run.json").read_bytes()))
        self.assertEqual(len(self.requests), 2)

    def test_preflight_prompt_manifest_keyed_url_and_concurrent_writer(self):
        with annotate_corpus.output_lock(self.out):
            busy = self.cli()
            self.assertNotEqual(busy.returncode, 0)
            self.assertIn("Another process", busy.stderr)
        invalid = self.cli("--base-url", "https://reader:example@localhost/v1")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertNotIn("example", invalid.stderr)
        self.assertFalse((self.out / "corpus_run.json").exists())
        self.manifest.write_text(json.dumps([dict(paper_id="a", num_comments=1)]))
        mismatch = self.cli()
        self.assertNotEqual(mismatch.returncode, 0)
        self.assertIn("manifest.json", mismatch.stderr)
        self.assertFalse((self.out / "corpus_run.json").exists())
        self.assertEqual(self.requests, [])

    def test_manifest_order_digest_and_explicit_header_condition(self):
        entries = [{
            "paper_id": pid, "num_comments": 1, "prompt_file": f"/retired/workspace/paper_{pid}.json",
            "sha256": sha256((self.prompts / f"paper_{pid}.json").read_bytes()).hexdigest()
        } for pid in ("b", "a")]
        self.manifest.write_text(json.dumps([dict(entries[0], sha256="0" * 64), entries[1]]))
        mismatch = self.cli()
        self.assertNotEqual(mismatch.returncode, 0)
        self.assertIn("SHA-256 differs for 'b'", mismatch.stderr)
        self.assertEqual(self.requests, [])
        self.manifest.write_text(json.dumps(entries))
        settings = self.prompts / "run_settings.json"
        settings.write_text(json.dumps({"headers": "include", "inputs": [{"directory": "/private/fixture"}]}))
        self.replies.extend([("fixture", self.answer("b")), ("fixture", self.answer("a"))])
        done = self.cli()
        self.assertEqual(done.returncode, 0, done.stderr)
        receipt_text = (self.out / "corpus_run.json").read_text()
        self.assertNotIn("/private/fixture", receipt_text)
        self.assertNotIn("/retired/workspace", receipt_text)
        receipt = json.loads(receipt_text)
        self.assertEqual(receipt["condition"]["headers"], "include")
        self.assertEqual([paper["paper_id"] for paper in receipt["papers"]], ["b", "a"])
        self.assertEqual([json.loads(line)["paper_id"] for line in self.final.read_text().splitlines()], ["b", "a"])
        self.assertEqual([r["messages"][1]["content"][0] for r in self.requests], ["b", "a"])

        # Cached and verified labels stay readable during the whole routine resume.
        real_annotate = annotate_corpus.annotate_paper

        def verify_while_published(*args):
            self.assertTrue(self.final.is_file())
            return real_annotate(*args)

        cli_args = Namespace(prompts=self.prompts, output=self.out, model="fixture", model_revision=None,
                             base_url=self.url, temperature=0, max_tokens=4096, seed=None, timeout=300,
                             retry_format=False, json_schema=True, api_key_env=None)
        with patch.object(annotate_corpus, "annotate_paper", side_effect=verify_while_published), redirect_stderr(StringIO()):
            self.assertEqual(annotate_corpus.run(cli_args), self.final)
        settings.write_text(json.dumps({"headers": "remove"}))
        changed = self.cli()
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("run settings differ", changed.stderr)
        self.assertTrue(self.final.exists())
        self.assertEqual(len(self.requests), 2)

    def test_inventory_digest_validates_prepared_text_and_resumes_legacy_receipts(self):
        rows = [dict(paper_id=pid, reviewer_id=pid, comment_id="S1", comment_section="Strength",
                     comment_text=f"Comment {pid}") for pid in ("a", "b")]
        comments = self.prompts / "segmented_comments.jsonl"
        comments.write_text("".join(json.dumps(row) + "\n" for row in rows))
        fingerprint = annotate_corpus.segment_inventory_sha256(rows)
        settings = self.prompts / "run_settings.json"
        for bad in (None, "z" * 64, "0" * 64):
            with self.subTest(bad=bad):
                settings.write_text(json.dumps(dict(segment_inventory_sha256=bad)))
                result = self.cli()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("segment_inventory_sha256", result.stderr)
                self.assertFalse(self.out.exists())
        settings.write_text(json.dumps(dict(segment_inventory_sha256=fingerprint)))
        self.replies.extend([("fixture", self.answer(pid)) for pid in ("a", "b")])
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        path = self.out / "corpus_run.json"
        receipt = json.loads(path.read_bytes())
        self.assertEqual(receipt["segment_inventory_sha256"], fingerprint)
        comments.unlink()
        settings.write_text(json.dumps(dict(segment_inventory_sha256="1" * 64)))
        self.assertIn("run settings differ", self.cli().stderr)
        settings.write_text("{}")
        self.assertIn("run settings differ", self.cli().stderr)

        # Old records retain the provenance originally available, even if the prompt set has been upgraded.
        del receipt["segment_inventory_sha256"]
        path.write_text(json.dumps(receipt))
        settings.write_text(json.dumps(dict(segment_inventory_sha256=fingerprint)))
        resumed = self.cli()
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(json.loads(path.read_bytes()), receipt)
        self.assertEqual(len(self.requests), 2)
        self.assertIn("run settings differ", self.cli("--temperature", "0.3").stderr)


if __name__ == "__main__":
    unittest.main()
