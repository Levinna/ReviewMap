import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate_v2 import coding_key
from chat_annotation import COLUMNS, coding_rows, json_codings


PROMPT = {"paper_id": "demo", "system_message": "Use the guideline.", "user_message": "Evaluate all rows.",
          "expected_comment_ids": ["a_b_R1", "a_b_B2"], "num_comments": 2}
HEADER = "| " + " | ".join(COLUMNS) + " |"
ANSWER = (f"### Claims\n1. Test claim\n\n### Coding Results\n{HEADER}\n|---|---|---|---|---|---|\n"
          "| a_b_R1 | ASM | yes | no | NA | A \\| B |\n"
          "| a_b_B2 | CAL | NA | NA | yes | |\n")


class ChatTests(unittest.TestCase):
    def test_native_schema_and_keys(self):
        rows = coding_rows(PROMPT, ANSWER)
        self.assertEqual([coding_key(row) for row in rows], [("demo", key) for key in PROMPT["expected_comment_ids"]])
        self.assertEqual(rows[0]["note"], "A | B")
        self.assertEqual(rows[1]["grounded"], "yes")

    def test_rejects_bad_coverage_and_invalid_attributes(self):
        for invalid in (ANSWER.replace("a_b_B2", "unlisted-id"), ANSWER.replace("a_b_B2", "a_b_R1"),
                        ANSWER.replace("| ASM | yes | no |", "| ASM | no | no |"),
                        ANSWER.replace("| CAL | NA | NA | yes", "| CAL | yes | NA | yes"),
                        ANSWER + "| invented | FLAG | NA | NA | NA | |", ANSWER.rsplit("\n", 2)[0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                coding_rows(PROMPT, invalid)

    def test_public_entry_points(self):
        requests = []
        class CompletionHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                body = json.dumps({"model": "fixture", "choices": [{"message": {"content": ANSWER},
                                   "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            prompt = work / "paper_demo.json"
            prompt.write_text(json.dumps(PROMPT))
            def cli(command, directory, *args, check=True):
                return subprocess.run([sys.executable, str(ROOT / "scripts/chat_annotation.py"), command, "--prompt",
                                       str(prompt), "--output", str(work / directory), *args],
                                      check=check, capture_output=True, text=True)

            cli("export", "packet")
            for role in ("system", "user"):
                self.assertEqual((work / "packet" / f"{role}.txt").read_text(), PROMPT[f"{role}_message"])
            self.assertEqual((work / "packet/combined.txt").read_text(),
                             f"Annotation instructions\n\n{PROMPT['system_message']}\n\n"
                             f"Paper and review comments\n\n{PROMPT['user_message']}")
            with HTTPServer(("127.0.0.1", 0), CompletionHandler) as server:
                thread = Thread(target=server.handle_request, daemon=True)
                thread.start()
                cli("run", "api", "--model", "fixture", "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                    "--temperature", ".4", "--max-tokens", "777", "--seed", "123")
                thread.join(timeout=3)
            self.assertEqual(requests, [("/v1/chat/completions", {
                "model": "fixture", "messages": [{"role": role, "content": PROMPT[f"{role}_message"]}
                                                for role in ("system", "user")],
                "max_tokens": 777, "temperature": .4, "seed": 123})])
            cli("import", "manual", "--model", "fixture", "--reply", str(work / "api/reply.md"))
            self.assertEqual((work / "api/all_codings.jsonl").read_bytes(),
                             (work / "manual/all_codings.jsonl").read_bytes())
            self.assertTrue(json.loads((work / "api/run.json").read_text())["valid"])
            self.assertEqual(json.loads((work / "manual/run.json").read_text())["roles"], "combined")
            invalid = work / "incomplete.md"
            invalid.write_text(ANSWER.replace("a_b_B2", "other_R1"))
            result = cli("import", "invalid", "--model", "fixture", "--reply", str(invalid), check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Extra IDs", result.stderr)
            self.assertFalse((work / "invalid/all_codings.jsonl").exists())
            self.assertEqual((work / "invalid/reply.md").read_text(), invalid.read_text())
            cli("import", "manual-repair", "--model", "fixture", "--reply", str(work / "api/reply.md"),
                "--repair-of", str(work / "invalid"))
            repaired = json.loads((work / "manual-repair/run.json").read_text())
            self.assertEqual([a["valid"] for a in repaired["attempts"]], [False, True])
            self.assertEqual((work / "manual-repair/first-reply.md").read_bytes(), invalid.read_bytes())
            self.assertEqual((work / "manual-repair/all_codings.jsonl").read_bytes(),
                             (work / "api/all_codings.jsonl").read_bytes())


    def test_json_schema_http_and_validation(self):
        requests = []
        label = {"code": "ASM", "claim_relevant": "yes",
                 "standard_relevant": "no", "grounded": "NA", "note": "A | B"}
        other = {"code": "CAL", "claim_relevant": "NA",
                 "standard_relevant": "NA", "grounded": "yes", "note": ""}
        rid, bid = PROMPT["expected_comment_ids"]
        reply = {"claims": ["Claim"], "rows": {rid: label, bid: other}}
        raw = json.dumps(reply)
        with self.assertRaisesRegex(ValueError, "repeated object key"):
            json_codings(PROMPT, raw.replace(f'"{bid}"', f'"{rid}"'))
        for bad in ({rid: label}, {rid: dict(label, grounded="yes"), bid: other},
                    {rid: dict(label, claim_relevant="no"), bid: other},
                    {rid: label, bid: dict(other, unknown=1)}, {rid: label, "X_B2": other}):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                json_codings(PROMPT, json.dumps(dict(reply, rows=bad)))
        key = "test-value-not-a-real-credential"

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.headers.get("Authorization"),
                                 json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                content = json.dumps({"model": "fixture", "choices": [{"message": {"content": raw}}]})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(content.encode())

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as temp, HTTPServer(("127.0.0.1", 0), Handler) as server:
            work = Path(temp)
            prompt = work / "paper_demo.json"
            prompt.write_text(json.dumps(PROMPT))
            output = work / "run"
            thread = Thread(target=server.handle_request, daemon=True)
            thread.start()
            result = subprocess.run([sys.executable, str(ROOT / "scripts/chat_annotation.py"), "run",
                                     "--prompt", str(prompt), "--output", str(output), "--model", "fixture",
                                     "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                                     "--api-key-env", "REVIEWMAP_TEST_KEY", "--json-schema",
                                     "--token-parameter", "max_completion_tokens", "--omit-temperature"],
                                    env={**os.environ, "REVIEWMAP_TEST_KEY": key}, text=True, capture_output=True,
                                    check=True)
            thread.join(timeout=3)
            auth, request = requests[0]
            self.assertEqual(auth, "Bearer " + key)
            self.assertEqual(request["max_completion_tokens"], 4096)
            self.assertNotIn("max_tokens", request)
            self.assertNotIn("temperature", request)
            self.assertEqual(request["response_format"], json.loads((output / "response-format.json").read_text()))
            schema = request["response_format"]["json_schema"]["schema"]
            self.assertFalse(schema["additionalProperties"])
            mapping = schema["properties"]["rows"]
            self.assertEqual(mapping["required"], PROMPT["expected_comment_ids"])
            self.assertEqual(mapping["properties"], {uid: {"$ref": "#/$defs/coding_row"}
                                                   for uid in PROMPT["expected_comment_ids"]})
            self.assertFalse(mapping["additionalProperties"])
            variants = schema["$defs"]["coding_row"]["anyOf"]
            asm_pairs = set()
            for variant, act in zip(variants, ("ASM", "ASM", "CAL", "FLAG"), strict=True):
                self.assertFalse(variant["additionalProperties"])
                self.assertEqual(set(variant["required"]), set(COLUMNS[1:]))
                fields = variant["properties"]
                self.assertEqual(fields["code"]["enum"], [act])
                self.assertEqual(fields["grounded"]["enum"], ["yes", "no"] if act == "CAL" else ["NA"])
                if act == "ASM":
                    asm_pairs.update((a, b) for a in fields["claim_relevant"]["enum"]
                                     for b in fields["standard_relevant"]["enum"])
            self.assertEqual(asm_pairs, {("yes", "yes"), ("yes", "no"), ("no", "yes")})
            self.assertEqual(request["messages"][1]["content"],
                             PROMPT["user_message"] + "\n\n" + (output / "json-instructions.txt").read_text())
            self.assertEqual((output / "reply.json").read_text(), raw)
            self.assertEqual(json.loads((output / "run.json").read_text())["response_format"], "json_schema")
            self.assertEqual([json.loads(l) for l in (output / "all_codings.jsonl").read_text().splitlines()],
                             coding_rows(PROMPT, ANSWER))
            self.assertNotIn(key, result.stdout + result.stderr)
            self.assertTrue(all(key not in file.read_text() for file in output.iterdir()))

    def test_keyed_endpoint_refuses_redirect_before_contacting_other_origin(self):
        visits = []

        class Destination(BaseHTTPRequestHandler):
            def do_GET(self):
                visits.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Destination) as other:
            class Redirect(BaseHTTPRequestHandler):
                def do_POST(self):
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{other.server_port}/new")
                    self.end_headers()

                def log_message(self, *args):
                    pass

            serving = Thread(target=other.serve_forever, daemon=True)
            serving.start()
            try:
                with HTTPServer(("127.0.0.1", 0), Redirect) as server, tempfile.TemporaryDirectory() as temp:
                    work = Path(temp)
                    source = work / "input.json"
                    source.write_text(json.dumps(PROMPT))
                    thread = Thread(target=server.handle_request, daemon=True)
                    thread.start()
                    result = subprocess.run([sys.executable, str(ROOT / "scripts/chat_annotation.py"), "run",
                                             "--prompt", str(source), "--output", str(work / "result"), "--model", "fixture",
                                             "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--api-key-env",
                                             "REVIEWMAP_TEST_KEY"], text=True, capture_output=True,
                                            env={**os.environ, "REVIEWMAP_TEST_KEY": "synthetic-test-key"})
                    thread.join(timeout=3)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("redirected", result.stderr)
                    self.assertFalse((work / "result/all_codings.jsonl").exists())
            finally:
                other.shutdown()
                serving.join(timeout=3)
        self.assertEqual(visits, [])

    def test_format_repair(self):
        invalid = ANSWER.replace("| ASM | yes | no | NA", "| ASM | yes | no | no")
        for label, replies in (("valid-first", [ANSWER]), ("fixed", [invalid, ANSWER]),
                               ("still-invalid", [invalid, invalid])):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                prompt = work / "prompt.json"
                prompt.write_text(json.dumps(PROMPT))
                requests = []

                class Handler(BaseHTTPRequestHandler):
                    def do_POST(self):
                        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                        requests.append(req)
                        n = len(requests)
                        if n > len(replies):
                            self.send_error(400)
                            return
                        data = json.dumps({"model": "fixture", "usage": {"completion_tokens": n},
                                          "choices": [{"message": {"content": replies[n-1]}, "finish_reason": "stop"}]})
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(data.encode())

                    def log_message(self, *args):
                        pass

                with HTTPServer(("127.0.0.1", 0), Handler) as server:
                    thread = Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    try:
                        output = work / "output"
                        result = subprocess.run([sys.executable, str(ROOT / "scripts/chat_annotation.py"), "run",
                                                 "--prompt", str(prompt), "--output", str(output), "--model", "fixture",
                                                 "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                                                 "--retry-format"], capture_output=True)
                    finally:
                        server.shutdown()
                        thread.join(timeout=3)
                self.assertEqual(len(requests), len(replies))
                valid = replies[-1] == ANSWER
                self.assertEqual(result.returncode == 0, valid)
                self.assertEqual((output / "all_codings.jsonl").exists(), valid)
                status = json.loads((output / "run.json").read_text())
                self.assertEqual(status["valid"], valid)
                self.assertEqual(len(status["attempts"]), len(replies))
                self.assertEqual(status["request_attempts"], len(replies))
                self.assertEqual(status["format_repair_requests"], len(replies) - 1)
                for i, attempt in enumerate(status["attempts"]):
                    self.assertEqual((output / attempt["reply_file"]).read_text(), replies[i])
                    self.assertEqual(attempt["usage"]["completion_tokens"], i + 1)
                if len(replies) == 2:
                    correction = (output / "format-request.txt").read_text()
                    self.assertEqual(status["format_request_sha256"], hashlib.sha256(correction.encode()).hexdigest())
                    self.assertEqual(requests[1]["messages"], requests[0]["messages"] + [
                        {"role": "assistant", "content": invalid}, {"role": "user", "content": correction}])
                    self.assertIn("grounded must be NA", correction)
                    self.assertIn("a_b_R1, a_b_B2", correction)


if __name__ == "__main__":
    unittest.main()
