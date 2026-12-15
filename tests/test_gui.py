"""Exercise the GUI at its loopback boundary without a network service."""

import argparse
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from threading import Thread
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import gui, gui_coding


class InterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = gui.make_server()
        cls.worker = Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def post(self, path, data, **headers):
        fields = {"Content-Type": "application/json", "Origin": "http://" + self.server.host,
                  "X-ReviewMap": self.server.session.token, **headers}
        with closing(HTTPConnection(self.server.host, timeout=5)) as conn:
            conn.request("POST", "/api/" + path, json.dumps(data).encode(), fields)
            reply = conn.getresponse()
            self.assertEqual(reply.headers["Cache-Control"], "no-store")
            return reply.status, json.load(reply)

    def test_private_session_and_limited_routes(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        for headers in ({"X-ReviewMap": ""}, {"Origin": "https://example.org"}, {"Host": "example.org"}):
            self.assertEqual(self.post("info", {}, **headers)[0], 403)
        with closing(HTTPConnection(self.server.host)) as conn:
            conn.request("GET", "/Data/PROVENANCE.json")
            self.assertEqual(conn.getresponse().status, 404)
        status, data = self.post("info", {})
        self.assertEqual(status, 200)
        self.assertEqual(len(data["study"]), 500)
        self.assertIsNone(data["model"])
        self.assertNotIn(self.server.session.token, json.dumps(data))

    def test_case_and_saved_reply_have_distinct_sources(self):
        status, result = self.post("study", {"paper_id": gui.role_views.CASE_PAPER})
        self.assertEqual(status, 200)
        self.assertTrue(result["appendix_g"])
        self.assertEqual(len(result["paper"]["models"]), 3)
        self.assertIn("Trivial target properties", result["html"])
        data = dict(source=dict(kind="demo"), mode="demo", headers="include")
        status, result = self.post("classify", data)
        self.assertEqual(status, 200)
        self.assertFalse(result["appendix_g"])
        self.assertEqual([r["code"] for r in result["paper"]["comments"]], ["ASM", "CAL"])
        self.assertEqual(self.post("classify", dict(data, headers="remove"))[0], 400)
        self.assertEqual(self.post("classify", dict(data, mode="api", confirmed=True))[0], 400)

    def test_public_forum_keeps_original_ids(self):
        with patch.object(gui.gui_sources, "iclr_record", return_value=gui_coding.demo_normalized()) as load:
            status, source = self.post("iclr", dict(year="2024", forum_id="Demo2024"))
            self.assertEqual(status, 200)
            data = dict(source=source, headers="remove")
            status, preview = self.post("prepare", data)
            self.assertTrue(preview["comments"][0]["id"].endswith("_S1"))
            status, result = self.post("classify", dict(data, mode="chat", answer=gui_coding.demo_answer()))
            self.assertEqual(result["paper"]["year"], 2024)
            self.assertEqual(result["paper"]["coding_source"], "chat")
            self.assertEqual(self.post("classify", dict(data, mode="demo", headers="include"))[0], 400)
            load.assert_called_once()

    def test_pasted_headers_and_untrusted_text(self):
        text = "Summary\nGeneral remark.\nStrengths\nEvidence.\nQuestions\nWhere?\nRating: 4\nConfidence: 3"
        record = dict(paper_id="paper", title="</script><script>unsafe()</script>", abstract="A claim.",
                      reviews=[dict(reviewer_id="A", score=4, confidence=3, sections={"Review": text})])
        data = dict(source=dict(kind="custom", record=record), headers="remove")
        status, preview = self.post("prepare", data)
        self.assertEqual(status, 200)
        self.assertNotIn("(score:", preview["prompt"])
        self.assertIn("Rating: 4", preview["prompt"])
        self.assertIn("General remark.", preview["prompt"])
        table = "|comment_id|code|claim_relevant|standard_relevant|grounded|note|\n"
        table += "\n".join("|" + r["id"] + "|FLAG|NA|NA|NA| |" for r in preview["comments"])
        status, result = self.post("classify", dict(data, mode="manual", answer=table))
        self.assertEqual(status, 200)
        self.assertNotIn(record["title"], result["html"])
        self.assertEqual(record["title"], result["paper"]["title"])
        self.assertEqual(result["paper"]["coding_source"], "manual")

    def test_model_consent_and_downloadable_attempt(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--model")
        gui.chat_annotation.add_endpoint_options(parser)
        model = parser.parse_args(["--model", "test", "--base-url", "https://example.invalid/v1"])
        data = dict(source=dict(kind="demo"), mode="api", headers="remove")
        with patch.object(self.server.session, "model", model), patch.object(gui.chat_annotation, "fetch_reply") as call:
            self.assertEqual(self.post("classify", data)[0], 400)
            call.assert_not_called()
            call.return_value = ("incomplete response", {"finish_reason": "length"})
            status, result = self.post("classify", dict(data, confirmed=True))
            self.assertEqual(status, 422)
            self.assertEqual(result["files"]["reply.md"], "incomplete response")
            call.return_value = (gui_coding.demo_answer(), {"finish_reason": "stop"})
            status, result = self.post("classify", dict(data, confirmed=True))
            self.assertEqual(status, 200)
            self.assertIn("prompt.json", result["files"])
            self.assertNotIn("prompt.json", result["html"])
            self.assertNotIn("files", result["paper"])


if __name__ == "__main__":
    unittest.main()
