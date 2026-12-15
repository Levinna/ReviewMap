#!/usr/bin/env python3
"""Explore one paper in a local browser or reproduce the 500-paper study."""

import argparse
from collections import OrderedDict
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from threading import Lock
import webbrowser

if __package__:
    from . import chat_annotation, gui_coding, gui_sources, role_data, role_views
else:
    import chat_annotation, gui_coding, gui_sources, role_data, role_views


HERE = Path(__file__).resolve().parent
MAX_BYTES = 4 * 1024 * 1024
STATIC = {
    "/": ("text/html", HERE / "gui.html"),
    "/gui.js": ("text/javascript", HERE / "gui.js"),
    "/guideline": ("text/plain", HERE.parent / "Data/guidelines/annotation_guideline.md"),
}


def workspace(paper, *, study=False):
    """Keep the role views portable. The input session is separate from the HTML."""
    files = paper.pop("files", None)
    return dict(html=role_views.render(paper, study=study), paper=paper, files=files,
                appendix_g=role_views.is_appendix_g(paper, study=study))


class Session:
    def __init__(self, model=None):
        self.model = model
        self.token = secrets.token_urlsafe(32)
        self.papers = gui_sources.study_index()
        self.iclr = OrderedDict()
        self.cache_lock = Lock()
        self.reproducing = Lock()

    def dispatch(self, action, data):
        if action == "info":
            model = None
            if self.model:
                model = dict(name=self.model.model, url=self.model.base_url,
                             retry=self.model.retry_format, schema=self.model.json_schema)
            return dict(study=self.papers, years=gui_sources.ICLR_YEARS, model=model)
        if action == "study":
            pid = data["paper_id"]
            if not any(p["paper_id"] == pid for p in self.papers):
                raise ValueError("Choose a paper in the study.")
            return workspace(role_data.load_paper(pid), study=True)
        if action == "reproduce":
            if not self.reproducing.acquire(blocking=False):
                raise ValueError("Study reproduction is already running in another tab.")
            try:
                return gui_sources.reproduce_study()
            finally:
                self.reproducing.release()
        if action == "iclr":
            paper = gui_sources.iclr_record(data["year"], data.get("forum_id"))
            # Keep the adapter's native comment IDs. Only public ICLR data are cached.
            key = secrets.token_hex(12)
            with self.cache_lock:
                self.iclr[key] = (int(data["year"]), paper)
                if len(self.iclr) > 5:
                    self.iclr.popitem(last=False)
            return dict(kind="iclr", key=key)
        if action not in ("prepare", "classify"):
            raise ValueError("Unknown operation.")

        source = data["source"]
        kind = source["kind"]
        headers = data["headers"]
        if headers not in ("include", "remove"):
            raise ValueError("Select a header setting.")
        if kind == "custom":
            record = source["record"]
            prepare, classify = gui_coding.prepare, gui_coding.classify
        else:
            if kind == "demo":
                record = gui_coding.demo_normalized()
            elif kind == "iclr":
                with self.cache_lock:
                    cached = self.iclr.get(source["key"])
                if cached is None:
                    raise ValueError("Reload this ICLR paper to restore its comments.")
                year, record = cached
            else:
                raise ValueError("Unknown review source.")
            prepare, classify = gui_coding.prepare_normalized, gui_coding.classify_normalized
        if action == "prepare":
            return prepare(record, headers)
        mode = data["mode"]
        if mode == "api":
            if not self.model or data.get("confirmed") is not True:
                raise ValueError("Confirm the configured model destination before sending.")
            paper = classify(record, headers, args=self.model)
        elif mode == "demo" and kind == "demo" and headers == "include":
            paper = classify(record, headers, source="demo")
        elif mode in ("manual", "chat") and isinstance(data.get("answer"), str):
            paper = classify(record, headers, answer=data["answer"], source=mode)
        else:
            raise ValueError("Select a coding method for this input.")
        paper["headers"] = headers
        paper["input_source"] = kind
        if kind == "iclr":
            paper["year"] = year
            paper["snapshot"] = gui_sources.iclr_corpus.SNAPSHOT_REVISION
        return workspace(paper)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Requests can contain unpublished reviews.
        pass

    def reply(self, status, body, content_type="application/json"):
        if content_type == "application/json":
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; "
                         "img-src data:; style-src 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                         "frame-src 'self'; connect-src 'self'; form-action 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.reply(403, {})
        if self.path not in STATIC:
            return self.reply(404, {})
        mime, path = STATIC[self.path]
        self.reply(200, path.read_bytes(), mime)

    def do_POST(self):
        session = self.server.session
        if (self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or not secrets.compare_digest(self.headers.get("X-ReviewMap", "").encode(), session.token.encode())):
            return self.reply(403, dict(error="Open the session URL printed by gui.py."))
        if not self.path.startswith("/api/") or self.headers.get_content_type() != "application/json":
            return self.reply(400, dict(error="Expected a JSON request."))
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                return self.reply(413, dict(error="Submit one paper at a time, up to 4 MiB."))
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            result = session.dispatch(self.path[5:], data)
        except (UnicodeError, json.JSONDecodeError, KeyError, TypeError, IndexError, AttributeError,
                OverflowError, RecursionError):
            return self.reply(400, dict(error="Check the paper fields and the response format."))
        except chat_annotation.InvalidReply as exc:
            return self.reply(422, dict(error=str(exc)[:1000], files=exc.files))
        except ValueError as exc:
            return self.reply(400, dict(error=str(exc)[:1000]))
        except (OSError, HTTPException):
            return self.reply(502, dict(error="Check the selected source or model connection and retry."))
        self.reply(200, result)


def make_server(port=0, model=None):
    session = Session(model)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.session = session
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="Local port (default chooses a free port)")
    parser.add_argument("--no-browser", action="store_true", help="Print the local URL without opening it")
    model = parser.add_subparsers(dest="command").add_parser(
        "model", help="Enable an optional Chat Completions endpoint")
    model.add_argument("--model", required=True)
    chat_annotation.add_endpoint_options(model)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Choose a port from 0 to 65535.")
    if args.command:
        try:
            chat_annotation.request_settings(args)
        except ValueError as error:
            parser.error(str(error))
    with make_server(args.port, args if args.command else None) as server:
        url = f"http://{server.host}/#{server.session.token}"
        print(f"Open this private session on your computer\n{url}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
