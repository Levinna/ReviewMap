#!/usr/bin/env python3
"""Annotate a directory of ReviewMap paper prompts using a Chat Completions endpoint."""

import argparse
from contextlib import contextmanager
import errno
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import chat_annotation
    from .build_prompts import load_jsonl
    from .corpus_adapter import segment_inventory_sha256
else:
    import chat_annotation
    from build_prompts import load_jsonl
    from corpus_adapter import segment_inventory_sha256


def digest(data):
    return hashlib.sha256(data).hexdigest()


def corpus_provenance(settings, path):
    """Select the portable corpus identifiers recorded by batch and chat workflows."""
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain an object")
    fields = {}
    if "headers" in settings:
        if settings["headers"] not in ("include", "remove"):
            raise ValueError(f"{path}: headers must be include or remove")
        fields["headers"] = settings["headers"]
    if "segment_inventory_sha256" in settings:
        fingerprint = settings["segment_inventory_sha256"]
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint):
            raise ValueError(f"{path}: segment_inventory_sha256 must be a 64-digit hexadecimal SHA-256 digest")
        fields["segment_inventory_sha256"] = fingerprint.lower()
    return fields


def prepared_provenance(directory):
    settings = directory / "run_settings.json"
    if not settings.exists():
        return {}
    fields = corpus_provenance(json.loads(settings.read_bytes()), settings)
    comments = directory / "segmented_comments.jsonl"
    if "segment_inventory_sha256" in fields and comments.exists():
        if segment_inventory_sha256(load_jsonl(comments)) != fields["segment_inventory_sha256"]:
            raise ValueError(f"{comments} does not match segment_inventory_sha256 in {settings}")
    return fields


def inventory(directory):
    by_id = {}
    for path in sorted(directory.glob("paper_*.json")):
        try:
            data = path.read_bytes()
            prompt = chat_annotation.parse_prompt(data)
            paper_id = prompt["paper_id"]
            if paper_id in by_id:
                raise ValueError(f"repeated paper ID {paper_id!r}")
            by_id[paper_id] = dict(file=path.name, paper_id=paper_id, num_comments=prompt["num_comments"],
                                   prompt_sha256=digest(data))
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
    if not by_id:
        raise ValueError(f"No paper_*.json prompts in {directory}")
    manifest = directory / "manifest.json"
    if not manifest.exists():
        return list(by_id.values())
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != len(by_id):
        raise ValueError(f"{manifest} paper count differs from the prompt files")
    ordered = []
    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get("paper_id"), str):
            raise ValueError(f"{manifest} entries require a paper ID")
        paper_id = item["paper_id"]
        paper = by_id.pop(paper_id, None)
        if paper is None or item.get("num_comments") != paper["num_comments"]:
            raise ValueError(f"{manifest}: unexpected or repeated ID or incorrect comment count for {paper_id!r}")
        if "sha256" in item and item["sha256"] != paper["prompt_sha256"]:
            raise ValueError(f"{manifest}: prompt SHA-256 differs for {paper_id!r}")
        ordered.append(paper)
    return ordered


@contextmanager
def output_lock(output):
    """The OS releases this lock even when a process is killed."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".corpus.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise ValueError(f"Another process is using {output}") from error
            raise
        yield


def check_run(output, condition, papers, inventory_digest=None):
    path = output / "corpus_run.json"
    state = dict(version=1, condition=condition, papers=papers)
    if inventory_digest is not None:
        state["segment_inventory_sha256"] = inventory_digest
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        # Older receipts identify papers by prompt hash. Preserve that historical record on resume.
        if isinstance(previous, dict) and "segment_inventory_sha256" not in previous:
            state.pop("segment_inventory_sha256", None)
        if previous != state:
            raise ValueError(f"Prompts or run settings differ from {path}. Use a new output directory.")
        return
    staging = output / ".corpus_run.tmp"
    if any(item.name not in {".corpus.lock", staging.name} for item in output.iterdir()):
        raise ValueError(f"Choose an empty output directory or resume a directory with {path.name}")
    staging.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def verified_codings(path, paper, condition, prompt_path):
    attempt = path.parent
    labels = path.read_bytes()
    run = json.loads((attempt / "run.json").read_text(encoding="utf-8"))
    expected = {
        "valid": True, "mode": "api", "roles": "separate", "model": condition["model"],
        "model_revision": condition["model_revision"], "base_url": condition["base_url"],
        "settings_requested": condition["settings_requested"], "format_retry_enabled": condition["retry_format"],
        "response_format": "json_schema" if condition["json_schema"] else None,
        "paper_id": paper["paper_id"], "prompt_sha256": paper["prompt_sha256"],
        "expected_comments": paper["num_comments"], "codings_sha256": digest(labels),
    }
    if any(run.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Saved labels or provenance differ in {attempt}. Check the files or use a new output directory.")
    for turn in run["attempts"]:
        if turn["reply_file"] not in ("reply.json", "reply.md", "first-reply.md"):
            raise ValueError(f"Unexpected reply file in {attempt}")
        reply = attempt / turn["reply_file"]
        if digest(reply.read_bytes()) != turn["reply_sha256"]:
            raise ValueError(f"Saved reply differs from its recorded digest: {reply}")
    last = run["attempts"][-1]
    if last.get("finish_reason") == "length":
        raise ValueError(f"Saved reply ended with finish_reason=length: {attempt}")
    prompt_bytes = prompt_path.read_bytes()
    if digest(prompt_bytes) != paper["prompt_sha256"]:
        raise ValueError(f"Prompt changed during annotation: {prompt_path}")
    prompt = chat_annotation.parse_prompt(prompt_bytes)
    answer = (attempt / last["reply_file"]).read_bytes().decode()
    if condition["json_schema"]:
        _, rows = chat_annotation.json_codings(prompt, answer)
    else:
        rows = chat_annotation.coding_rows(prompt, answer)
    if rows != [json.loads(line) for line in labels.splitlines()]:
        raise ValueError(f"Saved coding rows differ from the validated reply: {attempt}")
    served_models = {turn["served_model"] for turn in run["attempts"] if turn.get("served_model")}
    return labels, served_models


def cached_attempt(args, paper, condition):
    path = args.prompts / paper["file"]
    directory = args.output / "papers" / path.stem
    # Each call starts in a fresh directory so rejected and interrupted attempts are preserved.
    number = 1
    attempt = directory / f"attempt_{number}"
    while attempt.exists():
        labels = attempt / "all_codings.jsonl"
        if labels.is_file():
            return verified_codings(labels, paper, condition, path), attempt
        staged = attempt / "all_codings.tmp"
        if staged.is_file() and (attempt / "run.json").is_file():
            # A stop between writing the success record and renaming the labels needs no new request.
            try:
                status = json.loads((attempt / "run.json").read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                status = {}
            if status.get("valid") is True:
                verified = verified_codings(staged, paper, condition, path)
                staged.replace(labels)
                return verified, attempt
        number += 1
        attempt = directory / f"attempt_{number}"
    return None, attempt


def annotate_paper(args, paper, condition):
    cached, attempt = cached_attempt(args, paper, condition)
    if cached is not None:
        return cached
    path = args.prompts / paper["file"]
    prompt_bytes = path.read_bytes()
    if digest(prompt_bytes) != paper["prompt_sha256"]:
        raise ValueError(f"Prompt changed during annotation: {path}. Restore it or use a new output directory.")
    single = argparse.Namespace(**{**vars(args), "command": "run", "prompt": path, "output": attempt})
    try:
        chat_annotation.run(single, prompt_bytes=prompt_bytes)
    except (OSError, ValueError, TypeError, KeyError, IndexError, HTTPException) as error:
        kind = chat_annotation.InvalidReply if isinstance(error, chat_annotation.InvalidReply) else ValueError
        raise kind(f"{path.name} failed: {error}\nAttempt: {attempt}\n"
                   "Re-run the same command to retry and resume.") from error
    return verified_codings(attempt / "all_codings.jsonl", paper, condition, path)


def attempt_counts(directory):
    counts = dict(paper_attempts=0, request_attempts=0, format_repair_requests=0, length_limited_replies=0)
    issue = None
    attempts = [path for path in directory.glob("attempt_*") if path.name.removeprefix("attempt_").isdigit()]
    for attempt in sorted(attempts, key=lambda path: int(path.name.removeprefix("attempt_"))):
        counts["paper_attempts"] += 1
        path = attempt / "run.json"
        try:
            record = json.loads(path.read_bytes()) if path.is_file() else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            record = {}
        turns = record.get("attempts", [])
        # Earlier run records persisted a failed request separately from completed replies.
        repairs = int(len(turns) > 1 or "repair_request_error" in record)
        counts["format_repair_requests"] += record.get("format_repair_requests", repairs)
        counts["request_attempts"] += record.get("request_attempts", len(turns) + int(
            "request_error" in record or "repair_request_error" in record))
        counts["length_limited_replies"] += sum(turn.get("finish_reason") == "length" for turn in turns)
        issue = record.get("repair_request_error") or record.get("request_error") or record.get("issue")
    return counts, issue


def write_status(output, data):
    stage = output / ".corpus_status.tmp"
    stage.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.replace(output / "corpus_status.json")


def publish_cached(args, papers, condition, *, save_partial):
    """Assemble only verified papers in manifest order, without making a request."""
    final = args.output / "all_codings.jsonl"
    partial = args.output / "partial_codings.jsonl"
    stage = args.output / ".all_codings.partial"
    previous = args.output / ".all_codings.previous"
    summary = dict(status="partial", expected_papers=len(papers), expected_comments=sum(p["num_comments"] for p in papers),
                   completed_papers=0, completed_comments=0, paper_attempts=0, request_attempts=0,
                   format_repair_requests=0, length_limited_replies=0, papers=[])
    served_models = set()
    with stage.open("wb") as stream:
        for paper in papers:
            directory = args.output / "papers" / Path(paper["file"]).stem
            counts, issue = attempt_counts(directory)
            for key, value in counts.items():
                summary[key] += value
            status = "unattempted" if not counts["paper_attempts"] else "incomplete"
            try:
                cached, _ = cached_attempt(args, paper, condition)
                if cached is not None:
                    labels, models = cached
                    if len(served_models | models) > 1:
                        raise ValueError("Endpoint reported different models across the run")
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                issue = str(error)
            else:
                if cached is not None:
                    served_models.update(models)
                    stream.write(labels)
                    status = "complete"
                    issue = None
                    summary["completed_papers"] += 1
                    summary["completed_comments"] += paper["num_comments"]
            item = dict(paper_id=paper["paper_id"], status=status, expected_comments=paper["num_comments"], **counts)
            if issue:
                item["issue"] = issue
            summary["papers"].append(item)
    if summary["completed_papers"] == len(papers):
        stage.replace(final)
        previous.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        summary.update(status="complete", labels_file=final.name)
    else:
        if final.exists():
            final.replace(previous)
        if save_partial:
            stage.replace(partial)
        else:
            stage.unlink()
            partial.unlink(missing_ok=True)
        summary["labels_file"] = partial.name if save_partial else None
    write_status(args.output, summary)
    return final if summary["status"] == "complete" else partial


def run(args):
    condition = dict(model=args.model, model_revision=args.model_revision, base_url=args.base_url,
                     settings_requested=chat_annotation.request_settings(args), retry_format=args.retry_format,
                     json_schema=args.json_schema)
    papers = inventory(args.prompts)
    provenance = prepared_provenance(args.prompts)
    if "headers" in provenance:
        condition["headers"] = provenance["headers"]
    with output_lock(args.output):
        if getattr(args, "save_partial", None) == "cached-only" and not (args.output / "corpus_run.json").is_file():
            raise ValueError("Cached-only recovery requires an existing corpus run")
        check_run(args.output, condition, papers, provenance.get("segment_inventory_sha256"))
        if not (args.output / "corpus_status.json").exists():
            write_status(args.output, dict(status="running", expected_papers=len(papers),
                                          expected_comments=sum(p["num_comments"] for p in papers)))
        partial_option = getattr(args, "save_partial", None)
        if partial_option == "cached-only":
            return publish_cached(args, papers, condition, save_partial=True)
        try:
            served_models = set()
            for index, paper in enumerate(papers, 1):
                print(f"[{index}/{len(papers)}] {paper['paper_id']}", file=sys.stderr, flush=True)
                try:
                    _, models = annotate_paper(args, paper, condition)
                except chat_annotation.InvalidReply as error:
                    if not partial_option:
                        raise
                    print(error, file=sys.stderr)
                    continue
                if len(served_models | models) > 1:
                    raise ValueError(f"The endpoint reported different models: {sorted(served_models | models)}. "
                                     "Pin the model and start a new output directory.")
                served_models.update(models)
        except (OSError, KeyError, ValueError, IndexError, TypeError, HTTPException, KeyboardInterrupt):
            publish_cached(args, papers, condition, save_partial=bool(partial_option))
            raise
        output = publish_cached(args, papers, condition, save_partial=bool(partial_option))
        if output.name != "all_codings.jsonl":
            raise ValueError(f"Corpus verification is incomplete. See {args.output / 'corpus_status.json'}")
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Papers run sequentially. One process can write to each output directory. "
        "Repeat a run to reuse verified papers and retry failures. Endpoint errors always stop new requests."
    ))
    parser.add_argument("--prompts", type=Path, required=True, help="Directory containing paper_*.json")
    parser.add_argument("--output", type=Path, required=True, help="New or matching batch run directory")
    parser.add_argument("--model", required=True, help="Endpoint model identifier")
    parser.add_argument("--model-revision", help="Exact model version or checkpoint if known")
    parser.add_argument("--save-partial", nargs="?", const="on-failure", choices=("on-failure", "cached-only"),
                        help="Continue after a malformed or truncated reply and publish all verified papers in "
                             "partial_codings.jsonl if incomplete. "
                             "Use cached-only to recover an existing run without any model requests.")
    chat_annotation.add_endpoint_options(parser)
    try:
        final = run(parser.parse_args())
    except (OSError, KeyError, ValueError, IndexError, TypeError, HTTPException) as error:
        parser.exit(1, f"annotate_corpus: {error}\n")
    print(f"{'Complete' if final.name == 'all_codings.jsonl' else 'Partial'}: {final}")


if __name__ == "__main__":
    main()
