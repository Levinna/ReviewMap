"""Prepare and validate one paper for the local ReviewMap interface."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import aggregate_v2, build_prompts, chat_annotation, corpus_adapter, iclr_parse, role_data
else:
    import aggregate_v2, build_prompts, chat_annotation, corpus_adapter, iclr_parse, role_data


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOURCES = {"manual": "Manual", "chat": "Chat reply", "demo": "Qwen3-4B-Instruct-2507"}


def demo_normalized():
    """Read the fictional forum through the ICLR adapter, preserving S1 and W1."""
    note, = json.loads((EXAMPLES / "iclr2024.json").read_bytes())["notes"]
    return iclr_parse.normalize_forum(2024, note)


def demo_answer():
    return (EXAMPLES / "demo_reply.md").read_bytes().decode("utf-8")


def _normalize(record):
    try:
        normalized = corpus_adapter.normalize_sections(record)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid paper or review record: {error}") from error
    empty = [r["reviewer_id"] for r in normalized[2] if not r["num_comments"]]
    if empty:
        raise ValueError("No comments outside the paper summary for " + ", ".join(empty))
    return normalized


def _build(normalized, headers):
    paper, reviews, _, comments = normalized
    build_prompts.corpus_indexes([paper], reviews, comments)
    if not comments:
        raise ValueError("No codable comments. Supply review text beyond the paper summary.")
    guideline = build_prompts.DEFAULT_GUIDELINE.read_text(encoding="utf-8")
    system = build_prompts.build_system_message(guideline)
    prompt = build_prompts.build_prompt(paper, reviews, comments, system, headers)
    scores = {review["reviewer_id"]: review["reviewer_score"] for review in reviews}
    rows = [dict(id=uid, reviewer_id=row["reviewer_id"], comment_id=row["comment_id"],
                 comment_section=row["comment_section"], comment_text=row["comment_text"],
                 score=scores[row["reviewer_id"]])
            for uid, row in zip(prompt["expected_comment_ids"], comments, strict=True)]
    return dict(paper_id=paper["paper_id"], title=paper["paper_title"], comments=rows), prompt


def prepare(record, headers="remove"):
    """Split one review-sections record and return its comments and combined chat prompt."""
    return prepare_normalized(_normalize(record), headers)


def prepare_normalized(normalized, headers="remove"):
    """Keep the adapter's exact comment spans and IDs in the prompt preview."""
    preview, prompt = _build(normalized, headers)
    return dict(preview, prompt=chat_annotation.combined_message(prompt))


def _run_files(output, prompt_bytes):
    """Collect the prompt and CLI evidence for an optional private download."""
    files = {"prompt.json": prompt_bytes.decode()}
    for name in ("run.json", "reply.md", "reply.json", "first-reply.md", "format-request.txt",
                 "response-format.json", "json-instructions.txt", "all_codings.jsonl"):
        if (output / name).is_file():
            files[name] = (output / name).read_bytes().decode("utf-8")
    return files


def _api(prompt, args):
    """Run the CLI's endpoint request, retry and validation in a private scratch directory."""
    with TemporaryDirectory(prefix="reviewmap-") as tmp:
        output = Path(tmp) / "attempt"
        options = argparse.Namespace(**{"model_revision": None, "retry_format": False,
                                        "json_schema": False, **vars(args),
                                        "command": "run", "output": output})
        prompt_bytes = json.dumps(prompt, ensure_ascii=False).encode()
        try:
            chat_annotation.run(options, prompt_bytes=prompt_bytes)
        except chat_annotation.InvalidReply as error:
            error.files = _run_files(output, prompt_bytes)
            raise
        return build_prompts.load_jsonl(output / "all_codings.jsonl"), _run_files(output, prompt_bytes)


def _single_comment(row, coding):
    # A validated attribute is the one reader's answer. No panel majority is needed.
    code = coding["code"]
    support = {key: dict(yes=int(coding[key] == "yes"), no=int(coding[key] == "no"), eligible_voters=1)
               for key, target in aggregate_v2.TARGETS.items() if code == target}
    final = dict(coding, _attribute_support=support)
    comment = role_data._comment(row, row["score"], [code], final)
    return dict(comment, note=coding["note"])


def classify(record, headers="remove", *, answer=None, args=None, source="chat"):
    """Rebuild a prompt from a paper record and validate one reader's or model's coding."""
    return classify_normalized(_normalize(record), headers, answer=answer, args=args, source=source)


def classify_normalized(normalized, headers="remove", *, answer=None, args=None, source="chat"):
    """Return a role-view paper from an adapter result, with one vote per comment."""
    paper, prompt = _build(normalized, headers)
    if args is not None:
        if source not in ("api", "chat") or answer is not None:
            raise ValueError("Choose either an API request or a supplied answer.")
        source, model = "api", args.model
        codings, paper["files"] = _api(prompt, args)
    else:
        if source not in SOURCES:
            raise ValueError("Choose manual, chat or demo coding, or configure an API endpoint.")
        model = SOURCES[source]
        if source == "demo":
            archived = demo_answer()
            if headers != "include" or normalized != demo_normalized() or answer not in (None, archived):
                raise ValueError("The saved demo applies only to the original example with headers included.")
            prompt = chat_annotation.load_prompt(EXAMPLES / "demo_prompt.json")
            if (prompt["paper_id"] != paper["paper_id"] or
                    prompt["expected_comment_ids"] != [row["id"] for row in paper["comments"]] or
                    any(row["comment_text"] not in prompt["user_message"] for row in paper["comments"])):
                raise ValueError("The example comments differ from the saved demo prompt.")
            answer = archived
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Supply a ReviewMap Markdown coding table.")
        codings = chat_annotation.coding_rows(prompt, answer)
    # Both validators return rows in prompt order, even for replies in a different order.
    rows = [_single_comment(row, coding) for row, coding in zip(paper["comments"], codings, strict=True)]
    return dict(paper, comments=rows, coding_source=source, models=[model])
