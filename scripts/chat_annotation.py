#!/usr/bin/env python3
"""Export a ReviewMap chat prompt or turn one chat completion into native coding rows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import math
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

if __package__:
    from .build_prompts import load_jsonl, make_unique_id
    from .corpus_adapter import segment_inventory_sha256
    from .run_annotation import parse_claims, strip_thinking
else:
    from build_prompts import load_jsonl, make_unique_id
    from corpus_adapter import segment_inventory_sha256
    from run_annotation import parse_claims, strip_thinking


COLUMNS = ("comment_id", "code", "claim_relevant", "standard_relevant", "grounded", "note")


class InvalidReply(ValueError):
    """A received completion failed the paper-level annotation checks."""


def load_prompt(path):
    return parse_prompt(path.read_bytes())


def parse_prompt(prompt_bytes):
    prompt = json.loads(prompt_bytes.decode("utf-8"))
    ids = prompt["expected_comment_ids"]
    if not isinstance(ids, list) or not ids or any(
        not isinstance(uid, str) or not re.fullmatch(r"[^|\s]+_[^_|\s]+", uid) for uid in ids
    ):
        raise ValueError("Expected nonempty reviewer-prefixed comment IDs in the prompt")
    if len(set(ids)) != len(ids) or prompt["num_comments"] != len(ids):
        raise ValueError("Prompt ID count or uniqueness does not match the paper")
    for name in ("paper_id", "system_message", "user_message"):
        if not isinstance(prompt[name], str) or not prompt[name].strip():
            raise ValueError(f"Missing prompt field {name}")
    return prompt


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


def prepared_provenance(directory, *, prompt=None, prompt_sha256=None):
    """Verify the prepared inventory and narrow it to the requested paper for single runs."""
    settings = directory / "run_settings.json"
    if not settings.exists():
        return {}
    fields = corpus_provenance(json.loads(settings.read_bytes()), settings)
    comments = directory / "segmented_comments.jsonl"
    if "segment_inventory_sha256" not in fields or (prompt is None and not comments.exists()):
        return fields
    rows = load_jsonl(comments)
    if segment_inventory_sha256(rows) != fields["segment_inventory_sha256"]:
        raise ValueError(f"{comments} does not match segment_inventory_sha256 in {settings}")
    if prompt is None:
        return fields

    manifest = directory / "manifest.json"
    entries = json.loads(manifest.read_bytes())
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(f"{manifest}: expected a list of prepared prompts")
    pid = prompt["paper_id"]
    matches = [entry for entry in entries if entry.get("paper_id") == pid]
    if len(matches) != 1 or matches[0].get("num_comments") != prompt["num_comments"]:
        raise ValueError(f"{manifest}: unexpected or repeated ID or incorrect comment count for {pid!r}")
    if matches[0].get("sha256") != prompt_sha256:
        raise ValueError(f"{manifest}: prompt SHA-256 differs for {pid!r}")
    selected = [row for row in rows if row["paper_id"] == pid]
    ids = Counter(make_unique_id(row["reviewer_id"], row["comment_id"]) for row in selected)
    if ids != Counter(prompt["expected_comment_ids"]):
        raise ValueError(f"{comments}: segment IDs differ from the prompt for {pid!r}")
    fields["segment_inventory_sha256"] = segment_inventory_sha256(selected)
    return fields


def combined_message(prompt):
    return (f"Annotation instructions\n\n{prompt['system_message']}\n\n"
            f"Paper and review comments\n\n{prompt['user_message']}")


def table_cells(line):
    line = line.strip().removeprefix("|").removesuffix("|")
    return [cell.strip().replace(r"\|", "|") for cell in re.split(r"(?<!\\)\|", line)]


def coding_rows(prompt, answer):
    """Read the six-column ReviewMap table and verify act-specific fields and coverage."""
    lines = strip_thinking(answer).splitlines()
    headers = [i for i, line in enumerate(lines) if tuple(table_cells(line)) == COLUMNS]
    if len(headers) != 1:
        raise ValueError(f"Expected one ReviewMap coding table header, found {len(headers)}")
    records = []
    for line in lines[headers[0] + 1:]:
        if "|" not in line:
            continue
        cells = table_cells(line)
        if len(cells) == len(COLUMNS) and all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        if len(cells) != len(COLUMNS):
            raise ValueError(f"Expected six columns in the row beginning {cells[0][:60]!r}")
        records.append(cells)
    return native_rows(prompt, records)


def native_rows(prompt, records):
    rows = {}
    duplicates = set()
    for uid, code, claim, standard, grounded, note in records:
        if uid in rows:
            duplicates.add(uid)
        if code not in ("ASM", "CAL", "FLAG"):
            raise ValueError(f"{uid}: unknown code {code!r}")
        for field, value, applicable in (
            ("claim_relevant", claim, code == "ASM"),
            ("standard_relevant", standard, code == "ASM"),
            ("grounded", grounded, code == "CAL")
        ):
            allowed = ("yes", "no") if applicable else ("NA",)
            if value not in allowed:
                raise ValueError(f"{uid}: {field} must be {' or '.join(allowed)} for {code}")
        if code == "ASM" and claim == standard == "no":
            raise ValueError(f"{uid}: at least one of claim_relevant and standard_relevant must be yes for ASM")
        reviewer, _, cid = uid.rpartition("_")
        rows[uid] = dict(paper_id=prompt["paper_id"], reviewer_id=f"Reviewer_{reviewer}",
                         comment_id=cid, code=code, polarity="NA", claim_relevant=claim,
                         standard_relevant=standard, grounded=grounded, severity="NA",
                         note=note, schema="v14")
    expected = prompt["expected_comment_ids"]
    missing, extra = sorted(set(expected) - rows.keys()), sorted(rows.keys() - set(expected))
    if missing or extra or duplicates:
        raise ValueError(f"Missing IDs: {missing}. Extra IDs: {extra}. Duplicate IDs: {sorted(duplicates)}.")
    return [rows[uid] for uid in expected]


JSON_INSTRUCTIONS = (
    "For this request, replace the Markdown output format above with the supplied JSON schema. "
    "Return one JSON object with a claims array of direct quotes and a rows object. Use every input "
    "comment ID exactly once as a key in rows. Each value has code, claim_relevant, standard_relevant, "
    "grounded, and note. Use literal yes or no for applicable fields and NA otherwise. "
    "For ASM, at least one of claim_relevant and standard_relevant must be yes. Use an empty string for an empty note."
)


def response_format(prompt):
    alternatives = []
    for code, claims, standards, grounded in (
        ("ASM", ["yes"], ["yes", "no"], ["NA"]), ("ASM", ["no"], ["yes"], ["NA"]),
        ("CAL", ["NA"], ["NA"], ["yes", "no"]), ("FLAG", ["NA"], ["NA"], ["NA"]),
    ):
        properties = {"code": {"type": "string", "enum": [code]}, "note": {"type": "string"}}
        for field, choices in (("claim_relevant", claims), ("standard_relevant", standards), ("grounded", grounded)):
            properties[field] = {"type": "string", "enum": choices}
        alternatives.append({"type": "object", "properties": properties, "required": list(COLUMNS[1:]),
                             "additionalProperties": False})
    schema = {"type": "object", "properties": {
        "claims": {"type": "array", "items": {"type": "string"}},
        "rows": {"type": "object", "properties": {
            uid: {"$ref": "#/$defs/coding_row"} for uid in prompt["expected_comment_ids"]},
            "required": prompt["expected_comment_ids"], "additionalProperties": False},
    }, "required": ["claims", "rows"], "additionalProperties": False, "$defs": {"coding_row": {"anyOf": alternatives}}}
    return {"type": "json_schema", "json_schema": {"name": "reviewmap_annotation", "strict": True, "schema": schema}}


def unique_object(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("JSON contains a repeated object key")
    return record


def json_codings(prompt, answer):
    data = json.loads(answer, object_pairs_hook=unique_object)
    if not isinstance(data, dict) or set(data) != {"claims", "rows"}:
        raise ValueError("Expected a JSON object containing only claims and rows")
    claims, rows = data["claims"], data["rows"]
    if not isinstance(claims, list) or not all(isinstance(claim, str) for claim in claims):
        raise ValueError("Expected an array of claim strings")
    if not isinstance(rows, dict):
        raise ValueError("Expected a rows object keyed by comment ID")
    records = []
    for uid, row in rows.items():
        if not isinstance(row, dict) or set(row) != set(COLUMNS[1:]) or not all(isinstance(v, str) for v in row.values()):
            raise ValueError(f"{uid}: expected the five named coding fields as strings")
        records.append([uid, *(row[field] for field in COLUMNS[1:])])
    return claims, native_rows(prompt, records)


def format_request(prompt, issue):
    return (
        f"The coding table failed validation: {issue}\n"
        "Return the full claims list and the complete corrected six-column Markdown table. "
        "Keep each act you chose unless it was missing or invalid. Use this column order:\n"
        "| comment_id | code | claim_relevant | standard_relevant | grounded | note |\n"
        "For each row use the template for its act. Replace each YES_OR_NO with exactly yes or no, "
        "and write literal NA in every inapplicable field. For ASM, at least one YES_OR_NO must be yes:\n"
        "| ID | ASM | YES_OR_NO | YES_OR_NO | NA | note |\n"
        "| ID | CAL | NA | NA | YES_OR_NO | note |\n"
        "| ID | FLAG | NA | NA | NA | note |\n"
        "Use only the following IDs, each exactly once: " + ", ".join(prompt["expected_comment_ids"])
    )


class NoKeyRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("The keyed endpoint redirected the request. Use the final service URL.")


def request_settings(args):
    base = urlsplit(args.base_url)
    if base.scheme not in ("http", "https") or not base.hostname or base.username or base.password or base.query or base.fragment:
        raise ValueError("Use an HTTP(S) base URL without credentials, a query or a fragment")
    if args.max_tokens <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("The token budget and timeout must be positive")
    token_parameter = getattr(args, "token_parameter", "max_tokens")
    settings = {token_parameter: args.max_tokens}
    if args.temperature is not None:
        if not math.isfinite(args.temperature) or args.temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        settings["temperature"] = args.temperature
    if args.seed is not None:
        settings["seed"] = args.seed
    return settings


def endpoint_error(error, payload):
    """Give actionable diagnostics without copying server-echoed prompts or keys into run logs."""
    status = f"The endpoint rejected the chat request (HTTP {error.code})."
    hints = {
        401: "Check --api-key-env and the credential it names.",
        403: "Check access to the requested model.",
        404: "Check --base-url and --model.",
        429: "Check the endpoint's request limits and quota before retrying.",
    }
    if error.code not in (400, 422):
        return f"{status} {hints[error.code]}" if error.code in hints else status
    try:
        body = json.loads(error.read(8192))
    except (ValueError, OSError, HTTPException, RecursionError):
        return status
    if not isinstance(body, dict):
        return status
    detail = body.get("error", body)
    if isinstance(detail, str):
        detail = {"message": detail}
    if not isinstance(detail, dict):
        return status
    if detail.get("code") == "context_length_exceeded":
        return f"{status} The prompt and output budget exceed the model's context window."
    options = {
        "max_tokens": "Check whether the model requires --token-parameter max_completion_tokens.",
        "max_completion_tokens": "Check whether the model requires --token-parameter max_tokens.",
        "temperature": "Check the supported temperature range or use --omit-temperature.",
        "response_format": "Check support for structured output before using --json-schema.",
        "seed": "Check model support for --seed.",
        "model": "Check the model identifier and access permissions.",
    }
    param = detail.get("param")
    message = detail.get("message")
    if not param and isinstance(message, str):
        fields = set(re.findall(r"\w+", message.lower()))
        param = next((name for name in options if name != "model" and name in payload and name in fields), None)
    if isinstance(param, str) and param in options:
        return f"{status} Parameter '{param}'. {options[param]}"
    return status


def fetch_reply(args, messages, output_format=None):
    settings = request_settings(args)
    payload = dict(model=args.model, messages=messages, **settings)
    if output_format is not None:
        payload["response_format"] = output_format
    request = Request(args.base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    open_request = urlopen
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise ValueError(f"Set the selected API key environment variable {args.api_key_env}")
        if not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise ValueError("The configured API key contains an invalid header character")
        request.add_unredirected_header("Authorization", f"Bearer {key}")
        open_request = build_opener(NoKeyRedirect()).open
    try:
        with open_request(request, timeout=args.timeout) as stream:
            result = json.load(stream)
    except HTTPError as error:
        with error:
            raise ValueError(endpoint_error(error, payload)) from None
    choice = result["choices"][0]
    answer = choice["message"]["content"]
    limited = choice.get("finish_reason") == "length"
    if limited and answer is None:
        answer = ""
    if not isinstance(answer, str) or (not answer.strip() and not limited):
        raise ValueError("The endpoint returned no text completion")
    return answer, dict(mode="api", roles="separate", base_url=args.base_url,
                        settings_requested=settings, served_model=result.get("model"),
                        finish_reason=choice.get("finish_reason"), usage=result.get("usage"))


def run(args, *, prompt_bytes=None):
    # Batch callers verify the whole inventory once and supply the exact bytes.
    from_file = prompt_bytes is None
    if from_file:
        prompt_bytes = args.prompt.read_bytes()
    prompt = parse_prompt(prompt_bytes)
    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()
    prepared = (prepared_provenance(args.prompt.resolve().parent, prompt=prompt, prompt_sha256=prompt_sha256)
                if from_file else {})
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "export":
        for role in ("system", "user"):
            (args.output / f"{role}.txt").write_bytes(prompt[f"{role}_message"].encode())
        (args.output / "combined.txt").write_bytes(combined_message(prompt).encode())
        return
    messages = [{"role": role, "content": prompt[f"{role}_message"]} for role in ("system", "user")]
    provenance = dict(paper_id=prompt["paper_id"], model=args.model, model_revision=args.model_revision,
                      recorded_utc=datetime.now(timezone.utc).isoformat(),
                      prompt_sha256=prompt_sha256, expected_comments=prompt["num_comments"], attempts=[],
                      **prepared)
    status = args.output / "run.json"

    def save_status():
        staging = status.with_suffix(".tmp")
        staging.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.replace(status)

    first_turn = 1
    output_format = None
    if args.command == "import":
        if args.roles == "combined":
            messages = [{"role": "user", "content": combined_message(prompt)}]
        if args.repair_of:
            previous = json.loads((args.repair_of / "run.json").read_text(encoding="utf-8"))
            if (previous.get("mode") != "manual" or previous.get("valid") is not False
                    or len(previous.get("attempts", [])) != 1
                    or previous.get("roles") != args.roles or previous.get("model") != args.model
                    or previous.get("model_revision") != args.model_revision
                    or previous.get("prompt_sha256") != provenance["prompt_sha256"]):
                raise ValueError("--repair-of must identify the first failed manual turn with the same prompt, model and roles")
            first = previous["attempts"][0]
            original = (args.repair_of / "reply.md").read_bytes()
            repair = (args.repair_of / "format-request.txt").read_bytes()
            if (hashlib.sha256(original).hexdigest() != first["reply_sha256"]
                    or hashlib.sha256(repair).hexdigest() != previous["format_request_sha256"]):
                raise ValueError("Prior reply or correction differs from the recorded digest")
            (args.output / "first-reply.md").write_bytes(original)
            (args.output / "format-request.txt").write_bytes(repair)
            provenance["format_request_sha256"] = previous["format_request_sha256"]
            provenance["attempts"].append(dict(first, reply_file="first-reply.md"))
            messages.extend([{"role": "assistant", "content": original.decode()},
                             {"role": "user", "content": repair.decode()}])
            first_turn = 2
        answer = args.reply.read_text(encoding="utf-8")
        metadata = dict(mode="manual", roles=args.roles, settings_requested=None)
    else:
        provenance["format_retry_enabled"] = args.retry_format
        if args.json_schema:
            output_format = response_format(prompt)
            messages[-1]["content"] += "\n\n" + JSON_INSTRUCTIONS
            format_bytes = json.dumps(output_format, ensure_ascii=False, indent=2).encode()
            (args.output / "response-format.json").write_bytes(format_bytes)
            (args.output / "json-instructions.txt").write_text(JSON_INSTRUCTIONS, encoding="utf-8")
            provenance.update(response_format="json_schema", response_format_sha256=hashlib.sha256(format_bytes).hexdigest(),
                              instructions_file="json-instructions.txt")
        try:
            provenance.update(request_attempts=1, format_repair_requests=0, settings_requested=request_settings(args),
                              base_url=args.base_url)
            save_status()
            answer, metadata = fetch_reply(args, messages, output_format)
        except (OSError, KeyError, ValueError, IndexError, TypeError, HTTPException) as error:
            provenance.update(valid=False, request_error=str(error))
            save_status()
            raise
    for turn in range(first_turn, 3):
        reply_file = "reply.json" if output_format else "reply.md"
        (args.output / reply_file).write_bytes(answer.encode())
        message_bytes = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()
        attempt = dict(turn=turn, reply_file=reply_file, messages_sha256=hashlib.sha256(message_bytes).hexdigest(),
                       reply_sha256=hashlib.sha256(answer.encode()).hexdigest(), **metadata)
        provenance["attempts"].append(attempt)
        provenance.update(metadata)
        try:
            if metadata.get("finish_reason") == "length":
                raise ValueError("Endpoint returned finish_reason=length. The output token limit interrupted the reply.")
            if output_format:
                provenance["claims"], rows = json_codings(prompt, answer)
            else:
                provenance["claims"] = parse_claims(strip_thinking(answer))
                rows = coding_rows(prompt, answer)
        except ValueError as error:
            attempt.update(valid=False, issue=str(error))
            provenance.update(valid=False, issue=str(error))
            if turn == 2 or output_format:
                save_status()
                raise InvalidReply(str(error)) from error
            correction = format_request(prompt, str(error))
            (args.output / "format-request.txt").write_text(correction, encoding="utf-8")
            provenance["format_request_sha256"] = hashlib.sha256(correction.encode()).hexdigest()
            save_status()
            if args.command != "run" or not args.retry_format:
                raise InvalidReply(str(error)) from error
            # Durably keep the rejected completion before making the second request.
            (args.output / "first-reply.md").write_bytes(answer.encode())
            attempt["reply_file"] = "first-reply.md"
            provenance.update(request_attempts=2, format_repair_requests=1)
            save_status()
            messages.extend([{"role": "assistant", "content": answer},
                             {"role": "user", "content": correction}])
            try:
                answer, metadata = fetch_reply(args, messages)
            except (OSError, KeyError, ValueError, IndexError, TypeError, HTTPException) as request_error:
                provenance["repair_request_error"] = str(request_error)
                save_status()
                raise
        else:
            attempt["valid"] = True
            provenance.pop("issue", None)
            break
    provenance.update(valid=True, label_counts=dict(Counter(row["code"] for row in rows)))
    staging = args.output / "all_codings.tmp"
    with staging.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    provenance["codings_sha256"] = hashlib.sha256(staging.read_bytes()).hexdigest()
    save_status()
    staging.replace(args.output / "all_codings.jsonl")


def add_endpoint_options(api):
    api.add_argument("--base-url", required=True, help="Chat Completions base URL, typically ending /v1")
    sampling = api.add_mutually_exclusive_group()
    sampling.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0)")
    sampling.add_argument("--omit-temperature", action="store_const", dest="temperature", const=None,
                          default=argparse.SUPPRESS, help="Leave temperature to the endpoint")
    api.add_argument("--max-tokens", type=int, default=4096, help="Output token budget (default: 4096)")
    api.add_argument("--token-parameter", choices=("max_tokens", "max_completion_tokens"), default="max_tokens",
                     help="Request field for the output budget (default: max_tokens)")
    api.add_argument("--seed", type=int)
    format_options = api.add_mutually_exclusive_group()
    format_options.add_argument("--retry-format", action="store_true", help="After an invalid table, request one corrected reply")
    format_options.add_argument("--json-schema", action="store_true", help="Request one JSON Schema constrained completion")
    api.add_argument("--timeout", type=float, default=300)
    api.add_argument("--api-key-env", help="Optional environment variable containing the endpoint's key")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prompt", required=True, type=Path, help="ReviewMap paper_<id>.json prompt")
    common.add_argument("--output", required=True, type=Path, help="New directory for this paper and attempt")
    commands.add_parser("export", parents=[common], help="Write separate messages and a ready-to-paste combined message")
    capture = argparse.ArgumentParser(add_help=False, parents=[common])
    capture.add_argument("--model", required=True, help="Displayed model identifier or endpoint model name")
    capture.add_argument("--model-revision", help="Exact model version or checkpoint if known")
    manual = commands.add_parser("import", parents=[capture], help="Validate a copied Markdown reply")
    manual.add_argument("--reply", required=True, type=Path)
    manual.add_argument("--repair-of", type=Path, help="Prior rejected manual import whose format request you sent")
    manual.add_argument("--roles", choices=("combined", "separate"), default="combined",
                        help="How the instructions were supplied to the chat interface")
    api = commands.add_parser("run", parents=[capture], help="Send a prompt to a chat-completions endpoint")
    add_endpoint_options(api)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, KeyError, ValueError, IndexError, TypeError, HTTPException) as error:
        parser.exit(1, f"chat_annotation: {error}\n")
    print(f"{args.command} complete: {args.output}")


if __name__ == "__main__":
    main()
