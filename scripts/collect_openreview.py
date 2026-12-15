"""Collect public ICLR 2026 metadata and official reviews using API v2.

Network access occurs only when main() is invoked. Frozen paper IDs select the
same papers; current API contents need not match the archived study snapshot.
The population mode records an eligible pool in API response order for sampling.
No discussion threads, author profiles, or full API responses are written.
The optional --authenticate path uses the official SDK and exports only notes
and official reviews whose readers explicitly include everyone.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://api2.openreview.net/notes"
SUBMISSION_INVITATION = "ICLR.cc/2026/Conference/-/Submission"
PAPER_FIELDS = (
    "paper_id", "paper_title", "paper_abstract", "paper_keywords",
    "paper_tldr", "paper_decision", "paper_primary_area",
)
REVIEW_FIELDS = (
    "reviewer_id", "reviewer_score", "reviewer_confidence", "reviewer_soundness",
    "strengths_raw", "weaknesses_raw", "questions_raw",
)


class CollectionError(ValueError):
    """A safe-to-display collection failure; messages contain no source text."""


def content_value(content, key, default=""):
    value = content.get(key, default)
    return value.get("value", default) if isinstance(value, dict) else value


def decision_from_venue(venue, profile="main"):
    decisions = {
        "ICLR 2026 Oral": "Oral",
        "ICLR 2026 Poster": "Poster",
        "Submitted to ICLR 2026": "Reject",
    }
    if profile == "dev":
        decisions.update({
            "ICLR 2026 ConditionalOral": "Oral",
            "ICLR 2026 ConditionalPoster": "Poster",
        })
        return decisions.get(venue, venue or "Unknown")
    return decisions.get(venue)


def is_official_review(reply):
    invitations = reply.get("invitations") or []
    # Preserve the first-invitation test used by the collection scripts.
    return bool(invitations and "Official_Review" in invitations[0])


def check_export_values(value):
    """Reject profile-shaped IDs/URLs while retaining ordinary tilde notation."""
    if isinstance(value, str):
        profile_id = r"~[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z][A-Za-z0-9]*)+[0-9](?![A-Za-z0-9_])"
        profile_url = r"openreview\.net/profile\?[^\s]*\bid=(?:~|%7[eE])"
        if re.search(profile_id, value) or re.search(profile_url, value):
            raise CollectionError("Personal-profile identifier in exportable fields; nothing written.")
    elif isinstance(value, dict):
        for item in value.values():
            check_export_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_export_values(item)


def extract_review(reply):
    signatures = reply.get("signatures") or []
    check_export_values(signatures)
    reviewer_id = signatures[0].split("/")[-1] if signatures else ""
    if not re.fullmatch(r"Reviewer_[A-Za-z0-9_-]+", reviewer_id):
        raise CollectionError("Official review lacks a public reviewer pseudonym; nothing written.")
    content = reply.get("content") or {}
    result = {
        "reviewer_id": reviewer_id,
        "reviewer_score": content_value(content, "rating", None),
        "reviewer_confidence": content_value(content, "confidence", None),
        "reviewer_soundness": content_value(content, "soundness", None),
        "strengths_raw": content_value(content, "strengths") or "",
        "weaknesses_raw": content_value(content, "weaknesses") or "",
        "questions_raw": content_value(content, "questions") or "",
    }
    check_export_values(result)
    return result


def normalize_note(note, profile="main", minimum_reviews=3, include_reviews=True):
    """Normalize exported fields only; population mode counts reviews without exporting them."""
    content = note.get("content") or {}
    decision = decision_from_venue(content_value(content, "venue"), profile)
    if decision is None:
        return None
    replies = (note.get("details") or {}).get("directReplies") or []
    official = [reply for reply in replies if is_official_review(reply)]
    if len(official) < minimum_reviews:
        return None
    paper_id = note.get("id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", paper_id):
        raise CollectionError("Invalid public paper identifier; nothing written.")
    keywords = content_value(content, "keywords", []) or []
    if isinstance(keywords, list) and len(keywords) == 1:
        # The archived dev script split commas only; main and batch2 prefer ';'.
        if profile != "dev" and ";" in keywords[0]:
            keywords = [item.strip() for item in keywords[0].split(";")]
        elif "," in keywords[0]:
            keywords = [item.strip() for item in keywords[0].split(",")]
    result = {
        "paper_id": paper_id,
        "paper_title": content_value(content, "title") or "",
        "paper_abstract": content_value(content, "abstract") or "",
        "paper_keywords": keywords,
        "paper_tldr": content_value(content, "TLDR") or content_value(content, "tldr") or "",
        "paper_decision": decision,
        "paper_primary_area": content_value(content, "primary_area") or "",
        "num_reviews": len(official),
    }
    if include_reviews:
        result["reviews"] = [extract_review(reply) for reply in official]
    check_export_values(result)
    return result


def fetch_page(params):
    request = Request(
        API_URL + "?" + urlencode(params),
        headers={"User-Agent": "ReviewMap-public-collection/1.0", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=60) as response:
            data = json.load(response)
    except HTTPError as error:
        if error.code == 403:
            try:
                error_data = json.loads(error.read(65536))
            except (OSError, ValueError, TypeError):
                error_data = None
            if isinstance(error_data, dict) and error_data.get("name") == "ChallengeRequiredError":
                raise CollectionError("OpenReview requires challenge verification (HTTP 403); see the authenticated collection option. Nothing written.") from None
        raise CollectionError(f"Public API request failed (HTTP {error.code}); nothing written.") from None
    except (URLError, TimeoutError, OSError, ValueError):
        raise CollectionError("Public API request or response parsing failed; nothing written.") from None
    if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
        raise CollectionError("Unexpected public API response format; nothing written.")
    return data["notes"]


def _quiet_sdk_call(function):
    """Keep SDK diagnostics and interactive login prompts out of this CLI."""
    from contextlib import redirect_stderr, redirect_stdout
    import io
    import logging

    previous_stdin = sys.stdin
    previous_logging_disable = logging.root.manager.disable
    try:
        sys.stdin = io.StringIO()
        logging.disable(sys.maxsize)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return function()
    finally:
        sys.stdin = previous_stdin
        logging.disable(previous_logging_disable)


def authenticated_fetch_page():
    """Create an explicit SDK login using the original environment variable names.

    This function is called only for --authenticate. No credentials or tokens
    are accepted as command-line arguments, written, or included in diagnostics.
    """
    import os

    username = os.environ.get("OPENREVIEW_USERNAME")
    password = os.environ.get("OPENREVIEW_PASSWORD")
    if not username or not password:
        raise CollectionError("Authentication requires OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD; nothing written.")

    def connect():
        try:
            from openreview.api import OpenReviewClient
        except ImportError:
            raise CollectionError("Authentication requires the optional openreview-py dependency; nothing written.") from None
        return OpenReviewClient(baseurl="https://api2.openreview.net",
                                username=username, password=password)

    try:
        client = _quiet_sdk_call(connect)
    except CollectionError:
        raise
    except Exception:
        raise CollectionError("SDK authentication failed or requires additional verification; nothing written.") from None

    def fetch(params):
        def request():
            notes = client.get_notes(**params)
            if not isinstance(notes, list):
                raise ValueError("Invalid SDK note collection")
            records = []
            for note in notes:
                record = note.to_json()
                if not isinstance(record, dict):
                    raise ValueError("Invalid SDK note")
                # openreview-py 2.2.0 Note.to_json() omits details, including
                # directReplies. Preserve it for the public-only filter below.
                record = dict(record)
                details = getattr(note, "details", None)
                if details is not None:
                    record["details"] = details
                records.append(record)
            return records

        try:
            return _quiet_sdk_call(request)
        except Exception:
            raise CollectionError("Authenticated SDK request or response parsing failed; nothing written.") from None

    return fetch


def _has_public_readers(record):
    readers = record.get("readers") if isinstance(record, dict) else None
    return isinstance(readers, list) and "everyone" in readers


def _public_content(content):
    """Drop explicitly restricted fields from an otherwise public note."""
    if not isinstance(content, dict):
        return {}
    return {key: value for key, value in content.items()
            if not isinstance(value, dict) or "readers" not in value or _has_public_readers(value)}


def authenticated_public_view(note):
    """Exclude private/unknown-visibility notes and their nonpublic replies."""
    if not _has_public_readers(note):
        return None
    details = note.get("details") or {}
    if not isinstance(details, dict):
        raise CollectionError("Unexpected authenticated note details; nothing written.")
    replies = details.get("directReplies") or []
    if not isinstance(replies, list):
        raise CollectionError("Unexpected authenticated review list; nothing written.")
    public_reviews = []
    for reply in replies:
        if _has_public_readers(reply) and is_official_review(reply):
            public_reviews.append({"invitations": reply.get("invitations"),
                                   "signatures": reply.get("signatures"),
                                   "readers": ["everyone"],
                                   "content": _public_content(reply.get("content"))})
    return {"id": note.get("id"), "readers": ["everyone"],
            "content": _public_content(note.get("content")),
            "details": {"directReplies": public_reviews}}


def iter_public_notes(paper_id=None, fetch=fetch_page, pause=0.3, public_only=False):
    """Use API-v2 sort=id/after pagination, as OpenReview efficient_iterget does."""
    params = {"details": "directReplies", "sort": "id", "limit": 1000}
    if paper_id is None:
        params["invitation"] = SUBMISSION_INVITATION
    else:
        params["id"] = paper_id
    seen = set()
    while True:
        notes = fetch(dict(params))
        if not notes:
            return
        for note in notes:
            note_id = note.get("id")
            if not isinstance(note_id, str) or note_id in seen:
                raise CollectionError("Duplicate or missing API note identifier; nothing written.")
            seen.add(note_id)
            exported_note = authenticated_public_view(note) if public_only else note
            if exported_note is not None:
                yield exported_note
        if paper_id is not None:
            return
        params["after"] = notes[-1]["id"]
        if pause:
            time.sleep(pause)


def read_paper_ids(path):
    ids = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                paper_id = json.loads(line)["paper_id"]
                if not isinstance(paper_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", paper_id):
                    raise CollectionError("Invalid paper identifier in input JSONL.")
                ids.append(paper_id)
    if not ids or len(set(ids)) != len(ids):
        raise CollectionError("Input paper IDs must be nonempty and unique.")
    return ids


def write_jsonl(path, records):
    with Path(path).open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_collection(output, records, population, profile, authenticated=False):
    """Write only allowlisted fields to a new directory, after validation."""
    for record in records:
        check_export_values(record)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if population:
        write_jsonl(output / "pool.jsonl", (
            {key: record[key] for key in (*PAPER_FIELDS, "num_reviews")}
            for record in records
        ))
    else:
        write_jsonl(output / "papers.jsonl", (
            {key: record[key] for key in PAPER_FIELDS} for record in records
        ))
        write_jsonl(output / "reviews_metadata.jsonl", (
            {"paper_id": record["paper_id"], **{
                key: review[key] for key in REVIEW_FIELDS[:4]
            }} for record in records for review in record["reviews"]
        ))
        write_jsonl(output / "raw_reviews.jsonl", (
            {"paper_id": record["paper_id"], "reviewer_id": review["reviewer_id"], **{
                key: review[key] for key in REVIEW_FIELDS[4:]
            }} for record in records for review in record["reviews"]
        ))
    provenance = {
        "source": API_URL,
        "invitation": SUBMISSION_INVITATION,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "eligible_population" if population else "frozen_paper_ids",
        "profile": profile,
        "paper_count": len(records),
        "official_review_count": sum(record["num_reviews"] for record in records),
        "ordering": "API sort=id, after pagination" if population else "input paper-ID order; API directReplies review order",
        "historical_snapshot": False,
        "scope": "Public metadata and Official_Review fields only; live contents can differ from the released snapshot.",
    }
    if authenticated:
        provenance["access_mode"] = "official_sdk_authenticated_public_only"
        provenance["visibility_rule"] = "Exported notes and official reviews explicitly include everyone in readers; restricted content fields are excluded."
    with (output / "collection.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--papers", type=Path, help="JSONL containing frozen paper_id values")
    source.add_argument("--population", action="store_true", help="Collect the currently eligible population, in API order")
    parser.add_argument("--profile", choices=("main", "batch2", "dev"), default="main")
    parser.add_argument("--authenticate", action="store_true",
                        help="Use the optional official SDK with OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD; export public records only")
    parser.add_argument("--output", required=True, type=Path, help="New output directory (must not exist)")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.population and args.profile == "dev":
        parser.error("dev uses frozen IDs, not population sampling")
    try:
        collection_options = {}
        if args.authenticate:
            collection_options = {"fetch": authenticated_fetch_page(), "public_only": True}
        records = []
        minimum = 0 if args.profile == "dev" else 3
        if args.population:
            for note in iter_public_notes(**collection_options):
                record = normalize_note(note, args.profile, minimum, include_reviews=False)
                if record is not None:
                    records.append(record)
        else:
            for paper_id in read_paper_ids(args.papers):
                notes = list(iter_public_notes(paper_id, **collection_options))
                if len(notes) != 1 or notes[0].get("id") != paper_id:
                    raise CollectionError("A requested paper was not returned uniquely; nothing written.")
                record = normalize_note(notes[0], args.profile, minimum)
                if record is None:
                    raise CollectionError("A requested paper is no longer eligible under the selected profile; nothing written.")
                records.append(record)
                time.sleep(0.3)
        if not records:
            raise CollectionError("No eligible records; nothing written.")
        write_collection(args.output, records, args.population, args.profile, authenticated=args.authenticate)
    except CollectionError as error:
        print(f"Collection failed: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError):
        print("Collection failed: invalid input or output; no response bodies are logged.", file=sys.stderr)
        return 1
    print(json.dumps({"completed": True, "papers": len(records), "population": args.population}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
