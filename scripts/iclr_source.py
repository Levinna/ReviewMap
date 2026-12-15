"""Read public ICLR main-track submission notes and their official review replies.

OpenReview has used three submission invitation conventions and two APIs. Live
reads are paginated and use only the documented notes endpoint. Reading saved
API notes applies the same venue, field visibility and review-type checks.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


FIRST_YEAR = 2013
PAPER_FIELDS = {"title", "abstract", "keywords"}
NOTE_ID = re.compile(r"[A-Za-z0-9_:-]+")
# v1 2017: .../-/paper32/official/review. Later v1: .../-/Paper32/Official_Review
# or .../Paper32/-/Official_Review. v2: .../Submission32/-/Official_Review.
OFFICIAL_INVITE = re.compile(
    r"(?:/-/(?:paper\d+/)?(?:official/review|official_review)"
    r"|/(?:paper|submission)\d+/-/official_review)$", re.I
)


EARLY_INVITATION = {
    2013: "ICLR.cc/2013/-/submission/review",
    2014: "ICLR.cc/2014/-/submission/conference/review",
}
EARLY_REVIEWER = re.compile(r"anonymous reviewer [a-z0-9]{1,32}$", re.I)
MAIN_DECISIONS_2013 = {"conferenceOral-iclr2013-conference", "conferencePoster-iclr2013-conference"}


class SourceError(ValueError):
    """Short collection error safe for the CLI to report."""


class YearUnavailable(SourceError):
    """The venue directory has no public ICLR main-track source for this year."""


@dataclass(frozen=True)
class YearProfile:
    year: int
    venue_id: str
    api_version: int
    invitation: str
    availability: str

    @property
    def base_url(self):
        return "https://api2.openreview.net" if self.api_version == 2 else "https://api.openreview.net"


def profile_for_year(year):
    if not isinstance(year, int) or not FIRST_YEAR <= year <= date.today().year + 1:
        raise SourceError(f"Enter a conference year from {FIRST_YEAR} through {date.today().year + 1}.")
    legacy = year in (2013, 2014, 2017)
    venue = f"ICLR.cc/{year}/" + ("conference" if legacy else "Conference")
    invitation = "submission" if legacy else ("Blind_Submission" if year < 2024 else "Submission")
    return YearProfile(year, venue, 1 if year < 2024 else 2, f"{venue}/-/{invitation}",
                       "no-main-track" if year in (2015, 2016) else "configured")


def _invitations(note):
    values = note.get("invitations")
    if not isinstance(values, list):
        values = [note.get("invitation")]
    return [value for value in values if isinstance(value, str)]


def _public(note):
    return (isinstance(note, dict) and isinstance(note.get("readers"), list)
            and "everyone" in note["readers"] and not note.get("nonreaders") and not note.get("ddate"))


def _review_invitation(year, invitation):
    if year in EARLY_INVITATION:
        return invitation == EARLY_INVITATION[year]
    prefix = f"iclr.cc/{year}/conference"
    folded = invitation.casefold()
    return folded.startswith(prefix) and bool(OFFICIAL_INVITE.fullmatch(folded[len(prefix):]))


def is_official_review(year, note):
    if not _public(note):
        return False
    if year in EARLY_INVITATION:
        signatures = note.get("signatures") or []
        if not (isinstance(signatures, list) and len(signatures) == 1 and
                isinstance(signatures[0], str) and EARLY_REVIEWER.fullmatch(signatures[0])):
            return False
    return any(_review_invitation(year, invitation) for invitation in _invitations(note))


def _submission(profile, note):
    if not _public(note):
        return False
    if not isinstance(note.get("id"), str) or not NOTE_ID.fullmatch(note["id"]):
        return False
    if note.get("replyto") or note.get("forum", note["id"]) != note["id"]:
        return False
    if profile.year == 2013:
        # Both tracks used the very same submission invitation. A bare "reject"
        # has no track in this archive, so include explicit conference decisions.
        decision = (note.get("content") or {}).get("decision")
        if not isinstance(decision, str) or decision not in MAIN_DECISIONS_2013:
            return False
    return any(inv.casefold() == profile.invitation.casefold() for inv in _invitations(note))


def _project(note, invitation, *, paper):
    # The normalizer owns the names of the supported review-form fields.
    if __package__:
        from .iclr_parse import CONFIDENCES, FIELDS, NON_COMMENT, SCORES, field_key
    else:
        from iclr_parse import CONFIDENCES, FIELDS, NON_COMMENT, SCORES, field_key
    allowed = PAPER_FIELDS if paper else FIELDS.keys() | set(SCORES) | set(CONFIDENCES)
    result = {key: note[key] for key in ("id", "forum", "replyto", "number") if key in note}
    result["readers"] = ["everyone"]
    if invitation in EARLY_INVITATION.values() and not paper:
        result["signatures"] = note["signatures"][:1]
    if "invitation" in note:
        result["invitation"] = invitation
    else:
        result["invitations"] = [invitation]
    content = {}
    unmapped = []
    for name, value in (note.get("content") or {}).items():
        key = field_key(name)
        if isinstance(value, dict):
            if value.get("nonreaders") or ("readers" in value and not _public(value)):
                continue
            value = value.get("value")
        if key in allowed:
            if isinstance(value, (str, int, float)) or (key == "keywords" and isinstance(value, list)
                    and all(isinstance(word, str) for word in value)):
                content[name] = {"value": value} if isinstance(note["content"][name], dict) else value
        elif not paper and key not in NON_COMMENT and re.fullmatch(r"[a-z][a-z0-9_]{0,80}", key):
            unmapped.append(key)
    result["content"] = content
    if unmapped:
        result["details"] = {"unmappedFields": sorted(set(unmapped))}
    return result


def _review(year, note, forum=None):
    if not is_official_review(year, note):
        return None
    identifier = note.get("id")
    parent = note.get("forum")
    if not isinstance(identifier, str) or not NOTE_ID.fullmatch(identifier):
        return None
    if not isinstance(parent, str) or not NOTE_ID.fullmatch(parent) or note.get("replyto") != parent:
        return None
    if forum is not None and parent != forum:
        return None
    invitation = next(i for i in _invitations(note) if _review_invitation(year, i))
    return _project(note, invitation, paper=False)


def _join(profile, note, replies):
    paper = _project(note, profile.invitation, paper=True)
    if profile.year == 2013:
        paper["content"]["decision"] = note["content"]["decision"]
    unique = {}
    for review in replies:
        unique[review["id"]] = review
    paper["details"] = {"directReplies": list(unique.values())}
    return paper


def _unpack(record):
    if isinstance(record, dict) and "notes" in record:
        record = record["notes"]
    records = record if isinstance(record, list) else [record]
    for note in records:
        # Saved edit API exports can wrap each note in its edit envelope.
        if isinstance(note, dict) and isinstance(note.get("note"), dict):
            wrapper = note
            if "readers" in wrapper and not _public(wrapper):
                continue
            note = wrapper["note"]
            if "replies" in wrapper:
                if not isinstance(wrapper["replies"], list):
                    raise SourceError("The snapshot replies field must be a list.")
                note = dict(note, details=dict(note.get("details") or {}, replies=wrapper["replies"]))
        if not isinstance(note, dict) or not isinstance(note.get("id"), str):
            raise SourceError("Expected OpenReview note objects with id in the input file.")
        yield note


def _file_records(path):
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            for line in stream:
                if line.strip():
                    yield from _unpack(json.loads(line))
        else:
            yield from _unpack(json.load(stream))


def _embedded(note):
    details = note.get("details") or {}
    for key in ("directReplies", "replies"):
        replies = details.get(key) or []
        if not isinstance(replies, list):
            raise SourceError("Expected a list of OpenReview reply notes.")
        yield from replies


def _grouped(profile, records, forum_id, indexed=None):
    for note in records:
        if not _submission(profile, note) or (forum_id and note["id"] != forum_id):
            continue
        replies = [] if indexed is None else list(indexed.pop(note["id"], []))
        for item in _embedded(note):
            review = _review(profile.year, item, note["id"])
            if review:
                replies.append(review)
        yield _join(profile, note, replies)


def _offline(profile, path, forum_id):
    # Separate flat replies can occur before or after their submission. Index only
    # eligible public fields. A nested JSONL file uses no separate reply index.
    indexed = defaultdict(list)
    for note in _file_records(path):
        review = _review(profile.year, note, forum_id)
        if review:
            indexed[review["forum"]].append(review)
    yield from _grouped(profile, _file_records(path), forum_id, indexed)


def _anonymous_fetch(profile):
    def fetch(params):
        req = Request(profile.base_url + "/notes?" + urlencode(params),
                      headers={"User-Agent": "ReviewMap-ICLR/1.0", "Accept": "application/json"})
        try:
            with urlopen(req, timeout=60) as response:
                data = json.load(response)
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise SourceError(f"OpenReview declined anonymous access (HTTP {exc.code}). "
                                  "Use an authorized --authenticate session or a public notes export.") from None
            if exc.code == 429:
                raise SourceError("OpenReview rate-limited this request (HTTP 429). Retry later.") from None
            raise SourceError(f"OpenReview notes request failed (HTTP {exc.code}).") from None
        except (URLError, OSError, ValueError):
            raise SourceError("OpenReview request failed or returned non-JSON data.") from None
        if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
            raise SourceError("OpenReview returned an unexpected notes response.")
        return data["notes"]
    return fetch


def _authenticated_fetch(profile):
    if __package__:
        from .collect_openreview import authenticated_fetch_page, _quiet_sdk_call
    else:
        from collect_openreview import authenticated_fetch_page, _quiet_sdk_call
    if profile.api_version == 2:
        return authenticated_fetch_page()
    import os
    username, password = os.environ.get("OPENREVIEW_USERNAME"), os.environ.get("OPENREVIEW_PASSWORD")
    if not username or not password:
        raise SourceError("Authentication requires OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD.")
    try:
        import openreview
    except ImportError:
        raise SourceError("Install the optional openreview-py dependency for authenticated collection.") from None
    try:
        client = _quiet_sdk_call(lambda: openreview.Client(baseurl=profile.base_url,
                                                           username=username, password=password))
    except Exception:
        raise SourceError("OpenReview SDK authentication failed.") from None
    def fetch(params):
        try:
            notes = _quiet_sdk_call(lambda: client.get_notes(**params))
            result = []
            for note in notes:
                record = note.to_json()
                if getattr(note, "details", None) is not None:
                    record["details"] = note.details
                result.append(record)
            return result
        except Exception:
            raise SourceError("OpenReview SDK request failed.") from None
    return fetch


def _pages(fetch, profile, query, size):
    sort = "id" if profile.api_version == 2 else ("number:asc" if "invitation" in query else "tcdate:asc")
    params = dict(query, limit=size, sort=sort)
    previous_cursor = None
    while True:
        notes = fetch(params)
        if not isinstance(notes, list):
            raise SourceError("OpenReview returned an unexpected notes response.")
        yield from notes
        if len(notes) < size:
            return
        cursor = notes[-1].get("id")
        if not cursor or cursor == previous_cursor:
            raise SourceError("OpenReview pagination did not advance.")
        previous_cursor = cursor
        if profile.api_version == 2:
            params["after"] = cursor
        else:
            params["offset"] = params.get("offset", 0) + len(notes)


def _live(profile, fetch, forum_id, limit):
    selector = {"id": forum_id} if forum_id else {"invitation": profile.invitation}
    papers = _pages(fetch, profile, dict(selector, details="directReplies"), min(limit or 50, 50))
    for note in papers:
        if not _submission(profile, note) or (forum_id and note["id"] != forum_id):
            continue
        items = (note.get("details") or {}).get("directReplies")
        if not isinstance(items, list):
            items = _pages(fetch, profile, {"forum": note["id"]}, 100)
        reviews = (_review(profile.year, item, note["id"]) for item in items)
        yield _join(profile, note, (value for value in reviews if value is not None))


def iter_forums(year, *, limit=None, forum_id=None, notes_file=None, records=None, authenticate=False):
    """Yield public main-track root notes with only direct, public official reviews.

    limit counts exported submissions, even if a submission has no public reviews.
    Saved input accepts a note, a notes array/envelope, or one per JSONL line.
    records accepts grouped {note, replies} records or roots with embedded replies.
    For a flat export with replies in arbitrary order, pass its path as notes_file.
    """
    profile = profile_for_year(year)
    if profile.availability == "no-main-track":
        raise YearUnavailable(f"ICLR {year} has no indexed OpenReview main conference track.")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise SourceError("limit must be positive.")
    if forum_id is not None and (not isinstance(forum_id, str) or not NOTE_ID.fullmatch(forum_id)):
        raise SourceError("Invalid OpenReview forum id.")
    if sum((notes_file is not None, records is not None, bool(authenticate))) > 1:
        raise SourceError("Choose exactly one of saved file, grouped records or authenticated collection.")
    if records is not None:
        notes = (note for record in records for note in _unpack(record))
        stream = _grouped(profile, notes, forum_id)
    elif notes_file is not None:
        stream = _offline(profile, Path(notes_file), forum_id)
    else:
        fetch = _authenticated_fetch(profile) if authenticate else _anonymous_fetch(profile)
        stream = _live(profile, fetch, forum_id, limit)
    seen = set()
    for note in stream:
        if note["id"] in seen:
            continue
        seen.add(note["id"])
        yield note
        if (limit and len(seen) == limit) or forum_id:
            return
