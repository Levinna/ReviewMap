"""Read the study index, run a private CPU verification, or load one public ICLR forum."""

from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import aggregate_v2 as agg, iclr_corpus
    from .build_prompts import load_jsonl
    from .iclr_source import NOTE_ID
else:
    import aggregate_v2 as agg
    import iclr_corpus
    from build_prompts import load_jsonl
    from iclr_source import NOTE_ID


# Reviewed conference editions available in the pinned community snapshot.
ICLR_YEARS = (2013, 2014, *range(2017, 2027))


def study_index():
    """List study papers in corpus order, exposing only IDs and titles."""
    papers = []
    for source in agg.default_config()["comments"]:
        rows = load_jsonl((agg.ROOT / source).with_name("papers.jsonl"))
        papers.extend(dict(paper_id=row["paper_id"], title=row["paper_title"]) for row in rows)
    if len({row["paper_id"] for row in papers}) != len(papers):
        raise ValueError("Duplicate paper ID in the study index.")
    return papers


def reproduce_study():
    """Return verified counts from a fresh run of the released reproduction command."""
    try:
        with TemporaryDirectory(prefix="reviewmap-") as directory:
            output = Path(directory) / "results"
            # The CLI changes import paths and prints its local output directory.
            # Run it separately and read only its checked report on success.
            subprocess.run(
                [sys.executable, "-I", "-B", str(agg.ROOT / "reproduce.py"), "--output", str(output)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            report = json.loads((output / "results.json").read_bytes())
            main = report["main_corpus"]
            return dict(completed=True, matched=True, papers=main["papers"], comments=main["comments"],
                        reviews=main["reviewer_paper_instances"], acts=main["act_distribution"],
                        zero_cal=main["zero_CAL_reviews"], dev_comments=report["human_validation"]["comments"],
                        final_act_agreement_percent=report["header_sensitivity"]["final_act_agreement_percent"])
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
        raise ValueError("Study verification failed. Run reproduce.py in a terminal for details.") from None


def iclr_record(year, forum_id=None):
    """Return the native (paper, metadata, raw, comments) for one eligible public forum."""
    if isinstance(year, str) and year.strip() in map(str, ICLR_YEARS):
        year = int(year)
    if type(year) is not int or year not in ICLR_YEARS:
        raise ValueError("Select an ICLR edition from 2013–2014 or 2017–2026.")
    if isinstance(forum_id, str):
        forum_id = forum_id.strip() or None
    if forum_id is not None and (not isinstance(forum_id, str) or not NOTE_ID.fullmatch(forum_id)):
        raise ValueError("Enter an OpenReview forum ID or leave the field blank.")

    source = iclr_corpus.snapshot_source(year)
    with closing(iclr_corpus.snapshot_records(source["url"])) as records:
        for note in iclr_corpus.iter_forums(year, forum_id=forum_id, records=records):
            result = iclr_corpus.normalize_forum(year, note)
            if result[3]:
                return result
            if forum_id:
                raise ValueError("This forum has no codable public official reviews.")
    raise ValueError(f"No matching reviewed submission in the ICLR {year} snapshot.")
