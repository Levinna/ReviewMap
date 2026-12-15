#!/usr/bin/env python3
"""Build a self-contained reviewer, author and area-chair workspace for one paper."""

import argparse
import json
from pathlib import Path

if __package__:
    from .analysis.corpus_metrics import STRATEGIES, menu
    from .role_data import load_paper
else:
    from analysis.corpus_metrics import STRATEGIES, menu
    from role_data import load_paper


CASE_PAPER = "v2oYZJ7Exo"
# Manual links and interpretations from Appendix G, separate from model predictions.
CASE_CONTEXT = "The authors publicly disavowed an unrelated third-party comment."
CASE_REPLIES = {
    ("Reviewer_LnWH", "W1"): {
        "id": "R1", "strategy": "CLARIFY", "resolution": "Scope clarified",
        "excerpt": "Trivial target properties",
        "reply": "The authors identify adsorption capacity and separation selectivity as the main "
                 "targets and point to Table 1 for the non-trivial properties.",
        "reading": "The reply clarifies which properties were evaluated. Does that also address "
                   "the concern about their value as benchmarks?",
    },
    ("Reviewer_LnWH", "W7"): {
        "id": "R5", "strategy": "DEFEND", "resolution": "Partial",
        "excerpt": "Given the weak empirical gains, it's unclear whether this added complexity is warranted",
        "reply": "The authors report monotonic improvements, over 30% lower MAE and about 30% "
                 "additional computational complexity.",
        "reading": "The reply addresses the performance trade-off. The comment also questions "
                   "the benchmark choice. Which part still needs discussion?",
    },
}


def is_appendix_g(paper, *, study):
    return study and paper["paper_id"] == CASE_PAPER and "coding_source" not in paper


def role_payload(paper, *, study):
    # Use the same menu function as the published analysis. An unresolved branch
    # contributes no options. A human can confirm or change either branch later.
    def ordered(act, p1=None, p2=None):
        active = menu(act, p1, p2)
        return [name for name in STRATEGIES if name in active]

    menus = {"CAL": ordered("CAL"), "FLAG": ordered("FLAG")}
    for p1 in ("no", "yes"):
        for p2 in ("no", "yes"):
            menus[f"ASM-{p1}-{p2}"] = ordered("ASM", p1, p2)

    case = is_appendix_g(paper, study=study)
    rows = []
    for item in paper["comments"]:
        key = item["reviewer_id"], item["comment_id"]
        row = dict(item)
        row.pop("link", None)
        if case and key in CASE_REPLIES:
            link = CASE_REPLIES[key]
            if link["excerpt"] not in row["comment_text"]:
                raise ValueError(f"Appendix G excerpt does not match {key}")
            row["link"] = dict(link)
        rows.append(row)
    result = dict(paper, comments=rows, menus=menus, strategies=STRATEGIES, study=study, case=case)
    if case:
        result["discussion"] = dict(context=CASE_CONTEXT, forum=f"https://openreview.net/forum?id={CASE_PAPER}")
    else:
        result.pop("discussion", None)
    return result


def render(paper, *, study=False):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # Keep review text literal even if it contains a closing script tag.
    data = json.dumps(role_payload(paper, study=study), allow_nan=False).replace("<", r"\u003c")
    return template.replace("<!--PAPER_DATA-->", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_id", help=f"Paper ID, e.g. {CASE_PAPER} for Appendix G")
    parser.add_argument("--comments", type=Path, help="Custom segmented_comments.jsonl used for aggregation")
    parser.add_argument("--panel", type=Path, help="Matching aggregate_v2.py output directory")
    parser.add_argument("--output", type=Path, required=True, help="New local .html file")
    args = parser.parse_args()
    if (args.comments is None) != (args.panel is None):
        parser.error("Use --comments and --panel together for a new corpus")
    if args.output.suffix.lower() != ".html":
        parser.error("Choose an .html output file")
    try:
        paper = load_paper(args.paper_id, comments=args.comments, panel=args.panel)
        page = render(paper, study=args.panel is None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(page)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Open {args.output} in a browser ({len(paper['comments'])} comments).")


if __name__ == "__main__":
    main()
