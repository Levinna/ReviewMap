#!/usr/bin/env python3
"""Show a comment from the 500-paper study and the votes behind its saved label."""

import argparse

if __package__:
    from . import aggregate_v2 as agg
else:
    import aggregate_v2 as agg


def find_row(paths, key):
    rows, _ = agg.read_rows(paths, only_key=key)
    return rows.get(key)


def inspect_comment(paper_id, reviewer_id, comment_id):
    config = agg.default_config()
    key = agg.coding_key(dict(paper_id=paper_id, reviewer_id=reviewer_id, comment_id=comment_id))
    source = find_row([agg.ROOT / path for path in config["comments"]], key)
    if source is None:
        raise ValueError(f"No study comment matches {paper_id} / {reviewer_id} / {comment_id}. "
                         "Copy the three IDs from the same segmented_comments.jsonl row.")
    final = find_row([agg.ROOT / "Data/main/aggregation/final_consensus.jsonl"], key)
    if final is None:
        raise ValueError("The source comment has no saved panel label.")

    lines = [f"{paper_id} / {source['reviewer_id']} / {comment_id} ({source['comment_section']})",
             source["comment_text"], "", "Model       Run 1    Run 2    Run 3    Model vote"]
    for model in config["models"]:
        runs = []
        for number in (1, 2, 3):
            paths = [agg.ROOT / folder / f"run_{number}" / "all_codings.jsonl" for folder in model["dirs"]]
            runs.append(find_row(paths, key))
        vote, _ = agg.act_vote(runs, "runs")
        labels = [str(row.get("code") or "invalid") if row is not None else "missing" for row in runs]
        lines.append(f"{model['name'].capitalize():<12}{labels[0]:<9}{labels[1]:<9}{labels[2]:<9}{vote or 'no vote'}")

    support = final["_act_support"]
    lines.extend(["", f"Saved panel label: {final['code']} ({support['support']}/{support['expected_voters']} models)"])
    if support["tier"] == "no_majority":
        order = ", ".join(model["name"].capitalize() for model in config["models"])
        lines.append(f"Three-way tie. Model order breaks the tie: {order}.")
    for field, act in agg.TARGETS.items():
        if act == final["code"]:
            lines.append(f"{field} = {final[field]}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_id", help="OpenReview paper ID")
    parser.add_argument("reviewer_id", help="Reviewer pseudonym, e.g. Reviewer_CW52")
    parser.add_argument("comment_id", help="Comment ID within the review, e.g. S2")
    args = parser.parse_args()
    try:
        print(inspect_comment(args.paper_id, args.reviewer_id, args.comment_id))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
