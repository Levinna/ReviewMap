"""Apply the study's two historical area-by-decision sampling profiles.

The main sample combines main150 and batch2 (350 papers). Both use seed 42,
but their minimum allocations differ. Pool order is significant and retained.
The original population snapshots were not archived; sampling a current pool
does not guarantee the historical paper IDs. Frozen IDs are in the data release.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys


PROFILES = {
    "main150": {"target": 150, "minimum_per_group": 1, "minimum_per_area": 3},
    "batch2": {"target": 350, "minimum_per_group": 3, "minimum_per_area": 3},
}
SEED = 42
ACCEPT_RATIO = 0.388


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def allocate(areas, by_area, group, target, minimum):
    """Preserve minimum allocation and largest-remainder arithmetic/order."""
    pool = {area: len(by_area[area][group]) for area in areas}
    allocation = {area: min(minimum, pool[area]) for area in areas}
    remaining = target - sum(allocation.values())
    if remaining <= 0:
        return allocation
    eligible = {area: pool[area] - allocation[area] for area in areas if pool[area] > allocation[area]}
    total = sum(eligible.values())
    if total == 0:
        return allocation
    raw = {area: remaining * (eligible[area] / total) for area in eligible}
    floored = {area: int(value) for area, value in raw.items()}
    leftover = remaining - sum(floored.values())
    by_fraction = sorted(eligible, key=lambda area: raw[area] - floored[area], reverse=True)
    for index in range(min(leftover, len(by_fraction))):
        floored[by_fraction[index]] += 1
    for area in floored:
        allocation[area] = min(allocation[area] + floored[area], pool[area])
    return allocation


def stratified_sample(papers, profile):
    """Return ordered sampled records without changing the process-global RNG."""
    config = PROFILES[profile]
    rng = random.Random(SEED)
    accept_target = round(config["target"] * ACCEPT_RATIO)
    reject_target = config["target"] - accept_target
    by_area = defaultdict(lambda: {"Accept": [], "Reject": []})
    for paper in papers:
        decision = paper["paper_decision"]
        if decision not in ("Oral", "Poster", "Reject"):
            raise ValueError("Sampling requires eligible Oral, Poster, or Reject records.")
        group = "Accept" if decision in ("Oral", "Poster") else "Reject"
        by_area[paper["paper_primary_area"]][group].append(paper)
    areas = sorted(by_area)
    accepted = allocate(areas, by_area, "Accept", accept_target, config["minimum_per_group"])
    rejected = allocate(areas, by_area, "Reject", reject_target, config["minimum_per_group"])
    for area in areas:
        total = accepted[area] + rejected[area]
        if total < config["minimum_per_area"]:
            deficit = config["minimum_per_area"] - total
            add_reject = min(deficit, len(by_area[area]["Reject"]) - rejected[area])
            rejected[area] += add_reject
            deficit -= add_reject
            if deficit > 0:
                accepted[area] += min(deficit, len(by_area[area]["Accept"]) - accepted[area])
    sampled = []
    for area in areas:
        for group, counts in (("Accept", accepted), ("Reject", rejected)):
            if counts[area] > 0:
                pool = by_area[area][group]
                sampled.extend(rng.sample(pool, min(counts[area], len(pool))))
    return sampled


def sample_pool(pool, profile, exclude_ids=()):
    ids = [paper["paper_id"] for paper in pool]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Pool IDs must be nonempty and unique.")
    excluded = set(exclude_ids)
    eligible = [paper for paper in pool if paper["paper_id"] not in excluded
                and paper["paper_decision"] in ("Oral", "Poster", "Reject")
                and paper["num_reviews"] >= 3]
    selected = stratified_sample(eligible, profile)
    if len(selected) != PROFILES[profile]["target"]:
        raise ValueError("Pool cannot satisfy this historical sampling profile's target.")
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True, help="Ordered pool.jsonl from the collection command")
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="Paper-ID JSONL to exclude; repeat for main and dev")
    parser.add_argument("--output", type=Path, required=True, help="New selected-paper JSONL file")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new file")
    if args.profile == "batch2" and not args.exclude:
        parser.error("batch2 requires --exclude for main and development paper IDs")
    try:
        exclusions = {paper["paper_id"] for path in args.exclude for paper in read_jsonl(path)}
        selected = sample_pool(read_jsonl(args.pool), args.profile, exclusions)
        # Only fields needed for selection/recollection leave this command.
        fields = ("paper_id", "paper_title", "paper_abstract", "paper_keywords", "paper_tldr",
                  "paper_decision", "paper_primary_area", "num_reviews")
        records = [{key: paper[key] for key in fields if key in paper} for paper in selected]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        message = str(error) if type(error) is ValueError else "Invalid pool, exclusion file, or output."
        print(f"Sampling failed: {message}", file=sys.stderr)
        return 1
    print(json.dumps({"completed": True, "profile": args.profile, "papers": len(records),
                      "seed": SEED, "accept": sum(p["paper_decision"] in ("Oral", "Poster") for p in records),
                      "historical_ids_guaranteed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
