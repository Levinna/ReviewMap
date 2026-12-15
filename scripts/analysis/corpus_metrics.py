#!/usr/bin/env python3
"""Compute scaffold dependence and primary-area metrics from final labels.

Pass the repository root to --bundle and the consensus JSONL to --final.
The structural count measures how many comment–strategy combinations are
determined by the act across valid attribute assignments.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles


STRATEGIES = ("LEVERAGE", "DEFEND", "CONCEDE", "CLARIFY", "ACCEPT")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    # Physical JSONL records: str.splitlines() also splits literal Unicode
    # separators inside valid comment strings in this corpus.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def key(row):
    return row["paper_id"], row["reviewer_id"], row["comment_id"]


def unique_index(rows, key_fn):
    result = {}
    for row in rows:
        k = key_fn(row)
        assert k not in result, ("duplicate", k)
        result[k] = row
    return result


def fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "percent": 100 * numerator / denominator if denominator else None}


def menu(act, p1=None, p2=None):
    if act == "FLAG":
        return frozenset()
    if act == "CAL":
        return frozenset(STRATEGIES[:3])
    assert act == "ASM"
    available = set()
    if p1 == "yes":
        available.update(STRATEGIES[:4])
    if p2 == "yes":
        available.update(STRATEGIES)
    return frozenset(available)


def length_standardization(section_items, cutoffs):
    """Weight within-band CAL shares by the pooled Strengths/Weaknesses counts."""
    bands = [{"upper_bound_words": bound, "pooled_count": 0, "sections": {}}
             for bound in [*cutoffs, None]]
    for section, items in section_items.items():
        counts = [Counter() for _ in bands]
        for words, code in items:
            counts[bisect_left(cutoffs, words)][code] += 1
        for band, count in zip(bands, counts):
            n = sum(count.values())
            if n == 0:
                raise ValueError(f"No {section} comments in length band ending at {band['upper_bound_words']}")
            band["sections"][section] = fraction(count["CAL"], n)
            band["pooled_count"] += n
    total = sum(band["pooled_count"] for band in bands)
    percents = {
        section: sum(band["pooled_count"] * band["sections"][section]["percent"]
                     for band in bands) / total
        for section in section_items
    }
    return {"bands": bands, "standardized_CAL_percent": percents,
            "strength_to_weakness_ratio": percents["Strength"] / percents["Weakness"]}


def comment_length_analysis(segments, labels):
    sections = {"Strength": [], "Weakness": []}
    for comment_key, segment in segments.items():
        section = segment["comment_section"]
        if section in sections:
            words = len(segment["comment_text"].split())
            sections[section].append((words, labels[comment_key]["code"]))
    pooled_lengths = []
    unadjusted = {}
    for section, items in sections.items():
        lengths = [words for words, _ in items]
        pooled_lengths.extend(lengths)
        cal_count = sum(code == "CAL" for _, code in items)
        unadjusted[section] = {"median_words": median(lengths),
                               "CAL_share": fraction(cal_count, len(items))}
    strength = unadjusted["Strength"]["CAL_share"]["percent"]
    weakness = unadjusted["Weakness"]["CAL_share"]["percent"]
    return {
        "unit": "Whitespace-separated words per released comment in Strengths or Weaknesses.",
        "pooled_comments": len(pooled_lengths), "unadjusted": unadjusted,
        "unadjusted_strength_to_weakness_ratio": strength / weakness,
        "fixed_bands": length_standardization(sections, [10, 20, 40, 80]),
        "pooled_quintiles": length_standardization(
            sections, quantiles(pooled_lengths, n=5, method="inclusive")),
    }


def calculate(bundle, final_path):
    input_names = ["Data/main/corpus/main/segmented_comments.jsonl",
                   "Data/main/corpus/batch2/segmented_comments.jsonl",
                   "Data/main/corpus/main/papers.jsonl",
                   "Data/main/corpus/batch2/papers.jsonl",
                   "main/final_consensus.jsonl"]
    inputs = [bundle / name for name in input_names[:4]] + [final_path]
    expected = unique_index([row for path in inputs[:2]
                             for row in read_jsonl(path)], key)
    papers = unique_index([row for path in inputs[2:4]
                           for row in read_jsonl(path)], lambda row: row["paper_id"])
    final = unique_index(read_jsonl(inputs[4]), key)
    assert set(final) == set(expected)
    assert {k[0] for k in expected} == set(papers)
    assert len(final) == 17654 and len(papers) == 500
    rows = list(final.values())
    counts = Counter(row["code"] for row in rows)
    assert set(counts) == {"ASM", "CAL", "FLAG"}
    asm = [row for row in rows if row["code"] == "ASM"]
    joint = Counter((row["claim_relevant"], row["standard_relevant"]) for row in asm)

    # Enumerate only combinations allowed by the guideline, P1 OR P2 = yes.
    valid_asm = (("yes", "no"), ("no", "yes"), ("yes", "yes"))
    possible_menus = {"ASM": [menu("ASM", p1, p2) for p1, p2 in valid_asm],
                      "CAL": [menu("CAL")], "FLAG": [menu("FLAG")]}
    invariant_by_act = {act: [strategy for strategy in STRATEGIES
                             if len({strategy in m for m in menus}) == 1]
                        for act, menus in possible_menus.items()}
    invariant_count = sum(counts[act] * len(strategies)
                          for act, strategies in invariant_by_act.items())
    pairs = len(rows) * len(STRATEGIES)
    assert invariant_count == pairs - counts["ASM"]
    no_yes = [row for row in asm if row["claim_relevant"] != "yes"
              and row["standard_relevant"] != "yes"]
    no_no = [row for row in no_yes if row["claim_relevant"] == "no"
             and row["standard_relevant"] == "no"]
    unresolved_no_yes = [row for row in no_yes if "unresolved" in
                         (row["claim_relevant"], row["standard_relevant"])]
    assert len(no_yes) == len(no_no) + len(unresolved_no_yes)
    unresolved_accept_with_base = sum(row["claim_relevant"] == "yes"
                                     and row["standard_relevant"] == "unresolved"
                                     for row in asm)
    p2_tiers = Counter(row["_attribute_support"]["standard_relevant"]["tier"] for row in asm)
    menu_sizes = Counter(len(menu(row["code"], row["claim_relevant"], row["standard_relevant"]))
                         for row in rows)
    # This is execution of the displayed mapping, not act-only determination.
    active_asm_count = len(asm) - len(no_yes)
    all_memberships_resolved = len(rows) - len(no_yes) - unresolved_accept_with_base

    area_codes = defaultdict(Counter)
    area_papers = defaultdict(list)
    for paper_id, paper in papers.items():
        assert paper["paper_primary_area"]
        area_papers[paper["paper_primary_area"]].append(paper_id)
    for row in rows:
        area_codes[papers[row["paper_id"]]["paper_primary_area"]][row["code"]] += 1
    areas = []
    for area, codes in area_codes.items():
        ids = area_papers[area]
        decisions = Counter(papers[paper_id]["paper_decision"] for paper_id in ids)
        assert set(decisions) <= {"Reject", "Poster", "Oral"}
        areas.append({"primary_area": area, "papers": len(ids),
                      "accepted_papers": decisions["Poster"] + decisions["Oral"],
                      "rejected_papers": decisions["Reject"],
                      "comments": sum(codes.values()), "act_counts": dict(codes),
                      "CAL_comment_share": fraction(codes["CAL"], sum(codes.values()))})
    areas.sort(key=lambda row: row["CAL_comment_share"]["percent"])
    assert len(areas) == 21
    assert sum(row["papers"] for row in areas) == 500
    assert sum(row["comments"] for row in areas) == 17654
    assert sum(row["act_counts"]["CAL"] for row in areas) == counts["CAL"]

    report = {
        "schema": "reviewmap-corpus-metrics-v1",
        "input_condition": "score/confidence-provided canonical main analysis",
        "inputs": [{"path": name, "sha256": sha256(path)} for name, path in zip(input_names, inputs)],
        "script_sha256": sha256(Path(__file__)),
        "universe": {"papers": len(papers), "comments": len(rows), "act_counts": dict(counts)},
        "comment_length": comment_length_analysis(expected, final),
        "scaffold": {
            "strategies": STRATEGIES,
            "structural_act_determination": {
                **fraction(invariant_count, pairs),
                "unit": "comment-by-candidate-strategy inclusion/exclusion pair",
                "assumption": "ASM attributes satisfy P1=yes OR P2=yes; enumerated domain excludes unresolved and no/no",
                "invariant_strategy_memberships_by_act": invariant_by_act,
                "attribute_dependent_pair": "ACCEPT membership for ASM depends on P2",
                "exclusions_also_count": True,
                "not_an_estimate_of": ["accuracy", "fraction of comments with act-only complete menus",
                                       "observed menu availability with unresolved fields", "safe automation"],
            },
            "observed_joint_ASM_attributes": [{"P1": p1, "P2": p2, "count": count}
                                               for (p1, p2), count in sorted(joint.items())],
            "comments_with_entire_mapping_fixed_by_act": {
                **fraction(counts["CAL"] + counts["FLAG"], len(rows)),
                "unit": "comment, conditional on its selected act",
                "includes": "CAL fixed menu and FLAG empty menu; ASM always has a P2-dependent ACCEPT decision",
                "not_an_estimate_of": "actual interface automation coverage, since contested acts and all suggestions still require inspection",
            },
            "observed_no_active_ASM_branch": {
                **fraction(len(no_yes), len(asm)),
                "unresolved_without_another_yes": len(unresolved_no_yes),
                "resolved_no_no_guideline_violations": len(no_no),
                "interpretation": "Current mapping holds these comments for direct reading; do not impute valid combinations.",
            },
            "observed_ASM_with_at_least_one_active_branch": fraction(active_asm_count, len(asm)),
            "observed_P1_yes_P2_unresolved": unresolved_accept_with_base,
            "observed_menu_sizes_including_zero": dict(sorted(menu_sizes.items())),
            "observed_comments_with_all_candidate_memberships_resolved": {
                **fraction(all_memberships_resolved, len(rows)),
                "note": "Includes CAL and FLAG fixed menus and ASM with active branch and resolved P2. Requires reading attributes, so not act-only coverage.",
            },
            "P2_final_stage_support_tiers": dict(p2_tiers),
            "conditional_act_invariant_or_P2_unanimous_pairs": {
                **fraction(invariant_count + p2_tiers["3_of_3"], pairs),
                "note": "Counts act-invariant pairs plus ASM ACCEPT pairs with unanimous P2 votes, conditional on valid ASM combinations. Unanimity describes agreement and does not establish automation coverage.",
            },
        },
        "area_analysis": {
            "unit": "comments grouped by their paper's recorded primary area",
            "denominator": "all original comments in each area, including FLAG",
            "uncertainty_scope": "Descriptive finite-sample rates, not confidence bounds or cross-venue generalization.",
            "global_CAL_comment_share": fraction(counts["CAL"], len(rows)),
            "minimum": areas[0], "maximum": areas[-1], "areas": areas,
            "min_accepted_papers_in_area": min(row["accepted_papers"] for row in areas),
            "min_rejected_papers_in_area": min(row["rejected_papers"] for row in areas),
            "min_papers_in_area": min(row["papers"] for row in areas),
            "max_papers_in_area": max(row["papers"] for row in areas),
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = calculate(args.bundle.resolve(), args.final)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
