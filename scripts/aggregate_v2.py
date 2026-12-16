#!/usr/bin/env python3
"""ReviewMap two-stage aggregation and agreement statistics (standard library).

Run from the extracted artifact root:
  python3 scripts/aggregate_v2.py --config configs/main.json --output NEW_DIR

Inputs are saved parsed runs. No inference is performed. Existing output
directories are never overwritten. Model order determines three-way act ties.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import statistics

if __package__:
    from .corpus_adapter import file_sha256, segment_inventory_sha256
else:
    from corpus_adapter import file_sha256, segment_inventory_sha256

ROOT = Path(__file__).resolve().parents[1]
VERSION = "reviewmap-aggregation-v2"
ACTS = ("ASM", "CAL", "FLAG")
TARGETS = {"claim_relevant": "ASM", "standard_relevant": "ASM", "grounded": "CAL"}
VALID = ("yes", "no")


def default_config():
    return json.loads((ROOT / "configs/main.json").read_text(encoding="utf-8"))


def coding_key(row):
    reviewer = row.get("reviewer_id", "").removeprefix("Reviewer_")
    return (row["paper_id"], f"{reviewer}_{row['comment_id']}" if reviewer else row["comment_id"])


def read_rows(paths, *, only_key=None):
    """Load all keys or a single requested key, with counts and the last row for each."""
    data, counts = {}, Counter()
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    key = coding_key(row)
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"Invalid row {path}:{number}: {error}") from error
                if only_key is not None and key != only_key:
                    continue
                counts[key] += 1
                data[key] = row
    return data, counts


def act_vote(rows, stage):
    """Retain legacy ties; missing/invalid model acts cannot vote at stage two.

    Stage one retains historical raw-run handling for the controlled comparison.
    Its emitted expected-universe placeholder has code=None when all runs miss
    the item. Such a row must remain an abstention, not a vote for None.
    """
    observed = [row.get("code") for row in rows if row is not None]
    present = [value for value in observed if value in ACTS] if stage == "models" else observed
    counts = Counter(present)
    if not present:
        winner, support = None, 0
    else:
        winner, support = counts.most_common(1)[0]
        if stage == "runs" and support <= len(present) / 2:
            winner = present[0]
            support = counts[winner]
    if stage == "runs":
        legacy = ("missing" if not present else "unanimous" if support == len(present)
                  else "majority" if support > len(present) / 2 else "no_majority")
    else:
        legacy = ("unanimous" if support == 3 else "2of3" if support == 2
                  else "no_majority" if len(present) == 3 else "partial_coverage")
    tier = ("unanimous_3" if support == 3 else "majority_2" if support == 2
            else "no_majority" if len(present) == 3 else "partial_coverage" if present else "missing")
    return winner, {"votes": dict(counts), "available_voters": len(present),
                    "expected_voters": 3, "support": support, "tier": tier,
                    "legacy_consistency": legacy,
                    "missing_act_voters": sum(row is None or row.get("code") is None for row in rows),
                    "invalid_act_voters": sum(value is not None and value not in ACTS for value in observed)}


def attribute_vote(rows, code, field):
    """One shared act-conditional >=2 yes/no rule for runs and models."""
    target = TARGETS[field]
    base = {"target_act": target, "expected_voters": 3, "eligible_voters": 0,
            "valid_votes": 0, "yes": 0, "no": 0, "support": 0,
            "excluded": {}, "reason": None}
    if code not in ACTS:
        return "unresolved", {**base, "status": "unresolved", "reason": "act_unavailable_or_invalid"}
    if code != target:
        return "not_applicable", {**base, "status": "not_applicable", "reason": "act_not_applicable"}
    excluded, votes = Counter(), Counter()
    for row in rows:
        if row is None:
            excluded["missing_row"] += 1
        elif row.get("code") != code:
            excluded["different_or_invalid_act"] += 1
        else:
            base["eligible_voters"] += 1
            value = row.get(field)
            if value in VALID:
                votes[value] += 1
            elif value is None:
                excluded["missing_value"] += 1
            elif value == "unresolved":
                excluded["upstream_unresolved"] += 1
            elif value in ("NA", "not_applicable"):
                excluded["not_applicable_value_on_applicable_act"] += 1
            else:
                excluded["invalid_value"] += 1
    base.update(yes=votes["yes"], no=votes["no"], valid_votes=sum(votes.values()), excluded=dict(excluded))
    winner, count = votes.most_common(1)[0] if votes else (None, 0)
    if count >= 2:
        tier = "3_of_3" if count == 3 else "2_of_3" if sum(votes.values()) == 3 else "2_of_2"
        return winner, {**base, "status": "resolved", "support": count, "tier": tier}
    reason = "tie" if votes["yes"] == votes["no"] == 1 else "insufficient_valid_votes"
    return "unresolved", {**base, "status": "unresolved", "reason": reason, "tier": "unresolved"}


def aggregate(expected, voters, stage):
    result = {}
    for key, source in sorted(expected.items()):
        rows = [voter.get(key) for voter in voters]
        code, act_support = act_vote(rows, stage)
        row = {name: source[name] for name in ("paper_id", "reviewer_id", "comment_id")}
        row.update(code=code, schema=VERSION, _act_support=act_support)
        row["_attribute_support"] = {}
        for field in TARGETS:
            row[field], row["_attribute_support"][field] = attribute_vote(rows, code, field)
        result[key] = row
    return result


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def ratio(n, denominator):
    return n / denominator if denominator else None


def agreement(labels, kind):
    """Cohen for pairs, Fleiss for equally sized rating vectors; undefined -> null."""
    n = len(labels)
    if not n:
        return {"n": 0, "kappa": None, "agreement": None, "reason": "empty_sample"}
    width = len(labels[0])
    if width < 2 or any(len(row) != width for row in labels):
        raise ValueError("Reliability requires a fixed number >=2 of ratings")
    # Archived statistics are compared exactly. Python 3.12 changed sum() for floats.
    observed = math.fsum(sum(c * (c - 1) for c in Counter(row).values()) / (width * (width - 1))
                         for row in labels) / n
    if kind == "cohen":
        if width != 2:
            raise ValueError("Cohen's kappa requires exactly two ratings")
        a, b = Counter(row[0] for row in labels), Counter(row[1] for row in labels)
        chance = sum(a[value] * b[value] for value in set(a) | set(b)) / n**2
    elif kind == "fleiss":
        totals = Counter(value for row in labels for value in row)
        chance = math.fsum((count / (n * width))**2 for count in totals.values())
    else:
        raise ValueError(kind)
    undefined = abs(1 - chance) < 1e-15
    return {"n": n, "kappa": None if undefined else (observed - chance) / (1 - chance),
            "agreement": observed, "chance_agreement": chance,
            "reason": "constant_marginals" if undefined else None}


def reliability(voters, expected, field, kind):
    target = TARGETS.get(field)
    universe = list(expected)
    complete = [key for key in universe if all(key in v for v in voters)]
    eligible = ([key for key in complete if all(v[key].get("code") == target for v in voters)]
                if target else universe)
    categories = VALID if target else ACTS
    used = [key for key in eligible if all(key in v and v[key].get(field) in categories for v in voters)]
    result = agreement([[v[key][field] for v in voters] for key in used], kind)
    result.update(expected_comments=len(universe), complete_rows=len(complete),
                  act_eligible=len(eligible), coverage_of_eligible=ratio(len(used), len(eligible)),
                  coverage_of_expected=ratio(len(used), len(universe)),
                  conditioning=(f"all {len(voters)} acts = {target}; all values yes/no" if target
                                else f"all {len(voters)} acts valid"), statistic=kind)
    return result


def raw_quality(data, counts, expected):
    keys, universe = set(data), set(expected)
    issues = set(universe - keys)
    issues.update(key for key, count in counts.items() if count > 1 and key in universe)
    fields = {field: Counter() for field in TARGETS}
    invalid_acts, asm_both_no = 0, 0
    for key in universe & keys:
        row = data[key]
        if row.get("code") not in ACTS:
            invalid_acts += 1
            issues.add(key)
        if row.get("code") == "ASM" and row.get("claim_relevant") == row.get("standard_relevant") == "no":
            asm_both_no += 1
            issues.add(key)
        for field, target in TARGETS.items():
            value = row.get(field)
            applicable = row.get("code") == target
            fields[field]["applicable_rows" if applicable else "nonapplicable_rows"] += 1
            problem = None
            if field not in row:
                problem = "missing_field"
            elif value is None:
                problem = "missing_value"
            elif applicable and value == "NA":
                problem = "NA_on_applicable_act"
            elif applicable and value not in VALID:
                problem = "invalid_value_on_applicable_act"
            elif not applicable and value != "NA":
                problem = "non_NA_on_nonapplicable_act"
            if problem:
                fields[field][problem] += 1
                issues.add(key)
    result = {
        "expected": len(universe), "raw_rows": sum(counts.values()), "unique_rows": len(keys),
        "expected_rows_present": len(keys & universe), "expected_rows_missing": len(universe - keys),
        "extra_unique_ids": len(keys - universe),
        "duplicate_rows": sum(count - 1 for count in counts.values()),
        "duplicate_expected_ids": sum(count > 1 and key in universe for key, count in counts.items()),
        "duplicate_extra_ids": sum(count > 1 and key not in universe for key, count in counts.items()),
        "invalid_act_expected_rows": invalid_acts,
        "ASM_both_no_expected_rows": asm_both_no,
        "attribute_issues_after_last_row_resolution": {f: dict(c) for f, c in fields.items()},
        "expected_comments_with_any_raw_issue": len(issues),
    }
    return result, issues


def check_baseline(data, baseline, expected, label):
    absent = set(expected) - set(baseline)
    changed = [key for key in expected if key in baseline and data[key]["code"] != baseline[key].get("code")]
    if absent or changed:
        raise ValueError(f"{label}: baseline act mismatch: {len(absent)} missing, {len(changed)} changed; "
                         f"examples={changed[:5]}")
    return {"expected_comments": len(expected), "unchanged_acts": len(expected), "changed_acts": 0,
            "baseline_extra_ids": len(set(baseline) - set(expected))}


def coverage(data):
    out = {}
    for field, target in TARGETS.items():
        applicable = [row for row in data.values() if row["code"] == target]
        distribution = Counter(row[field] for row in applicable)
        resolved = sum(distribution[value] for value in VALID)
        out[field] = {
            "applicable": len(applicable), "resolved": resolved,
            "coverage": ratio(resolved, len(applicable)), "distribution": dict(distribution),
            "support_tiers": dict(Counter(row["_attribute_support"][field]["tier"] for row in applicable)),
            "unresolved_reasons": dict(Counter(row["_attribute_support"][field]["reason"] for row in applicable
                                               if row[field] == "unresolved")),
        }
    return out


def compare_labels(new, old):
    out, changed_keys = {}, set()
    for field, target in TARGETS.items():
        applicable = [key for key in new if new[key]["code"] == target]
        both = [key for key in applicable if old[key].get(field) in VALID and new[key][field] in VALID]
        changed = [key for key in applicable if old[key].get(field) != new[key][field]]
        changed_keys.update(changed)
        out[field] = {
            "applicable": len(applicable), "both_resolved": len(both),
            "yes_no_flips": sum(old[key][field] != new[key][field] for key in both),
            "resolved_to_unresolved": sum(old[key].get(field) in VALID and new[key][field] == "unresolved" for key in applicable),
            "old_nonbinary_to_resolved": sum(old[key].get(field) not in VALID and new[key][field] in VALID for key in applicable),
            "any_change": len(changed),
        }
    out["comments_with_any_applicable_attribute_change"] = len(changed_keys)
    return out


def corpus_stats(expected, final):
    reviewers, sections = defaultdict(Counter), defaultdict(Counter)
    for key, row in final.items():
        reviewers[(row["paper_id"], row["reviewer_id"])][row["code"]] += 1
        sections[expected[key].get("comment_section", "missing")][row["code"]] += 1
    unresolved = sum(any(row[field] == "unresolved" for field, target in TARGETS.items()
                         if row["code"] == target) for row in final.values())
    return {
        "comments": len(final), "papers": len({key[0] for key in final}), "reviewer_paper_instances": len(reviewers),
        "act_distribution": dict(Counter(row["code"] for row in final.values())),
        "act_consistency": dict(Counter(row["_act_support"]["legacy_consistency"] for row in final.values())),
        "zero_CAL_reviews": sum(counts["CAL"] == 0 for counts in reviewers.values()),
        "sections": {name: {"n": sum(counts.values()), "acts": dict(counts),
                            "CAL_rate": ratio(counts["CAL"], sum(counts.values()))} for name, counts in sections.items()},
        "comments_with_any_applicable_attribute_unresolved": unresolved,
        "nonflag_comments_with_all_attributes_resolved": sum(row["code"] in ("ASM", "CAL") for row in final.values()) - unresolved,
    }


def asm_joint_attributes(data):
    """Audit the guideline's at-least-one-yes condition without changing labels."""
    rows = [row for row in data.values() if row["code"] == "ASM"]
    both_resolved = [row for row in rows if all(row[field] in VALID for field in ("claim_relevant", "standard_relevant"))]
    both_no = sum(row["claim_relevant"] == row["standard_relevant"] == "no" for row in rows)
    return {"ASM_comments": len(rows), "both_attributes_resolved": len(both_resolved),
            "both_no": both_no, "both_no_rate_of_ASM": ratio(both_no, len(rows)),
            "joint_distribution": dict(Counter(f"{row['claim_relevant']}/{row['standard_relevant']}" for row in rows)),
            "note": "The raw guideline requires at least one yes for ASM. Independent attribute aggregation does not impose a post-hoc joint repair; both-no is audited separately from unresolved."}


def matched_sensitivity(models, baselines, expected):
    result = {}
    for a, b in combinations(models, 2):
        if a not in baselines or b not in baselines:
            continue
        result[f"{a}-{b}"] = {}
        for field, target in TARGETS.items():
            keys = [key for key in expected if all(data[m][key].get("code") == target and data[m][key].get(field) in VALID
                    for data in (models, baselines) for m in (a, b))]
            result[f"{a}-{b}"][field] = {
                "old_saved": agreement([[baselines[m][key][field] for m in (a, b)] for key in keys], "cohen"),
                "new_saved": agreement([[models[m][key][field] for m in (a, b)] for key in keys], "cohen"),
            }
    return result


def matched_intra_inter(raw, models, expected):
    """Hold items fixed for each pair's intra- and inter-model comparison."""
    result = {}
    for a, b in combinations(models, 2):
        result[f"{a}-{b}"] = {}
        for field in ("code", *TARGETS):
            target, categories = TARGETS.get(field), VALID if field in TARGETS else ACTS
            all_voters = raw[a] + raw[b] + [models[a], models[b]]
            keys = [key for key in expected if all(key in voter and voter[key].get(field) in categories
                    and (target is None or voter[key].get("code") == target) for voter in all_voters)]
            result[f"{a}-{b}"][field] = {
                "n": len(keys), "coverage_of_expected": ratio(len(keys), len(expected)),
                "conditioning": "all six raw ratings and both model labels valid; all acts applicable for attributes",
                "intra_a": agreement([[v[key][field] for v in raw[a]] for key in keys], "fleiss"),
                "intra_b": agreement([[v[key][field] for v in raw[b]] for key in keys], "fleiss"),
                "inter": agreement([[models[m][key][field] for m in (a, b)] for key in keys], "cohen"),
            }
    return result


def render_report(report):
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"
    lines = ["# ReviewMap aggregation v2", "", f"Condition: `{report['condition']}`.", "",
             "Act ties follow run order, then model order. At both stages an attribute needs at least two matching yes/no votes from voters who selected that act.",
             "Inter-model Cohen κ reads the emitted model labels. Intra-model Fleiss κ uses raw runs and the expected comment universe.",
             "For attributes, all compared acts must match the applicable act and all compared values must be yes/no. Coverage uses the act-eligible denominator; expected-universe coverage is also in summary.json.",
             "Agreement is pairwise observed agreement (mean ordered-pair agreement for Fleiss). κ is null when undefined, including constant marginals.", "",
             "The last row supplies the vote for a duplicate ID. Raw-output counts identify missing, extra and duplicate IDs. The unresolved-attribute counts identify insufficient eligible votes.", "",
             "## Final attribute coverage", "", "| Field | Applicable | Yes | No | Unresolved | Resolved coverage |", "|---|---:|---:|---:|---:|---:|"]
    for field, item in report["final_attribute_coverage"].items():
        d = item["distribution"]
        cov = "—" if item["coverage"] is None else f"{item['coverage']:.2%}"
        lines.append(f"| {field} | {item['applicable']} | {d.get('yes', 0)} | {d.get('no', 0)} | {d.get('unresolved', 0)} | {cov} |")
    for title, group in (("Intra-model reliability", report["intra"]), ("Inter-model reliability", report["inter"])):
        lines.extend(["", f"## {title}", "", "| Model(s) | Field | κ | n | Act-eligible | Coverage | Agreement |", "|---|---|---:|---:|---:|---:|---:|"])
        for name, fields in group.items():
            for field, item in fields.items():
                cov = "—" if item["coverage_of_eligible"] is None else f"{item['coverage_of_eligible']:.2%}"
                lines.append(f"| {name} | {field} | {fmt(item['kappa'])} | {item['n']} | {item['act_eligible']} | {cov} | {fmt(item['agreement'])} |")
    lines.extend(["", "See summary.json for raw-output issues, act statistics, support tiers, baseline comparisons, and matched-item sensitivity.", ""])
    return "\n".join(lines)


def panel_input_provenance(config, expected, root):
    """Compare recorded prompt identities wherever a run provides them."""
    expected_counts = Counter(paper for paper, _ in expected)
    hashes, headers, sidecars = {}, set(), []
    covered, missing = 0, 0
    segment_hashes = {}
    confirmed_runs = 0
    run_files = {}

    def verify_segments(state, paper_ids, path):
        if "segment_inventory_sha256" not in state:
            return False
        scope = frozenset(paper_ids)
        if scope not in segment_hashes:
            rows = (row for row in expected.values() if row["paper_id"] in scope)
            segment_hashes[scope] = segment_inventory_sha256(rows)
        if state["segment_inventory_sha256"] != segment_hashes[scope]:
            raise ValueError(f"{path}: segment inventory differs from selected comment IDs, text or sections")
        return True

    def read(path):
        sidecars.append(path)
        return json.loads(path.read_bytes())

    def record_headers(value, path):
        if value is not None:
            if value not in ("include", "remove"):
                raise ValueError(f"{path}: unknown header condition {value!r}")
            headers.add(value)
            if len(headers) > 1:
                raise ValueError(f"{path}: panel inputs mix include/remove header conditions")

    def record(records, path, hash_field="prompt_sha256"):
        if not isinstance(records, list) or not records:
            raise ValueError(f"{path}: expected a nonempty paper inventory")
        paper_ids = set()
        for row in records:
            if not isinstance(row, dict) or row.get("valid", True) is not True:
                raise ValueError(f"{path}: invalid per-paper provenance")
            paper = row.get("paper_id")
            count = row.get("num_comments", row.get("expected_comments"))
            value = row.get(hash_field)
            if not isinstance(paper, str) or paper not in expected_counts or paper in paper_ids:
                raise ValueError(f"{path}: unknown or repeated paper {paper!r}")
            if type(count) is not int or count != expected_counts[paper]:
                raise ValueError(f"{path}: prompt comment count for {paper!r} differs from the expected corpus")
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError(f"{path}: invalid prompt SHA-256 for {paper!r}")
            if hashes.setdefault(paper, value) != value:
                raise ValueError(f"{path}: prompt SHA-256 differs for {paper!r}; panel votes require the same prompts")
            paper_ids.add(paper)
        return paper_ids

    for model in config["models"]:
        for number in (1, 2, 3):
            run_papers = set()
            complete = True
            for folder in model["dirs"]:
                directory = root / folder / f"run_{number}"
                codings = directory / "all_codings.jsonl"
                # File identity also catches symlinks and hard links. Independent runs can agree byte for byte.
                stat = codings.stat()
                identity = (stat.st_dev, stat.st_ino) if stat.st_ino else codings.resolve()
                if identity in run_files:
                    raise ValueError(f"Duplicate run file: {codings} is already used as {run_files[identity]}")
                run_files[identity] = codings
                corpus, single = directory / "corpus_run.json", directory / "run.json"
                packet = directory / "packet_manifest.json"
                path = next((p for p in (corpus, single, packet) if p.is_file()), None)
                if path is None:
                    missing += 1
                    complete = False
                    continue
                state = read(path)
                if not isinstance(state, dict) or state.get("valid", True) is not True:
                    raise ValueError(f"{path}: expected a valid run record")
                if "codings_sha256" in state and file_sha256(codings) != state["codings_sha256"]:
                    raise ValueError(f"{codings}: saved labels differ from the run record")
                settings = state.get("condition", {})
                if not isinstance(settings, dict):
                    raise ValueError(f"{path}: expected run settings")
                record_headers(settings.get("headers", state.get("headers")), path)
                paper_ids = record([state] if path == single else state.get("papers"), path)
                confirmed_runs += verify_segments(state, paper_ids, path)
                if path == corpus and packet.is_file():
                    raw = packet.read_bytes()
                    if state.get("packet_manifest_sha256") != hashlib.sha256(raw).hexdigest():
                        raise ValueError(f"{packet}: packet manifest differs from the saved chat run")
                    sidecars.append(packet)
                    packet_state = json.loads(raw)
                    if not isinstance(packet_state, dict) or record(packet_state.get("papers"), packet) != paper_ids:
                        raise ValueError(f"{packet}: packet paper inventory differs from the saved chat run")
                    verify_segments(packet_state, paper_ids, packet)
                if run_papers & paper_ids:
                    raise ValueError(f"{path}: repeated papers across partitions of the same run")
                run_papers.update(paper_ids)
                covered += 1
            if complete and run_papers != expected_counts.keys():
                raise ValueError(f"{model['name']} run_{number}: prompt inventory differs from the expected corpus")
    if not covered:
        return None, []

    # The prompt builder saves the input inventory next to its segmented comments.
    # Match the selected input condition even if all nine runs share the wrong prompt.
    for filename in config["comments"]:
        comments = root / filename
        path, settings = comments.parent / "manifest.json", comments.parent / "run_settings.json"
        if comments.name != "segmented_comments.jsonl" or not (path.is_file() and settings.is_file()):
            continue
        run_settings = read(settings)
        if not isinstance(run_settings, dict):
            raise ValueError(f"{settings}: expected a prompt settings object")
        record_headers(run_settings.get("headers"), settings)
        entries = read(path)
        ids = record(entries, path, "sha256")
        verify_segments(run_settings, ids, settings)
        prompt_files = {p.name: p for p in comments.parent.glob("paper_*.json")}
        for entry in entries:
            prompt = prompt_files.get(f"paper_{entry['paper_id']}.json")
            if prompt is not None and hashlib.sha256(prompt.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"{prompt}: prepared prompt content differs from its manifest")
    payload = json.dumps(hashes, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    proof = {"status": "partial" if missing else "complete", "run_inputs_with_records": covered,
            "run_inputs_without_records": missing, "papers_with_prompt_hash": len(hashes),
            "expected_papers": len(expected_counts), "headers": next(iter(headers), None),
            "prompt_inventory_sha256": hashlib.sha256(payload).hexdigest(),
            "run_inputs_with_verified_segments": confirmed_runs}
    if not missing and confirmed_runs == covered:
        proof["segment_inventory_sha256"] = segment_inventory_sha256(expected.values())
    return proof, sidecars


def run(config, output, root=ROOT):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists; choose a new version directory: {output}")
    specifications = config["models"]
    names = [item["name"] for item in specifications]
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("Exactly three distinct ordered models are required")
    if any(not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name or name in {".", ".."}
           for name in names):
        raise ValueError("Use a filename-safe alias for each panel member (e.g. qwen or gemma)")
    inputs = []
    def load(paths):
        resolved = [root / path for path in paths]
        inputs.extend(resolved)
        return read_rows(resolved)
    expected, expected_counts = load(config["comments"])
    if not expected or any(count > 1 for count in expected_counts.values()):
        raise ValueError("Expected comment universe must be nonempty and unique")
    provenance, sidecars = panel_input_provenance(config, expected, root)
    inputs.extend(sidecars)
    raw, models, baselines, raw_audit, preservation = {}, {}, {}, {}, {}
    for spec in specifications:
        name = spec["name"]
        raw[name], audits, issue_union = [], {}, set()
        for number in (1, 2, 3):
            data, counts = load([str(Path(directory) / f"run_{number}" / "all_codings.jsonl") for directory in spec["dirs"]])
            audit, issues = raw_quality(data, counts, expected)
            raw[name].append(data)
            audits[f"run_{number}"] = audit
            issue_union.update(issues)
        raw_audit[name] = {"runs": audits, "unique_expected_comments_with_any_raw_issue_across_runs": len(issue_union)}
        models[name] = aggregate(expected, raw[name], "runs")
        if spec.get("baseline"):
            baselines[name], _ = load(spec["baseline"])
            preservation[name] = check_baseline(models[name], baselines[name], expected, name)
    final = aggregate(expected, list(models.values()), "models")
    old_final = None
    if config.get("baseline_final"):
        old_final, _ = load(config["baseline_final"])
        preservation["final"] = check_baseline(final, old_final, expected, "final")
    # All baseline checks finish before any output is created.
    output.mkdir(parents=True)
    (output / "models").mkdir()
    for name, rows in models.items():
        write_jsonl(output / "models" / f"{name}.jsonl", rows.values())
    write_jsonl(output / "final_consensus.jsonl", final.values())
    # Analysis consumes the exact serialized labels; it does not re-vote fields.
    models = {name: read_rows([output / "models" / f"{name}.jsonl"])[0] for name in names}
    final = read_rows([output / "final_consensus.jsonl"])[0]
    fields = ("code", *TARGETS)
    report = {
        "schema": VERSION, "condition": config["condition"], "model_order": names,
        "rules": {"runs": 3, "models": 3, "minimum_attribute_support": 2,
                  "act_run_ties": "first available run", "act_model_ties": "ordered model list",
                  "act_model_missing_invalid": "excluded from act voting; all missing retains code=null with zero support",
                  "duplicates": "last row wins in listed file order; matches historical loaders",
                  "universe": "input segmented comment IDs; exclude extra generated IDs, retain missing expected IDs",
                  "attribute_states": ["yes", "no", "unresolved", "not_applicable"]},
        "act_preservation": preservation, "corpus": corpus_stats(expected, final),
        "raw_output_quality": raw_audit,
        "model_attribute_coverage": {name: coverage(rows) for name, rows in models.items()},
        "ASM_joint_attribute_audit": {**{name: asm_joint_attributes(rows) for name, rows in models.items()},
                                      "final": asm_joint_attributes(final)},
        "final_attribute_coverage": coverage(final),
        "intra": {name: {field: reliability(runs, expected, field, "fleiss") for field in fields} for name, runs in raw.items()},
        "inter": {f"{a}-{b}": {field: reliability([models[a], models[b]], expected, field, "cohen") for field in fields}
                  for a, b in combinations(names, 2)},
        "inter_three_model_fleiss": {field: reliability(list(models.values()), expected, field, "fleiss") for field in fields},
        "matched_old_new_sensitivity": matched_sensitivity(models, baselines, expected),
        "matched_intra_inter_sensitivity": matched_intra_inter(raw, models, expected),
        "label_changes": {name: compare_labels(models[name], baseline) for name, baseline in baselines.items()},
    }
    report["mean_inter_kappa"] = {field: statistics.mean(valid) if (valid := [pair[field]["kappa"] for pair in report["inter"].values() if pair[field]["kappa"] is not None]) else None for field in fields}
    if old_final is not None:
        report["label_changes"]["final"] = compare_labels(final, old_final)
        changed_rows = []
        for key, row in final.items():
            changes = {field: {"old": old_final[key].get(field), "new": row[field]}
                       for field, target in TARGETS.items() if row["code"] == target and old_final[key].get(field) != row[field]}
            if changes:
                changed_rows.append({"paper_id": row["paper_id"], "reviewer_id": row["reviewer_id"], "comment_id": row["comment_id"], "code": row["code"], "changes": changes})
        write_jsonl(output / "changed_final_attributes.jsonl", changed_rows)
    manifest = {
        "schema": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": [{"path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in dict.fromkeys(inputs)],
    }
    if provenance is not None:
        manifest["prompt_provenance"] = report["prompt_provenance"] = provenance
        if "segment_inventory_sha256" in provenance:
            manifest["segment_inventory_sha256"] = provenance["segment_inventory_sha256"]
            manifest["segment_inventory_papers"] = sorted({paper for paper, _ in expected})
    for filename, obj in (("summary.json", report), ("manifest.json", manifest)):
        (output / filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(render_report(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--config", type=Path)
    inputs.add_argument("--comments", type=Path, help="Prepared corpus segmented_comments.jsonl for a fresh panel")
    parser.add_argument("--model", nargs=2, action="append", metavar=("ALIAS", "DIR"),
                        help="Model alias and directory containing run_1, run_2, run_3; repeat three times in tie order")
    parser.add_argument("--condition", help="Name of the fresh panel condition")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.comments:
        if not args.model or len(args.model) != 3:
            parser.error("--comments requires three --model ALIAS DIR arguments")
        config = dict(condition=args.condition or "new-panel", comments=[str(args.comments.resolve())],
                      models=[dict(name=name, dirs=[str(Path(folder).resolve())]) for name, folder in args.model])
    else:
        if args.model or args.condition:
            parser.error("--model and --condition require --comments")
        config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else default_config()
    try:
        report = run(config, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"output": str(args.output), "corpus": report["corpus"],
                      "mean_inter_kappa": report["mean_inter_kappa"],
                      "act_preservation": report["act_preservation"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
