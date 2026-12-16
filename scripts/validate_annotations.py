#!/usr/bin/env python3
"""Prepare blind Level-1 rating sheets and compare saved annotations on stable comment IDs."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .aggregate_v2 import agreement, ratio, write_jsonl
    from .analysis.dev_validation import CATS, majority
    from .build_prompts import make_unique_id, reviewer_short
    from .chat_annotation import unique_object
    from .corpus_adapter import segment_inventory_sha256
else:
    from aggregate_v2 import agreement, ratio, write_jsonl
    from analysis.dev_validation import CATS, majority
    from build_prompts import make_unique_id, reviewer_short
    from chat_annotation import unique_object
    from corpus_adapter import segment_inventory_sha256


KEY = ("paper_id", "reviewer_id", "comment_id")
CONTEXT = ("comment_section", "comment_text")
RATER_PREFIX = "rater:"


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty identifier, got {value!r}")
    return value


def comment_key(row):
    paper = identifier(row.get("paper_id"))
    if "comment_uid" not in row or "reviewer_id" in row or "comment_id" in row:
        reviewer, comment = (identifier(row.get(field)) for field in KEY[1:])
        if "comment_uid" in row and row["comment_uid"] != make_unique_id(reviewer, comment):
            raise ValueError(f"comment_uid disagrees with {(paper, reviewer, comment)!r}")
        return paper, identifier(reviewer_short(reviewer)), comment
    # Archived dev rows and human CSV sheets use <short reviewer>_<local ID>.
    uid = identifier(row["comment_uid"])
    reviewer, _, comment = uid.rpartition("_")
    return paper, identifier(reviewer), identifier(comment)


def input_rows(stream, path):
    suffix = path.suffix.lower()
    if suffix in (".tsv", ".csv"):
        reader = csv.DictReader(stream, dialect="excel-tab" if suffix == ".tsv" else "excel", strict=True)
        header = reader.fieldnames
        if not header or len(set(header)) != len(header) or "" in header:
            raise ValueError(f"{path}: expected unique, nonempty column names")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: wrong number of cells")
            if suffix == ".csv" and "reviewer_id" not in row and "comment_uid" not in row and "comment_id" in row:
                row["comment_uid"] = row.pop("comment_id")
            yield reader.line_num, row
    elif suffix == ".jsonl":
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield number, json.loads(line, object_pairs_hook=unique_object)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
    else:
        raise ValueError(f"{path}: expected .tsv, .csv or .jsonl")


def hashed_lines(stream, digest):
    # newline="" preserves line terminators. Include the optional UTF-8 BOM in the hash only.
    for number, line in enumerate(stream):
        digest.update(line.encode("utf-8"))
        yield line if number else line.removeprefix("\ufeff")


SIDECARS = {
    "all_codings.jsonl": ("corpus_run", "run"),
    "partial_codings.jsonl": ("corpus_run",),
    "final_consensus.jsonl": ("manifest",),
    "segmented_comments.jsonl": ("run_settings",),
}


def fingerprint_scope(state, name, keys):
    # A partial batch still declares every expected paper, including failed papers.
    paper_counts = Counter(key[0] for key in keys)
    if name == "corpus_run":
        papers = state.get("papers")
    elif name == "run":
        papers = [state]
    else:
        if name == "manifest" and "segment_inventory_papers" in state:
            if sorted(paper_counts) != state["segment_inventory_papers"]:
                raise ValueError("Panel coding file does not cover the paper IDs in its inventory manifest")
        return paper_counts  # The panel and prepared inventory include every comment.
    if not papers:
        return paper_counts
    counts = {}
    for paper in papers:
        if not isinstance(paper, dict):
            raise ValueError("Invalid paper entry in run inventory")
        pid = identifier(paper.get("paper_id"))
        count = paper.get("num_comments", paper.get("expected_comments"))
        if pid in counts or type(count) is not int or count < 1:
            raise ValueError(f"Invalid expected comment count or repeated paper {pid!r} in run inventory")
        counts[pid] = count
    if any(n > counts.get(pid, 0) for pid, n in paper_counts.items()):
        raise ValueError("Coding rows exceed the paper scope declared by the run inventory")
    return counts


def describe_input(path, digest, keys, claims):
    result = {"sha256": digest}
    for name in SIDECARS.get(path.name, ()):
        sidecar = path.with_name(name + ".json")
        if not sidecar.is_file():
            continue
        payload = sidecar.read_bytes()
        state = json.loads(payload, object_pairs_hook=unique_object)
        if not isinstance(state, dict):
            raise ValueError(f"{sidecar}: expected an object")
        description = {"path": str(sidecar), "sha256": sha256(payload).hexdigest()}
        if name in ("run", "corpus_run"):
            condition = state.get("condition", {})
            if not isinstance(condition, dict):
                raise ValueError(f"{sidecar}: expected optional condition settings to be an object")
            for field in ("mode", "model", "model_revision", "headers"):
                value = condition.get(field, state.get(field))
                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError(f"{sidecar}: expected text for {field}")
                    description[field] = value
        if (path.name == "all_codings.jsonl" and "codings_sha256" in state
                and state["codings_sha256"] != digest):
            raise ValueError(f"{sidecar}: saved coding file checksum differs from {path}")
        if "segment_inventory_sha256" in state:
            fingerprint = state["segment_inventory_sha256"]
            if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-fA-F]{64}", fingerprint):
                raise ValueError(f"{sidecar}: invalid segment_inventory_sha256")
            fingerprint = fingerprint.lower()
            description["segment_inventory_sha256"] = fingerprint
            scope = tuple(sorted(fingerprint_scope(state, name, keys).items()))
            claims.append((path, sidecar, fingerprint, scope))
        result[name] = description
    return result


def read_index(path, files=None, claims=None):
    index = {}
    digest = sha256()
    with path.open(encoding="utf-8", newline="") as stream:
        for number, row in input_rows(hashed_lines(stream, digest), path):
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a row object")
            try:
                key = comment_key(row)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if key in index:
                raise ValueError(f"{path}:{number}: duplicate comment {key!r}")
            index[key] = row
    if files is not None:
        files[str(path)] = describe_input(path, digest.hexdigest(), index, claims)
    return index


def indexed_rows(paths, loaded=None):
    index = {}
    for path in paths:
        rows = loaded[path] if loaded is not None else read_index(path)
        repeated = index.keys() & rows.keys()
        if repeated:
            raise ValueError(f"{path}: duplicate comment {min(repeated)!r}")
        index.update(rows)
    return index


def rows_by_paper(rows):
    grouped = defaultdict(dict)
    for key, row in rows.items():
        grouped[key[0]][key] = row
    return grouped


def contextual_fingerprint(by_paper, scope, source_inventory=False):
    """A digest is comparable only if its entire declared paper set is represented."""
    if not scope or any(len(by_paper.get(pid, {})) != n for pid, n in scope):
        return None, "incomplete scope"
    records = []
    for pid, _ in scope:
        for (paper, reviewer, comment), row in by_paper[pid].items():
            text = row.get("comment_text")
            section = row.get("comment_section", "" if source_inventory else None)
            if not isinstance(text, str) or not text.strip() or not isinstance(section, str):
                return None, "comment text or section unavailable"
            records.append(dict(paper_id=paper, reviewer_id="Reviewer_" + reviewer, comment_id=comment,
                                comment_text=text, comment_section=section))
    return segment_inventory_sha256(records), "matched"


def verify_segments(loaded, claims, inventory, comments):
    """Check contextual fields at shared keys and compare available full-scope fingerprints."""
    context = defaultdict(dict)
    occurrences = Counter()
    for path, rows in loaded.items():
        for key, row in rows.items():
            for field in CONTEXT:
                if row.get(field) is None:
                    continue
                prior = context[key]
                if field in prior and prior[field] != row[field]:
                    raise ValueError(f"{path}: {field} differs for comment {key!r}. Use the same frozen segments.")
                prior[field] = row[field]
                occurrences[key, field] += 1
    checked_fields = {
        str(path): {field: sum(row.get(field) is not None and occurrences[key, field] > 1
                               for key, row in rows.items()) for field in CONTEXT}
        for path, rows in loaded.items()
    }

    # An explicitly selected subset may omit whole papers or comments. Only hash
    # a declared scope if every expected row and the necessary content is present.
    inventory_by_paper = rows_by_paper(inventory) if inventory is not None else None
    context_by_paper = rows_by_paper(context)
    grouped = defaultdict(list)
    for path, sidecar, digest, scope in claims:
        grouped[scope].append((path, sidecar, digest))
    checks = []
    verified = {p for p, fields in checked_fields.items() if any(fields.values())}
    for scope, sources in grouped.items():
        digests = {digest for _, _, digest in sources}
        if len(digests) != 1:
            raise ValueError("Segment inventory fingerprints differ for the same paper scope: "
                             f"{', '.join(str(sidecar) for _, sidecar, _ in sources)}. Use the same frozen segments.")
        digest = sources[0][2]
        actual = comments_check = None
        compared_with = "supplied comment inventory"
        if inventory_by_paper is not None:
            actual, comments_check = contextual_fingerprint(inventory_by_paper, scope, source_inventory=True)
        status = comments_check
        if actual is None:
            # Thin or partial --comments may still be complemented by a complete
            # human template carrying the original wording and sections.
            compared_with = "supplied row context"
            actual, status = contextual_fingerprint(context_by_paper, scope)
        if actual is not None and actual != digest:
            raise ValueError(f"Segment inventory fingerprint differs from {sources[0][1]}. "
                             "Use the same frozen comment text, section names and IDs.")
        paths = {str(path) for path, _, _ in sources}
        if len(paths) > 1:
            verified.update(paths)
        if actual is not None:
            papers = dict(scope)
            contributing = {str(path) for path, rows in loaded.items()
                            if (compared_with != "supplied comment inventory" or path in comments) and any(
                                key[0] in papers and row.get("comment_text") for key, row in rows.items())}
            if len(paths | contributing) > 1:
                verified.update(paths | contributing)
        checks.append({"segment_inventory_sha256": digest, "expected_papers": len(scope),
                       "expected_comments": sum(n for _, n in scope),
                       "sidecars": [str(sidecar) for _, sidecar, _ in sources],
                       "compared_with": compared_with if actual is not None else None,
                       "row_check": status, "supplied_comments_check": comments_check})
    return {"matching_row_fields_between_files": checked_fields, "inventory_fingerprints": checks,
            "inputs_matched_by_id_only": sorted(set(checked_fields) - verified)}


def write_template(paths, raters, output):
    if len(set(map(identifier, raters))) != len(raters) or not raters:
        raise ValueError("Supply at least one rater and give each a unique name")
    rows = []
    for key, comment in indexed_rows(paths).items():
        row = dict(zip(KEY, key))
        row["reviewer_id"] = comment.get("reviewer_id", "Reviewer_" + key[1])
        if not isinstance(comment.get("comment_text"), str) or not comment["comment_text"].strip():
            raise ValueError(f"{key!r}: expected comment_text")
        row.update(comment_section=comment.get("comment_section", ""), comment_text=comment["comment_text"])
        rows.append(row)
    if not rows:
        raise ValueError("No source comments")
    if output.suffix.lower() not in (".tsv", ".jsonl"):
        raise ValueError("Use a .tsv or .jsonl template filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".tsv":
        columns = [*KEY, *CONTEXT, *(RATER_PREFIX + name for name in raters)]
        with output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, dialect="excel-tab")
            writer.writeheader()
            writer.writerows(rows)
    else:
        write_jsonl(output, (dict(row, human_labels=dict.fromkeys(raters)) for row in rows))


def act(value, key):
    if value is None or value == "":
        return None
    if value not in CATS:
        raise ValueError(f"{key!r}: invalid Level-1 act {value!r}; expected ASM, CAL or FLAG")
    return value


def code(row, key, saved_panel=None):
    if saved_panel is None:
        if "code" not in row:
            raise ValueError(f"{key!r}: expected a code field")
        return act(row["code"], key)
    panels = row.get("saved_panels")
    if not isinstance(panels, dict) or saved_panel not in panels:
        raise ValueError(f"{key!r}: no saved panel named {saved_panel!r}")
    return act(panels[saved_panel], key)


def human_votes(row, key):
    columns = {name[len(RATER_PREFIX):]: value for name, value in row.items() if name.startswith(RATER_PREFIX)}
    if "human_labels" in row and columns:
        raise ValueError(f"{key!r}: found both human_labels and rater columns")
    if "human_labels" not in row and not columns:
        return None
    votes = row.get("human_labels", columns)
    if not isinstance(votes, dict) or not votes:
        raise ValueError(f"{key!r}: expected a nonempty human_labels object or rater columns")
    return {identifier(name): act(value, key) for name, value in votes.items()}


def load_reference(paths, loaded):
    """Distinct raters may submit separate sheets covering the same comment keys."""
    saved, ballots, raters = {}, {}, set()
    for path in paths:
        rows = loaded[path]
        if not rows:
            raise ValueError(f"{path}: empty reference file")
        for key, row in rows.items():
            votes = human_votes(row, key)
            if votes is None:
                if key in saved:
                    raise ValueError(f"{path}: duplicate reference code for {key!r}")
                saved[key] = code(row, key)
            else:
                if "code" in row:
                    raise ValueError(f"{path}: both human labels and a reference code for {key!r}")
                previous = ballots.setdefault(key, {})
                repeated = previous.keys() & votes.keys()
                if repeated:
                    raise ValueError(f"{path}: duplicate rater(s) {sorted(repeated)} for {key!r}")
                previous.update(votes)
                raters.update(votes)
    if saved and ballots:
        raise ValueError("Reference mixes human ballots and saved code rows")
    if not ballots:
        return saved, {"kind": "saved_codes"}, []

    reference, incomplete, complete_ballots = {}, [], []
    ties = 0
    support = Counter()
    for key, votes in ballots.items():
        available = [value for value in votes.values() if value is not None]
        support[len(available)] += 1
        if len(available) != len(raters):
            incomplete.append(key)
        else:
            complete_ballots.append(available)
        counts = Counter(available)
        if counts:
            ties += sum(count == max(counts.values()) for count in counts.values()) > 1
        reference[key] = majority(available, CATS) if available else None
    details = {"kind": "human_mode", "scope": "all supplied reference items", "raters": sorted(raters), "tie_priority": CATS,
               "tied_modes": ties, "items_by_number_of_ratings": dict(sorted(support.items()))}
    if len(raters) >= 2:
        details["fleiss_complete_roster"] = agreement(complete_ballots, "fleiss")
    return reference, details, sorted(incomplete)


def comparison(pairs):
    stats = agreement(pairs, "cohen")
    confusion = {a: dict.fromkeys(CATS, 0) for a in CATS}
    for ref, pred in pairs:
        confusion[ref][pred] += 1
    ref_counts = {label: sum(row.values()) for label, row in confusion.items()}
    pred_counts = {label: sum(row[label] for row in confusion.values()) for label in CATS}
    tp = confusion["CAL"]["CAL"]
    matches = sum(confusion[c][c] for c in CATS)
    return {"n": len(pairs), "matches": matches, "changes": len(pairs) - matches,
            "change_fraction": ratio(len(pairs) - matches, len(pairs)),
            "cohen_kappa": stats["kappa"], "kappa_undefined_reason": stats["reason"],
            "raw_agreement": stats["agreement"], "chance_agreement": stats.get("chance_agreement"),
            "confusion_rows_reference_columns_prediction": confusion,
            "reference_distribution": ref_counts, "prediction_distribution": pred_counts,
            "cal": {"true_positives": tp, "false_positives": pred_counts["CAL"] - tp,
                    "false_negatives": ref_counts["CAL"] - tp, "precision": ratio(tp, pred_counts["CAL"]),
                    "recall": ratio(tp, ref_counts["CAL"])}}


def count_and_share(count, total):
    return {"count": count, "share": ratio(count, total)}


def source_descriptions(inventory, pairs, incomplete_ratings):
    """Describe matched comments and jointly complete reviews against the source inventory."""
    sections = defaultdict(list)
    review_cal = defaultdict(set)
    excluded = set()
    incomplete = set(incomplete_ratings)
    for key, row in inventory.items():
        section = row.get("comment_section")
        if section is not None and not isinstance(section, str):
            raise ValueError(f"{key!r}: comment_section must be a string or null")
        group = sections[section if section and section.strip() else None]
        review = key[:2]
        has_cal = review_cal[review]
        if key not in pairs or key in incomplete:
            excluded.add(review)
        if key in pairs:
            reference, prediction = pairs[key]
            group.append((reference, prediction))
            if reference == "CAL":
                has_cal.add("reference")
            if prediction == "CAL":
                has_cal.add("prediction")

    def section_summary(group):
        n = len(group)
        return {"matched_comments": n,
                "reference_cal": count_and_share(sum(ref == "CAL" for ref, _ in group), n),
                "prediction_cal": count_and_share(sum(pred == "CAL" for _, pred in group), n)}

    unspecified = section_summary(sections.pop(None, []))
    complete = review_cal.keys() - excluded
    review_summary = {
        "scope": "A review is a (paper, reviewer) pair in the supplied inventory. Both sides must label "
                 "every inventory comment in the review, with a complete roster for human ballots. "
                 "Shares use the jointly complete reviews as their denominator.",
        "inventory_reviews": len(review_cal), "complete_reviews": len(complete),
        "excluded_incomplete_reviews": len(excluded)}
    for side in ("reference", "prediction"):
        review_summary[side] = count_and_share(sum(side not in review_cal[r] for r in complete), len(complete))
    return {"by_section": {
                "scope": "Shares use the comments with paired Level-1 labels in each source section. "
                         "Under partial coverage, an available human mode can include an incomplete ballot.",
                "sections": {name: section_summary(group) for name, group in sorted(sections.items())},
                "unspecified": unspecified},
            "review_zero_cal": review_summary}


def compare(reference_paths, prediction_paths, comments=None, *, allow_partial=False, saved_panel=None):
    files, claims = {}, []
    paths = dict.fromkeys([*reference_paths, *prediction_paths, *(comments or [])])
    loaded = {p: read_index(p, files, claims) for p in paths}
    references, reference_info, incomplete = load_reference(reference_paths, loaded)
    predictions = {key: code(row, key, saved_panel) for key, row in indexed_rows(prediction_paths, loaded).items()}
    inventory = indexed_rows(comments, loaded) if comments else None
    verification = verify_segments(loaded, claims, inventory, comments)
    expected = set(inventory) if inventory is not None else set(references)
    if not expected:
        raise ValueError("Empty expected comment inventory")
    issues = {
        "missing_reference_keys": sorted(expected - references.keys()),
        "missing_prediction_keys": sorted(expected - predictions.keys()),
        "extra_reference_keys": sorted(references.keys() - expected),
        "extra_prediction_keys": sorted(predictions.keys() - expected),
        "unrated_reference_keys": sorted(k for k in expected & references.keys() if references[k] is None),
        "unrated_prediction_keys": sorted(k for k in expected & predictions.keys() if predictions[k] is None),
        "incomplete_rater_keys": sorted(expected.intersection(incomplete)),
    }
    if not allow_partial and any(issues.values()):
        summary = ", ".join(f"{name}={len(keys)} (e.g. {keys[0]!r})" for name, keys in issues.items() if keys)
        raise ValueError(f"Incomplete coverage: {summary}. Use --allow-partial to score available pairs.")
    pairs = {k: (references[k], predictions[k]) for k in sorted(expected)
             if references.get(k) is not None and predictions.get(k) is not None}
    metrics = comparison(list(pairs.values()))
    if inventory is not None:
        metrics.update(source_descriptions(inventory, pairs, incomplete))
    return {"level": 1, "labels": CATS, "key_fields": KEY,
            "reviewer_id_normalization": "One optional Reviewer_ prefix is removed from explicit reviewer_id fields.",
            "inputs": {"reference": list(map(str, reference_paths)), "predictions": list(map(str, prediction_paths)),
                       "comments": list(map(str, comments or [])), "saved_panel": saved_panel, "files": files,
                       "segment_verification": verification},
            "reference": reference_info,
            "coverage": {"inventory": "comments" if comments else "reference", "allow_partial": allow_partial,
                         "expected_items": len(expected), "reference_rows": len(references),
                         "prediction_rows": len(predictions), "scored_items": len(pairs),
                         "scored_fraction": ratio(len(pairs), len(expected)), **issues},
            "comparison": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="Create a fillable TSV or JSONL sheet from segmented comments")
    template.add_argument("--comments", type=Path, nargs="+", required=True)
    template.add_argument("--raters", nargs="+", default=["rater1"], help="Distinct names for editable label fields")
    template.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("compare", help="Score a run, model or panel against human ratings or saved codes")
    score.add_argument("--reference", type=Path, nargs="+", required=True,
                       help="Named rater sheets, a dev matrix, or code files (including a reader's filled paper CSVs)")
    score.add_argument("--predictions", type=Path, nargs="+", required=True,
                       help="Native code JSONL/TSV files from one condition, or an archived dev matrix")
    score.add_argument("--saved-panel", help="Read predictions from this named entry in the dev matrix's saved_panels")
    score.add_argument("--comments", type=Path, nargs="+", help="Expected segment inventory (default: reference keys)")
    score.add_argument("--allow-partial", action="store_true",
                       help="Use available rater votes and score labelled pairs within the inventory; report exclusions")
    score.add_argument("--output", type=Path, required=True, help="New JSON report file")
    args = parser.parse_args()
    try:
        if args.command == "template":
            write_template(args.comments, args.raters, args.output)
        else:
            report = compare(args.reference, args.predictions, args.comments,
                             allow_partial=args.allow_partial, saved_panel=args.saved_panel)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
