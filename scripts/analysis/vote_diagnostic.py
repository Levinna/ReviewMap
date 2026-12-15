#!/usr/bin/env python3
"""Reproduce the descriptive dev split using an existing validation bundle.

No model inference is performed. Human modes are comparison references, not gold.
Run with --validation-dir pointing to Data/dev/validation in the release bundle.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def mode(values, order):
    counts = Counter(value for value in values if value is not None)
    if not counts:
        raise ValueError("No observed label")
    return max((value for value in order if value in counts), key=counts.get)


def compute(validation):
    labels = validation / "labels.jsonl"
    protocol_path = validation / "protocol.json"
    rows = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    panels = protocol["aggregation"]["panel_votes"]
    result = {
        "description": "Post-hoc descriptive dev comparison against the five-human mode.",
        "n": len(rows),
        "papers": len({row["paper_id"] for row in rows}),
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [labels, protocol_path]},
        "results": {},
    }
    for panel, members in panels.items():
        subsets = {name: {"n": 0, "matches": 0, "three_way_ties": 0,
                          "human_contested": 0, "reference_counts": {}}
                   for name in ["unanimous", "nonunanimous"]}
        for row in rows:
            # Reconstruct each historical run vote and panel vote before using it.
            for model in members:
                runs = row["model_runs"][model]
                assert mode(runs, runs) == row["saved_model_votes"][model]
            votes = [row["saved_model_votes"][model] for model in members]
            prediction = mode(votes, votes)
            assert prediction == row["saved_panels"][panel]
            humans = list(row["human_labels"].values())
            assert len(humans) == 5
            reference = mode(humans, ["ASM", "CAL", "FLAG"])
            subset = subsets["unanimous" if len(set(votes)) == 1 else "nonunanimous"]
            subset["n"] += 1
            subset["matches"] += prediction == reference
            subset["three_way_ties"] += len(set(votes)) == 3
            subset["human_contested"] += len(set(humans)) > 1
            subset["reference_counts"][reference] = subset["reference_counts"].get(reference, 0) + 1
        for subset in subsets.values():
            subset["mismatches"] = subset["n"] - subset["matches"]
            subset["agreement_percent"] = 100 * subset["matches"] / subset["n"]
        assert sum(s["n"] for s in subsets.values()) == len(rows)
        result["results"][panel] = subsets
    return result


def render(result):
    lines = [r"\begin{table}[t]", r"\centering\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrr}",
             r"\toprule", r"Model votes & $n$ & Matches & Agreement (\%) \\", r"\midrule"]
    for panel, subsets in result["results"].items():
        lines.append(r"\multicolumn{4}{l}{\emph{" + panel + r"}}\\")
        for name, label in [("unanimous", "Unanimous"), ("nonunanimous", "Non-unanimous")]:
            s = subsets[name]
            lines.append(f"{label} & {s['n']} & {s['matches']} & {s['agreement_percent']:.1f}" + r" \\")
        if panel != list(result["results"])[-1]:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}",
        r"\caption{Dev panel agreement with the five-human mode, grouped by agreement among three per-model run-voted acts. Non-unanimous includes 2-of-3 and three-way ties; panel labels retain the specified tie-break. This groups by model votes, unlike the human-defined subsets in Table~\ref{tab:human-validation}.}",
        r"\label{tab:dev-vote-inspection}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = compute(args.validation_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "vote_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "vote_diagnostic.tex").write_text(render(result), encoding="utf-8")
    print(json.dumps({name: {key: {k: s[k] for k in ["n", "matches", "agreement_percent", "three_way_ties"]}
                           for key, s in group.items()} for name, group in result["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
