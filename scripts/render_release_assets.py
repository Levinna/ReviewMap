#!/usr/bin/env python3
"""Render portable, data-backed tables and figures from a ReviewMap bundle.

    python scripts/render_release_assets.py --bundle . --output new_assets
    python scripts/render_release_assets.py --bundle . --output new_assets --plots

Tables use only the Python standard library. --plots additionally needs
matplotlib; if unavailable, tables and provenance are still written and the
command exits with status 2. Existing output directories are never overwritten.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

VERSION = "reviewmap-release-assets-v1"
FIELDS = ("code", "claim_relevant", "standard_relevant", "grounded")
FIELD_NAMES = {"code": "Act", "claim_relevant": "Claim relevance (P1)",
               "standard_relevant": "Standard relevance (P2)", "grounded": "Grounding"}
ACTS = ("ASM", "CAL", "FLAG")
MAIN_SUMMARY = "Data/main/aggregation/summary.json"
DEV_SUMMARY = "Data/dev/validation/metrics.json"
FINAL = "Data/main/aggregation/final_consensus.jsonl"
COMMENTS = ("Data/main/corpus/main/segmented_comments.jsonl",
            "Data/main/corpus/batch2/segmented_comments.jsonl")


class BundleReader:
    def __init__(self, root):
        self.root = Path(root)
        self.inputs = {}

    def read(self, relative):
        content = (self.root / relative).read_bytes()
        self.inputs[relative] = {"path": relative, "sha256": hashlib.sha256(content).hexdigest(),
                                 "bytes": len(content)}
        return content.decode("utf-8")

    def json(self, relative):
        return json.loads(self.read(relative))

    def jsonl(self, relative):
        # Iterating StringIO preserves Unicode separators inside JSON strings.
        return [json.loads(line) for line in io.StringIO(self.read(relative)) if line.strip()]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def stable_key(row):
    return (row["paper_id"], row["reviewer_id"].removeprefix("Reviewer_"), row["comment_id"])


def unique_index(rows, label):
    result = {}
    for row in rows:
        key = stable_key(row)
        if key in result:
            raise ValueError(f"Duplicate comment key in {label}: {key}")
        result[key] = row
    return result


def write_table(path, columns, rows, delimiter="\t"):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def agreement_rows(summary):
    rows, means = [], []
    for kind, statistic in (("intra", "fleiss"), ("inter", "cohen")):
        for model, fields in summary[kind].items():
            for field in FIELDS:
                item = fields[field]
                if item["statistic"] != statistic:
                    raise ValueError(f"Unexpected coefficient for {kind}/{model}/{field}")
                rows.append({"comparison": kind, "model_or_pair": model, "field": field,
                             "field_label": FIELD_NAMES[field], "statistic": statistic,
                             **{key: item[key] for key in ("kappa", "n", "act_eligible", "expected_comments",
                                "complete_rows", "coverage_of_eligible", "coverage_of_expected", "agreement",
                                "conditioning")}, "undefined_reason": item.get("reason")})
        for field in FIELDS:
            values = [data[field]["kappa"] for data in summary[kind].values()
                      if data[field]["kappa"] is not None]
            means.append({"comparison": kind, "field": field, "statistic": statistic,
                          "defined_coefficients": len(values), "total_coefficients": len(summary[kind]),
                          "mean_kappa": statistics.mean(values) if values else None,
                          "averaging": "unweighted arithmetic mean of defined coefficients; not pooled"})
    return rows, means


def coverage_rows(summary):
    def one(stage, model, field, item):
        d = item["distribution"]
        return {"stage": stage, "model": model, "field": field,
                "applicable_act": "CAL" if field == "grounded" else "ASM",
                "applicable": item["applicable"], "resolved": item["resolved"],
                "yes": d.get("yes", 0), "no": d.get("no", 0), "unresolved": d.get("unresolved", 0),
                "resolved_coverage": item["coverage"],
                "support_3_of_3": item["support_tiers"].get("3_of_3", 0),
                "support_2_of_3": item["support_tiers"].get("2_of_3", 0),
                "support_2_of_2": item["support_tiers"].get("2_of_2", 0),
                "support_unresolved": item["support_tiers"].get("unresolved", 0),
                "support_tiers_json": json.dumps(item["support_tiers"], sort_keys=True),
                "unresolved_reasons_json": json.dumps(item["unresolved_reasons"], sort_keys=True)}
    final = [one("final", "all", field, summary["final_attribute_coverage"][field]) for field in FIELDS[1:]]
    model = [one("model", name, field, fields[field]) for name, fields in summary["model_attribute_coverage"].items()
             for field in FIELDS[1:]]
    return final, model


def corpus_rows(summary):
    corpus, rows = summary["corpus"], []

    def add(scope, group, metric, numerator, denominator=None):
        rows.append({"scope": scope, "group": group, "metric": metric, "numerator": numerator,
                     "denominator": denominator, "value": numerator if denominator is None else ratio(numerator, denominator),
                     "unit": "count" if denominator is None else "fraction"})

    for key in ("comments", "papers", "reviewer_paper_instances"):
        add("corpus", "all", key, corpus[key])
    for act in ACTS:
        add("act", act, "share", corpus["act_distribution"].get(act, 0), corpus["comments"])
    for tier, count in corpus["act_consistency"].items():
        add("act_consistency", tier, "share", count, corpus["comments"])
    add("reviewer_paper", "all", "zero_CAL_share", corpus["zero_CAL_reviews"], corpus["reviewer_paper_instances"])
    for section, data in corpus["sections"].items():
        add("section", section, "comments", data["n"])
        for act in ACTS:
            add("section", section, f"{act}_share", data["acts"].get(act, 0), data["n"])
    for key in ("comments_with_any_applicable_attribute_unresolved", "nonflag_comments_with_all_attributes_resolved"):
        add("attribute_coverage", "all", key, corpus[key], corpus["comments"])
    return rows


def dashboard_rows(final, comments, paper):
    paper_rows = [row for row in final.values() if row["paper_id"] == paper]
    if not paper_rows:
        raise ValueError(f"Dashboard paper has no consensus rows: {paper}")
    rows = []
    for row in sorted(paper_rows, key=stable_key):
        if row["code"] != "CAL":
            continue
        source = comments[stable_key(row)]
        support = row["_attribute_support"]["grounded"]
        rows.append({"paper_id": paper, "reviewer_id": row["reviewer_id"], "comment_id": row["comment_id"],
                     "comment_section": source["comment_section"], "code": row["code"], "grounded": row["grounded"],
                     "grounded_status": support["status"], "grounded_reason": support.get("reason"),
                     "grounded_eligible_voters": support["eligible_voters"], "grounded_valid_votes": support["valid_votes"],
                     "grounded_yes_votes": support["yes"], "grounded_no_votes": support["no"],
                     "grounded_support": support["support"], "grounded_tier": support["tier"],
                     "grounded_excluded_json": json.dumps(support["excluded"], sort_keys=True),
                     "act_tier": row["_act_support"]["tier"],
                     "act_votes_json": json.dumps(row["_act_support"]["votes"], sort_keys=True),
                     "comment_text": source["comment_text"]})
    return rows, len(paper_rows)


def dev_rows(summary):
    rows, confusion = [], []
    for name, comparisons in summary["comparisons"].items():
        for subset, item in comparisons.items():
            cal = item["per_class"]["CAL"]
            rows.append({"model_or_panel": name, "subset": subset, "n": item["n"], "kappa": item["kappa"],
                         "raw_agreement": item["raw_agreement"], "macro_f1": item["macro_f1"],
                         "CAL_reference": cal["support"], "CAL_predicted": cal["predicted"],
                         "CAL_precision": cal["precision"], "CAL_recall": cal["recall"], "CAL_f1": cal["f1"],
                         "CAL_tp": cal["tp"], "CAL_fp": cal["fp"], "CAL_fn": cal["fn"]})
            for human, prediction in item["confusion_rows_human_columns_model"].items():
                for model, count in prediction.items():
                    confusion.append({"model_or_panel": name, "subset": subset, "human_majority": human,
                                      "predicted_act": model, "count": count})
    return rows, confusion


def render_plot(summary, output):
    """Use the manuscript Figure 3 renderer for the existing --plots entrypoint."""
    try:
        import matplotlib
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "reviewmap_figure3", Path(__file__).with_name("plot_attribute_agreement.py"))
        plot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plot)
    except ImportError:
        return {"status": "unavailable", "reason": "matplotlib is required for --plots", "files": []}
    plot.render(summary, output)
    return {"status": "generated", "matplotlib_version": matplotlib.__version__,
            "files": ["attribute_agreement.png", "attribute_agreement.pdf"]}


def readme(summary, dev, paper, dashboard, paper_n, plots, agreement_n):
    n = summary["corpus"]["comments"]
    grounded = dict(Counter(row["grounded"] for row in dashboard))
    human = dev["human_reference"]
    plot_status = plots["status"]
    if plots.get("reason"):
        plot_status += f" ({plots['reason']})"
    return f"""# ReviewMap tables and figures

The main corpus contains {n:,} comments. These tables use the `{summary['condition']}` condition.

## Tables

| File | Contents |
| --- | --- |
| `act_corpus.tsv` | Act counts, vote splits, reviews with no CAL labels and CAL shares by section, with denominators. |
| `agreement.tsv` | {agreement_n} comparisons by field. Fleiss’ κ compares three runs of one model. Cohen’s κ compares two models’ votes. |
| `agreement_means.tsv` | Unweighted mean of the defined coefficients for each field and comparison type. |
| `attribute_coverage.tsv`, `model_attribute_coverage.tsv` | Attribute outcomes and vote counts for the panel and each model. |
| `dev_models.tsv` | Model and panel results on all development comments and on the subsets where the five annotators agreed or disagreed. |
| `dev_confusion.tsv` | Counts by human reference label (row) and predicted label (column). |
| `dashboard_CAL.tsv`, `dashboard_CAL.csv` | Text, votes and grounding for all {len(dashboard)} CAL comments among {paper_n} comments on paper `{paper}`. Grounding counts are `{json.dumps(grounded, sort_keys=True)}`. |

Rates are fractions unless marked otherwise. Blank numeric fields indicate unavailable or undefined values. Use a CSV or TSV reader to preserve line breaks and tabs inside comments.

## Agreement and coverage

For acts, `act_eligible` counts all {n:,} comments. For attributes, it counts comments where all voters in the comparison chose the applicable act (ASM for P1 and P2, CAL for grounding). The sample size `n` requires a valid code or a yes/no attribute value from each voter. Divide `n` by `act_eligible` for `coverage_of_eligible` or by {n:,} for `coverage_of_expected`.

Attribute coverage is the fraction of comments with a resolved yes/no answer among those the panel or model assigned the applicable act. `unresolved` means too few votes agreed. `not_applicable` means the selected act takes no such attribute. Raw output issues in `{MAIN_SUMMARY}` can overlap.

The human reference uses the most frequent code and breaks ties in ASM, CAL, FLAG order.

| Development set | Value |
| --- | --- |
| Comments | {human['n']} |
| Reference counts | `{json.dumps(human['distribution'], sort_keys=True)}` |
| Comments without a strict majority | {human['no_strict_majority']} |

## Regenerate from the repository root

Choose a new directory for each export. Tables require only the Python standard library. Add `--plots` with matplotlib installed to generate `attribute_agreement.png` and `attribute_agreement.pdf`.

```bash
python3 scripts/render_release_assets.py --bundle . --output new_assets
python3 scripts/render_release_assets.py --bundle . --output new_plot_assets --plots
```

Plot status for this export is {plot_status}. The figure shows individual coefficients and their means for each field. Each field uses its own eligible comments. See `manifest.json` for source paths, options and SHA-256 hashes of the inputs, renderer and outputs.
"""


def run(bundle, output, plots=False, dashboard_paper="v2oYZJ7Exo"):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Output already exists; choose a new asset directory")
    reader = BundleReader(bundle)
    summary, dev = reader.json(MAIN_SUMMARY), reader.json(DEV_SUMMARY)
    final = unique_index(reader.jsonl(FINAL), FINAL)
    comments = unique_index([row for path in COMMENTS for row in reader.jsonl(path)], "source corpus")
    if set(final) != set(comments) or len(final) != summary["corpus"]["comments"]:
        raise ValueError("Consensus/source expected-key universes or summary count differ")
    agreement, means = agreement_rows(summary)
    final_coverage, model_coverage = coverage_rows(summary)
    dashboard, paper_n = dashboard_rows(final, comments, dashboard_paper)
    dev_comparisons, confusion = dev_rows(dev)
    if not dev_comparisons:
        raise ValueError("Development summary contains no comparisons")
    tables = {
        "agreement.tsv": (["comparison", "model_or_pair", "field", "field_label", "statistic", "kappa", "n", "act_eligible", "expected_comments", "complete_rows", "coverage_of_eligible", "coverage_of_expected", "agreement", "conditioning", "undefined_reason"], agreement),
        "agreement_means.tsv": (["comparison", "field", "statistic", "defined_coefficients", "total_coefficients", "mean_kappa", "averaging"], means),
        "attribute_coverage.tsv": (list(final_coverage[0]), final_coverage),
        "model_attribute_coverage.tsv": (list(model_coverage[0]), model_coverage),
        "act_corpus.tsv": (["scope", "group", "metric", "numerator", "denominator", "value", "unit"], corpus_rows(summary)),
        "dashboard_CAL.tsv": (["paper_id", "reviewer_id", "comment_id", "comment_section", "code", "grounded", "grounded_status", "grounded_reason", "grounded_eligible_voters", "grounded_valid_votes", "grounded_yes_votes", "grounded_no_votes", "grounded_support", "grounded_tier", "grounded_excluded_json", "act_tier", "act_votes_json", "comment_text"], dashboard),
        "dev_models.tsv": (list(dev_comparisons[0]), dev_comparisons),
        "dev_confusion.tsv": (["model_or_panel", "subset", "human_majority", "predicted_act", "count"], confusion),
    }
    output.mkdir(parents=True)
    for filename, (columns, rows) in tables.items():
        write_table(output / filename, columns, rows)
    write_table(output / "dashboard_CAL.csv", tables["dashboard_CAL.tsv"][0], dashboard, ",")
    plot_result = render_plot(summary, output) if plots else {"status": "not_requested", "files": []}
    (output / "README.md").write_text(readme(summary, dev, dashboard_paper, dashboard, paper_n, plot_result, len(agreement)), encoding="utf-8")
    manifest = {"schema": VERSION, "options": {"plots": plots, "dashboard_paper": dashboard_paper},
                "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": [reader.inputs[name] for name in sorted(reader.inputs)],
                "table_rows": {name: len(rows) for name, (_, rows) in tables.items()},
                "plots": plot_result,
                "outputs": [{"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
                            for path in sorted(output.iterdir()) if path.is_file()]}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, type=Path, help="extracted artifact root")
    parser.add_argument("--output", required=True, type=Path, help="new asset directory (must not exist)")
    parser.add_argument("--plots", action="store_true", help="also generate PNG/PDF with matplotlib")
    parser.add_argument("--dashboard-paper", default="v2oYZJ7Exo", help="paper ID for complete CAL-case export")
    args = parser.parse_args()
    result = run(args.bundle, args.output, plots=args.plots, dashboard_paper=args.dashboard_paper)
    print(json.dumps({"schema": result["schema"], "table_rows": result["table_rows"], "plots": result["plots"]}, indent=2))
    if result["plots"]["status"] == "unavailable":
        print("Tables were written; install matplotlib to generate the requested plots in a new directory.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
