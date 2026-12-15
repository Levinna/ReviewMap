#!/usr/bin/env python3
"""Reproduce frozen dev Level-1 descriptive results using Python stdlib only."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

CATS = ("ASM", "CAL", "FLAG")
HUMANS = ("H1", "H2", "H3", "H4", "H5")
MODELS = ("Qwen", "Nemotron", "Gemma", "ChatGPT", "Gemini", "Opus 4.6")
PANELS = {"Open-weight panel": MODELS[:3], "Frontier panel": MODELS[3:]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def majority(votes, order=None):
    votes = [vote for vote in votes if vote is not None]
    require(bool(votes), "No available votes")
    counts = Counter(votes)
    return next(v for v in (votes if order is None else order)
                if counts[v] == max(counts.values()))


def metrics(reference, prediction):
    require(len(reference) == len(prediction), "Metric length mismatch")
    confusion = {truth: {pred: 0 for pred in CATS} for truth in CATS}
    for truth, pred in zip(reference, prediction):
        confusion[truth][pred] += 1
    n = len(reference)
    truth_counts = {c: sum(confusion[c].values()) for c in CATS}
    pred_counts = {c: sum(confusion[t][c] for t in CATS) for c in CATS}
    correct = sum(confusion[c][c] for c in CATS)
    raw = correct / n if n else None
    chance = sum(truth_counts[c] * pred_counts[c] for c in CATS) / n**2 if n else None
    kappa = (raw - chance) / (1 - chance) if chance is not None and chance < 1 else None
    per_class = {}
    for c in CATS:
        tp = confusion[c][c]
        fp, fn = pred_counts[c] - tp, truth_counts[c] - tp
        per_class[c] = {"support": truth_counts[c], "predicted": pred_counts[c],
                        "tp": tp, "fp": fp, "fn": fn,
                        "precision": tp / (tp + fp) if tp + fp else 0.0,
                        "recall": tp / (tp + fn) if tp + fn else 0.0,
                        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
    return {"n": n, "correct": correct, "kappa": kappa, "raw_agreement": raw,
            "chance_agreement": chance, "confusion_rows_human_columns_model": confusion,
            "reference_distribution": truth_counts, "predicted_distribution": pred_counts,
            "per_class": per_class, "macro_f1": sum(v["f1"] for v in per_class.values()) / len(CATS),
            "CAL_direction": {"human_ASM_model_CAL": confusion["ASM"]["CAL"],
                              "human_CAL_model_ASM": confusion["CAL"]["ASM"],
                              "CAL_false_positives_vs_reference": per_class["CAL"]["fp"],
                              "CAL_false_negatives_vs_reference": per_class["CAL"]["fn"],
                              "net_CAL_count_difference": pred_counts["CAL"] - truth_counts["CAL"]}}




def calculate(rows):
    require(bool(rows), "Empty item universe")
    keys = [(row["paper_id"], row["comment_uid"]) for row in rows]
    require(len(keys) == len(set(keys)), "Duplicate expected item")
    human = {h: [] for h in HUMANS}
    model = {m: [] for m in MODELS}
    panel = {p: [] for p in PANELS}
    supports = {m: Counter() for m in MODELS}
    run_ties = Counter()
    panel_ties = Counter()
    for row in rows:
        require(set(row["human_labels"]) == set(HUMANS), "Wrong human set")
        require(set(row["model_runs"]) == set(MODELS), "Wrong model set")
        for h in HUMANS:
            value = row["human_labels"][h]
            require(value in CATS, "Invalid human label")
            human[h].append(value)
        for m in MODELS:
            votes = row["model_runs"][m]
            require(len(votes) == 3 and all(v in CATS or v is None for v in votes), "Invalid model run labels")
            available = [v for v in votes if v is not None]
            selected = majority(votes)
            require(selected == row["saved_model_votes"][m], "Raw-run/model-vote mismatch")
            model[m].append(selected)
            supports[m][len(available)] += 1
            run_ties[m] += len(set(available)) > 1 and len(set(Counter(available).values())) == 1
        for p, members in PANELS.items():
            votes = [model[m][-1] for m in members]
            selected = majority(votes)
            require(selected == row["saved_panels"][p], "Model-vote/panel mismatch")
            panel[p].append(selected)
            panel_ties[p] += len(set(votes)) == 3
    n = len(rows)
    human_votes = [[human[h][i] for h in HUMANS] for i in range(n)]
    reference = [majority(v, CATS) for v in human_votes]
    unanimous = [i for i, votes in enumerate(human_votes) if len(set(votes)) == 1]
    unanimous_set = set(unanimous)
    contested = [i for i in range(n) if i not in unanimous_set]
    counts = [Counter(v) for v in human_votes]
    observed = sum(sum(v * (v - 1) for v in c.values()) / 20 for c in counts) / n
    marginal = Counter(v for votes in human_votes for v in votes)
    chance = sum((marginal[c] / (5 * n)) ** 2 for c in CATS)
    pairwise = {a + "/" + b: metrics(human[a], human[b]) for a, b in combinations(HUMANS, 2)}
    pair_kappas = [m["kappa"] for m in pairwise.values()]
    loo = {h: metrics([majority([human[j][i] for j in HUMANS if j != h], CATS)
                       for i in range(n)], human[h]) for h in HUMANS}
    all_predictions = {**model, **panel}
    comparisons = {}
    for name, values in all_predictions.items():
        comparisons[name] = {group: metrics([reference[i] for i in ids], [values[i] for i in ids])
                             for group, ids in (("all", range(n)), ("human_unanimous", unanimous),
                                                ("human_contested", contested))}
    return {
        "human_reference": {"n": n, "papers": len({k[0] for k in keys}), "total_human_labels": 5 * n,
                            "all_five_keysets_equal_expected": True, "distribution": dict(Counter(reference)),
                            "no_strict_majority": sum(max(c.values()) < 3 for c in counts),
                            "unanimous_n": len(unanimous), "contested_n": len(contested),
                            "per_human_distribution": {h: dict(Counter(v)) for h, v in human.items()}},
        "human_agreement": {"fleiss_kappa": (observed - chance) / (1 - chance) if chance < 1 else None,
                            "fleiss_observed_agreement": observed, "fleiss_chance_agreement": chance,
                            "pairwise_cohen_mean": sum(pair_kappas) / len(pair_kappas),
                            "pairwise_cohen_min": min(pair_kappas), "pairwise_cohen_max": max(pair_kappas),
                            "pairwise_raw_mean": sum(m["raw_agreement"] for m in pairwise.values()) / len(pairwise),
                            "four_or_more_agree_n": sum(max(c.values()) >= 4 for c in counts),
                            "contested_ASM_CAL_only_n": sum(set(human_votes[i]) == {"ASM", "CAL"} for i in contested),
                            "pairwise": pairwise, "leave_one_out": loo},
        "comparisons": comparisons,
        "panel_agreement": metrics(panel["Open-weight panel"], panel["Frontier panel"]),
        "reconstruction": {"model_available_vote_counts": {m: {str(k): v for k, v in sorted(c.items())}
                                                              for m, c in supports.items()},
                           "model_ties": dict(run_ties), "panel_three_way_ties": dict(panel_ties),
                           "saved_model_mismatches": 0, "saved_panel_mismatches": 0}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.labels.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    result = calculate(rows)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
