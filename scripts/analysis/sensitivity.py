#!/usr/bin/env python3
"""Compare the two archived header conditions, including Appendix H sensitivity.

All inputs come from the portable artifact and newly reproduced aggregations.
Score and confidence were removed jointly; generation conditions differ. These
descriptive comparisons do not isolate a causal score effect.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate_v2 as agg

FIELDS = ('code', *agg.TARGETS)
MODELS = ('qwen', 'nemotron', 'gemma')

def read(paths):
    return agg.read_rows(paths)[0]

def paired(left, right, keys, field):
    result = agg.agreement([[left[k][field], right[k][field]] for k in keys], 'cohen')
    result['changed'] = sum(left[k][field] != right[k][field] for k in keys)
    result['transition_aware_to_blind'] = dict(Counter(
        f'{left[k][field]} -> {right[k][field]}' for k in keys))
    return result

def compare(left, right, keys):
    valid = [k for k in keys if left[k]['code'] in agg.ACTS and right[k]['code'] in agg.ACTS]
    out = {'code': paired(left, right, valid, 'code')}
    for field, target in agg.TARGETS.items():
        common = [k for k in keys if left[k]['code'] == right[k]['code'] == target]
        resolved = [k for k in common if left[k][field] in agg.VALID and right[k][field] in agg.VALID]
        out[field] = {'shared_applicable': len(common),
                      'shared_applicable_including_unresolved': paired(left, right, common, field),
                      'both_resolved': paired(left, right, resolved, field),
                      'aware_resolved_blind_unresolved': sum(left[k][field] in agg.VALID and right[k][field] == 'unresolved' for k in common),
                      'aware_unresolved_blind_resolved': sum(left[k][field] == 'unresolved' and right[k][field] in agg.VALID for k in common),
                      'aware_applicable_only': sum(left[k]['code'] == target and right[k]['code'] != target for k in keys),
                      'blind_applicable_only': sum(right[k]['code'] == target and left[k]['code'] != target for k in keys)}
    return out

def corpus(data, expected):
    result = agg.corpus_stats(expected, data)
    reviews = defaultdict(int)
    for row in data.values():
        reviews[(row['paper_id'], row['reviewer_id'])] += row['code'] == 'CAL'
    n = len(data)
    result.update(act_percent={a: 100 * result['act_distribution'].get(a, 0) / n for a in agg.ACTS},
                  zero_CAL_reviews_percent=100 * result['zero_CAL_reviews'] / len(reviews),
                  CAL_le2_reviews=sum(v <= 2 for v in reviews.values()),
                  CAL_le2_reviews_percent=100 * sum(v <= 2 for v in reviews.values()) / len(reviews),
                  median_CAL_per_review=statistics.median(reviews.values()),
                  mean_CAL_per_review=statistics.mean(reviews.values()),
                  strength_weakness_CAL_ratio=result['sections']['Strength']['CAL_rate'] / result['sections']['Weakness']['CAL_rate'])
    return result

def header_comparison(bundle):
    papers, headers = 0, 0
    for part in ("main", "batch2"):
        for path in sorted((bundle / "Data/prompts" / part).glob("paper_*.json")):
            aware = json.loads(path.read_text(encoding="utf-8"))
            blind = json.loads((bundle / "Data/sensitivity/prompts" / part / path.name).read_text(encoding="utf-8"))
            assert aware["system_message"] == blind["system_message"]
            assert aware["expected_comment_ids"] == blind["expected_comment_ids"]
            stripped, count = re.subn(r" \(score: [^\n]*?, confidence: [^\n]*?\)", "", aware["user_message"])
            assert stripped == blind["user_message"], path.name
            papers += 1
            headers += count
    assert (papers, headers) == (500, 1955)
    return {"papers": papers, "joint_score_confidence_headers_removed": headers,
            "system_and_expected_ids": "identical"}

def overlap(final):
    counts = {}
    for condition, data in final.items():
        counts[condition] = defaultdict(int)
        for row in data.values():
            counts[condition][row["paper_id"], row["reviewer_id"]] += row["code"] == "CAL"
    assert counts["aware"].keys() == counts["blind"].keys()
    zero = {c: {key for key, n in value.items() if n == 0} for c, value in counts.items()}
    common, union = len(zero["aware"] & zero["blind"]), len(zero["aware"] | zero["blind"])
    changed = len(zero["aware"] ^ zero["blind"])
    return {"n_reviews": len(counts["aware"]), "aware_zero": len(zero["aware"]),
            "blind_zero": len(zero["blind"]), "intersection": common, "union": union,
            "intersection_per_zero_set": common / len(zero["aware"]), "jaccard": common / union,
            "aware_only": len(zero["aware"] - zero["blind"]),
            "blind_only": len(zero["blind"] - zero["aware"]),
            "zero_status_changed": changed, "zero_status_agreement": 1 - changed / len(counts["aware"]),
            "CAL_count_changed": sum(n != counts["blind"][key] for key, n in counts["aware"].items())}

def baseline(raw, expected):
    """Only the synchronized panels cited in Appendix H, not Cartesian analyses."""
    keys = sorted(expected)
    panels = {}
    for condition in ('aware', 'blind'):
        panels[condition] = []
        for run in range(3):
            models = [raw[condition][model][run] for model in MODELS]
            voted = {}
            for key in keys:
                acts = [model[key]['code'] for model in models
                        if key in model and model[key].get('code') in agg.ACTS]
                assert acts
                voted[key] = Counter(acts).most_common(1)[0][0]
            panels[condition].append(voted)
    groups = {
        "within_aware": list(combinations(panels["aware"], 2)),
        "within_blind": list(combinations(panels["blind"], 2)),
        "between_conditions": list(product(panels["aware"], panels["blind"])),
    }
    result = {name: {"changed_counts": [sum(a[k] != b[k] for k in keys) for a, b in pairs],
                   "n": len(keys), "dependent_pair_count": len(pairs)}
            for name, pairs in groups.items()}
    for value in result.values():
        value['mean_disagreement_percent'] = 100 * statistics.mean(
            count / value['n'] for count in value['changed_counts'])
    return result

def calculate(bundle, aggregations, configs):
    raw, models, final, summary, expected = {}, {}, {}, {}, None
    issue_keys, structural_keys = set(), set()
    verifications = {}
    for cond, directory in aggregations.items():
        cfg = configs[cond]
        assert [m['name'] for m in cfg['models']] == list(MODELS)
        current_expected = read([bundle / p for p in cfg['comments']])
        if expected is None:
            expected = current_expected
        assert current_expected == expected
        raw[cond], models[cond] = {}, {}
        for spec in cfg['models']:
            name = spec['name']
            raw[cond][name] = []
            for r in (1, 2, 3):
                rows, counts = agg.read_rows([bundle / d / f'run_{r}/all_codings.jsonl' for d in spec['dirs']])
                raw[cond][name].append(rows)
                _, issues = agg.raw_quality(rows, counts, expected)
                issue_keys.update(issues)
                structural_keys.update(k for k in expected if k not in rows or counts[k] != 1 or rows[k].get('code') not in agg.ACTS)
            models[cond][name] = read([directory / f'models/{name}.jsonl'])
            assert models[cond][name] == agg.aggregate(expected, raw[cond][name], 'runs')
            assert set(models[cond][name]) == set(expected)
            assert all(row['code'] in agg.ACTS for row in models[cond][name].values())
        final[cond] = read([directory / 'final_consensus.jsonl'])
        assert final[cond] == agg.aggregate(expected, list(models[cond].values()), 'models')
        assert set(final[cond]) == set(expected)
        assert all(row['code'] in agg.ACTS for row in final[cond].values())
        summary[cond] = json.loads((directory / 'summary.json').read_text(encoding="utf-8"))
        assert summary[cond]['corpus'] == agg.corpus_stats(expected, final[cond])
        verifications[cond] = {'raw_to_models_to_final_exact_equality': True,
                               'expected_comments': len(expected)}
    keys = sorted(expected)
    result = {'scope': 'Descriptive comparison of archived conditions; score and confidence removed jointly; generation settings/runs are not all matched.',
              'verification': verifications,
              'corpus': {c: corpus(final[c], expected) for c in aggregations},
              'final_comparison': compare(final['aware'], final['blind'], keys),
              'model_comparison': {m: compare(models['aware'][m], models['blind'][m], keys) for m in MODELS},
              'mean_inter_kappa': {c: summary[c]['mean_inter_kappa'] for c in aggregations},
              'inter': {c: summary[c]['inter'] for c in aggregations},
              'intra': {c: summary[c]['intra'] for c in aggregations},
              'attribute_coverage': {c: summary[c]['final_attribute_coverage'] for c in aggregations},
              'joint_attribute_audit': {c: summary[c]['ASM_joint_attribute_audit']['final'] for c in aggregations}}
    # Hold item eligibility constant across both conditions, separately per pair/field.
    matched = {}
    for a, b in combinations(MODELS, 2):
        matched[f'{a}-{b}'] = {}
        for field in FIELDS:
            categories = agg.VALID if field in agg.TARGETS else agg.ACTS
            used = [k for k in keys if all(models[c][m][k][field] in categories and
                    (field == 'code' or models[c][m][k]['code'] == agg.TARGETS[field])
                    for c in aggregations for m in (a, b))]
            matched[f'{a}-{b}'][field] = {c: agg.agreement([[models[c][a][k][field], models[c][b][k][field]] for k in used], 'cohen') for c in aggregations}
    result['matched_inter'] = matched
    result['matched_mean_inter_kappa'] = {c: {f: statistics.mean(p[f][c]['kappa'] for p in matched.values()) for f in FIELDS} for c in aggregations}
    # Compare run variation and cross-condition variation on the same six-run complete universe.
    # Run number has no paired-seed meaning; use all nine cross-condition pairs.
    result['raw_act_variation'] = {}
    for m in MODELS:
        used = [k for k in keys if all(k in r and r[k].get('code') in agg.ACTS for c in aggregations for r in raw[c][m])]
        def mean_changes(pairs):
            rates = [sum(a[k]['code'] != b[k]['code'] for k in used) / len(used) for a, b in pairs]
            return {'mean_changed_rate': statistics.mean(rates), 'minimum': min(rates), 'maximum': max(rates), 'pairs': len(rates)}
        result['raw_act_variation'][m] = {'n': len(used),
            **{f'within_{c}': mean_changes(combinations(raw[c][m], 2)) for c in aggregations},
            'between_conditions': mean_changes(product(raw['aware'][m], raw['blind'][m]))}
    # Sensitivity to imperfect raw rows: retain only original IDs, no synthetic labels.
    result['quality_sensitivity'] = {}
    for name, excluded in [('no_missing_duplicate_or_invalid_act_in_any_of_18_raw_ratings', structural_keys),
                           ('no_raw_schema_issue_in_any_of_18_raw_ratings', issue_keys)]:
        used = [k for k in keys if k not in excluded]
        result['quality_sensitivity'][name] = {'excluded': len(excluded), 'n': len(used),
            'final': compare(final['aware'], final['blind'], used),
            'act_percent': {c: {a: 100 * sum(final[c][k]['code'] == a for k in used) / len(used) for a in agg.ACTS} for c in aggregations}}
    # Paired review-level movement guards against interpreting stable marginals as identical records.
    review_cal = {c: defaultdict(int) for c in aggregations}
    for c in aggregations:
        for row in final[c].values():
            review_cal[c][(row['paper_id'], row['reviewer_id'])] += row['code'] == 'CAL'
    result['review_CAL_transitions'] = {
        'zero_to_positive': sum(v == 0 and review_cal['blind'][k] > 0 for k, v in review_cal['aware'].items()),
        'positive_to_zero': sum(v > 0 and review_cal['blind'][k] == 0 for k, v in review_cal['aware'].items()),
        'changed_count': sum(v != review_cal['blind'][k] for k, v in review_cal['aware'].items())}
    # Descriptive strata by recorded headers; these are not randomized treatments.
    metadata = {}
    for part in ('main', 'batch2'):
        path = bundle / 'Data/main/corpus' / part / 'reviews_metadata.jsonl'
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                key = (row['paper_id'], row['reviewer_id'])
                assert key not in metadata
                metadata[key] = row
    assert all(k in metadata for k in review_cal['aware'])
    result['header_strata'] = {}
    for field in ('reviewer_score', 'reviewer_confidence'):
        groups = defaultdict(list)
        for k in keys:
            source = expected[k]
            groups[str(metadata[(source['paper_id'], source['reviewer_id'])][field])].append(k)
        result['header_strata'][field] = {
            v: {'n_comments': len(used),
                'n_reviews': len({(expected[k]['paper_id'], expected[k]['reviewer_id']) for k in used}),
                'act_changes': sum(final['aware'][k]['code'] != final['blind'][k]['code'] for k in used),
                'CAL_counts': {c: sum(final[c][k]['code'] == 'CAL' for k in used) for c in aggregations}}
            for v, used in sorted(groups.items())}
    result['review_overlap'] = overlap(final)
    result['synchronized_three_rating_baseline'] = baseline(raw, expected)
    result['prompt_header_comparison'] = header_comparison(bundle)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--main', type=Path, required=True)
    parser.add_argument('--headers-removed', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    configs = {c: json.loads((bundle / 'configs' / name).read_text(encoding="utf-8"))
               for c, name in [('aware', 'main.json'), ('blind', 'headers_removed.json')]}
    result = calculate(bundle, {'aware': args.main, 'blind': args.headers_removed}, configs)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
