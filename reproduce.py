#!/usr/bin/env python3
"""Reproduce ReviewMap's reported analyses from saved inputs and model outputs.

Usage: python3 -B reproduce.py --output NEW_DIRECTORY

Python 3.10+ standard library only. No GPU, network, or model inference. The
output directory must not exist; supplied data are never changed. Figure 3 can
be rendered separately with scripts/plot_attribute_agreement.py (matplotlib).
"""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE / 'scripts'))
import aggregate_v2 as agg
import segment_reviews
from analysis import corpus_metrics, dev_diagnostics, dev_validation
from analysis import render_corpus_metrics, sensitivity, vote_diagnostic

HISTORICAL_FIELDS = {'act_preservation', 'matched_old_new_sensitivity', 'label_changes'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def check_reference(actual, expected, label, ignored=()):
    """Compare released result fields; recomputed output may include more detail."""
    # Compare the public JSON representation (tuples become arrays; integer
    # dictionary keys become strings), just as written by save().
    actual = json.loads(json.dumps(actual, ensure_ascii=False, allow_nan=False))
    _compare_reference(actual, expected, label, ignored)


def _compare_reference(actual, expected, label, ignored):
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError('Result type differs: '+label)
        for key, value in expected.items():
            if key in ignored:
                continue
            if key not in actual:
                raise ValueError('Missing result: '+label+'.'+key)
            _compare_reference(actual[key], value, label+'.'+key, ignored)
    elif isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError('Result length differs: '+label)
        for index, (left, right) in enumerate(zip(actual, expected)):
            _compare_reference(left, right, label+f'[{index}]', ignored)
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or abs(actual-expected) > 1e-12:
            raise ValueError('Numerical result differs: '+label)
    elif actual != expected:
        raise ValueError('Result differs: '+label)


def check_aggregation(actual, output, stored):
    expected = load(stored / 'summary.json')
    current = {k: v for k, v in actual.items() if k not in HISTORICAL_FIELDS}
    reference = {k: v for k, v in expected.items() if k not in HISTORICAL_FIELDS}
    if current != reference:
        raise ValueError('Recomputed aggregation statistics differ: '+str(stored))
    if (output / 'final_consensus.jsonl').read_bytes() != (stored / 'final_consensus.jsonl').read_bytes():
        raise ValueError('Recomputed final labels differ: '+str(stored))
    return {'statistics_equal': True, 'final_labels_byte_identical': True}


def check_original_acts(final_path):
    final, _ = agg.read_rows([final_path])
    original, counts = agg.read_rows([BUNDLE / 'Data/reference/original_acts.jsonl'])
    if any(value != 1 for value in counts.values()):
        raise ValueError('Duplicate key in original-act reference')
    if not set(final).issubset(original):
        raise ValueError('Original-act reference misses an expected key')
    changed = sum(row['code'] != original[key]['code'] for key, row in final.items())
    if changed:
        raise ValueError(f'{changed} acts differ from the original-act reference')
    return {'expected_comments': len(final), 'changed_acts': changed,
            'reference_extra_keys_excluded': len(set(original)-set(final))}


def reproduce_segmentation(output):
    manifest = load(BUNDLE / 'Data/corpus_manifest.json')
    checks = {}
    for batch, spec in manifest['batches'].items():
        with (BUNDLE / spec['raw_reviews_path']).open(encoding='utf-8') as stream:
            reviews = [json.loads(line) for line in stream if line.strip()]
        comments = segment_reviews.segment_records(reviews, spec['segmentation_profile'])
        data = segment_reviews.serialize_records(comments)
        if data != (BUNDLE / spec['segmented_comments_path']).read_bytes():
            raise ValueError('Regenerated segmentation differs: ' + batch)
        if len(comments) != spec['comment_count']:
            raise ValueError('Manifest comment count differs: ' + batch)
        if {row['paper_id'] for row in reviews} != set(spec['paper_ids']):
            raise ValueError('Manifest paper IDs differ: ' + batch)
        path = output / 'preprocessing' / batch / 'segmented_comments.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
        checks[batch] = {'papers': len(spec['paper_ids']), 'raw_reviews': len(reviews),
                         'comments': len(comments), 'segmented_comments_byte_identical': True}
        if batch in ('main', 'batch2'):
            other_profile = 'batch2' if batch == 'main' else 'main'
            other_count = len(segment_reviews.segment_records(reviews, other_profile))
            checks[batch]['alternate_profile'] = {
                'profile': other_profile, 'comments': other_count,
                'difference_from_released': other_count - len(comments)}
    return checks


def reproduce(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory: '+str(output))
    output.mkdir(parents=True)
    print('Reproducing segmentation from archived reviews...', flush=True)
    segmentation = reproduce_segmentation(output)
    configs = {condition: load(BUNDLE / 'configs' / name)
               for condition, name in [('aware', 'main.json'), ('blind', 'headers_removed.json')]}
    directories = {'aware': output / 'main', 'blind': output / 'headers_removed'}
    summaries, checks = {}, {}
    for condition, data_path in [('aware', 'Data/main/aggregation'),
                                 ('blind', 'Data/sensitivity/aggregation')]:
        print('Reproducing '+condition+' aggregation...', flush=True)
        summaries[condition] = agg.run(configs[condition], directories[condition], root=BUNDLE)
        checks[condition] = check_aggregation(summaries[condition], directories[condition], BUNDLE / data_path)
    checks['original_acts'] = check_original_acts(directories['aware'] / 'final_consensus.jsonl')

    print('Reproducing development-set validation and diagnostics...', flush=True)
    validation = BUNDLE / 'Data/dev/validation'
    with (validation / 'labels.jsonl').open(encoding='utf-8') as stream:
        labels = [json.loads(line) for line in stream if line.strip()]
    dev = dev_validation.calculate(labels)
    check_reference(dev, load(validation / 'metrics.json'), 'dev validation')
    save(output / 'dev/validation.json', dev)
    diagnostics = dev_diagnostics.calculate(BUNDLE, directories['aware'] / 'final_consensus.jsonl')
    check_reference(diagnostics, load(validation / 'diagnostics.json'), 'dev diagnostics')
    save(output / 'dev/diagnostics.json', diagnostics)
    votes = vote_diagnostic.compute(validation)
    check_reference(votes, load(BUNDLE / 'Data/analysis/vote_diagnostics.json'),
                    'vote diagnostics')
    save(output / 'dev/vote_diagnostics.json', votes)
    (output / 'dev/vote_diagnostics.tex').write_text(vote_diagnostic.render(votes), encoding='utf-8')

    print('Reproducing corpus, strategy, and area analyses...', flush=True)
    corpus = corpus_metrics.calculate(BUNDLE, directories['aware'] / 'final_consensus.jsonl')
    check_reference(corpus, load(BUNDLE / 'Data/analysis/corpus_metrics.json'),
                    'corpus metrics', ignored={'schema'})
    save(output / 'corpus_metrics.json', corpus)
    (output / 'area_calibration.tex').write_text(render_corpus_metrics.render(corpus), encoding='utf-8')

    print('Reproducing Appendix H comparisons and run-variation baseline...', flush=True)
    comparison = sensitivity.calculate(BUNDLE, directories, configs)
    check_reference(comparison, load(BUNDLE / 'Data/sensitivity/comparison.json'),
                    'header sensitivity', ignored={'scope'})
    baseline_reference = load(BUNDLE / 'Data/sensitivity/run_variation.json')['results']
    for name, result in comparison['synchronized_three_rating_baseline'].items():
        reference = baseline_reference[name]
        check_reference(result['changed_counts'],
                        [pair['metrics']['act']['changed'] for pair in reference['pairs']],
                        'run variation counts: '+name)
        check_reference(result['dependent_pair_count'], reference['summary']['dependent_pair_count'],
                        'run variation pair count: '+name)
        check_reference(result['mean_disagreement_percent']/100,
                        reference['summary']['metrics']['act']['disagreement']['mean'],
                        'run variation mean: '+name)
    save(output / 'header_sensitivity.json', comparison)
    checks['released_analyses'] = 'All released dev, corpus, and sensitivity result fields match.'
    report = {
        'segmentation': segmentation,
        'aggregation': checks,
        'main_corpus': summaries['aware']['corpus'],
        'human_validation': {
            'comments': dev['human_reference']['n'],
            'human_fleiss_kappa': dev['human_agreement']['fleiss_kappa'],
            'open_panel_kappa': dev['comparisons']['Open-weight panel']['all']['kappa'],
            'frontier_panel_kappa': dev['comparisons']['Frontier panel']['all']['kappa'],
        },
        'dev_CAL': diagnostics['dev']['overall']['CAL'],
        'act_determined_strategy_pairs': corpus['scaffold']['structural_act_determination'],
        'header_sensitivity': {
            'final_act_agreement_percent': 100*comparison['final_comparison']['code']['agreement'],
            'zero_CAL_overlap': comparison['review_overlap'],
            'synchronized_three_rating_baseline': comparison['synchronized_three_rating_baseline'],
            'quality_subset': comparison['quality_sensitivity']['no_missing_duplicate_or_invalid_act_in_any_of_18_raw_ratings'],
        },
        'scope': 'Saved-output reproduction; no new model inference or causal score-effect claim.',
    }
    save(output / 'results.json', report)
    print(json.dumps({'output': str(output), 'completed': True,
                      'original_acts_unchanged': checks['original_acts']['changed_acts']==0,
                      'main_comments': len(agg.read_rows([directories['aware']/'final_consensus.jsonl'])[0]),
                      'dev_comments': dev['human_reference']['n'],
                      'comparison': 'Final act labels with reviewer score and confidence headers present vs. removed',
                      'final_act_agreement_percent': report['header_sensitivity']['final_act_agreement_percent']}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory for recomputed results')
    reproduce(parser.parse_args().output)
