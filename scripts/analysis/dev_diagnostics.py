#!/usr/bin/env python3
"""Reproduce dev section/zero-CAL/individual-agreement diagnostics offline.

Read the H1–H5 labels and panel votes in Data/dev/validation/.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

CATS = ('ASM', 'CAL', 'FLAG')
HUMANS = ('H1', 'H2', 'H3', 'H4', 'H5')
INPUTS = (
    'Data/dev/validation/labels.jsonl',
    'Data/dev/corpus/segmented_comments.jsonl',
    'Data/main/runs/qwen/main/run_3/all_codings.jsonl',
    'Data/prompts/main/paper_32QQlzm9ft.json',
    'Data/main/aggregation/final_consensus.jsonl',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_jsonl(path):
    # JSONL uses LF; Unicode paragraph separators may occur within review text.
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def key(row):
    if 'comment_uid' in row:
        return row['paper_id'], row['comment_uid']
    reviewer = row['reviewer_id'].removeprefix('Reviewer_')
    return row['paper_id'], reviewer+'_'+row['comment_id']


def unique_index(rows):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, 'Duplicate source key: '+repr(k))
        result[k] = row
    return result


def mode(votes, order=None):
    available = [v for v in votes if v is not None]
    require(bool(available) and all(v in CATS for v in available), 'Invalid act votes')
    counts = Counter(available)
    return next(v for v in (order or available) if counts[v]==max(counts.values()))


def metrics(reference, prediction):
    require(len(reference)==len(prediction) and bool(reference), 'Unequal or empty metric inputs')
    n = len(reference)
    cm = {a:{b:0 for b in CATS} for a in CATS}
    for a,b in zip(reference,prediction):
        require(a in CATS and b in CATS, 'Invalid act label')
        cm[a][b] += 1
    ct,cp = Counter(reference),Counter(prediction)
    agree = sum(cm[c][c] for c in CATS)
    chance = sum(ct[c]*cp[c] for c in CATS)/n**2
    tp = cm['CAL']['CAL']
    fp,fn = cp['CAL']-tp,ct['CAL']-tp
    return dict(n=n,human_distribution={c:ct[c] for c in CATS},panel_distribution={c:cp[c] for c in CATS},
                confusion_rows_reference_columns_prediction=cm,raw_agreement=agree/n,
                cohen_kappa=(agree/n-chance)/(1-chance) if chance<1 else None,
                human_CAL_rate=ct['CAL']/n,panel_CAL_rate=cp['CAL']/n,
                CAL=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                         recall=tp/(tp+fn) if tp+fn else None,
                         human_ASM_to_panel_CAL=cm['ASM']['CAL'],human_FLAG_to_panel_CAL=cm['FLAG']['CAL']))


def row_metrics(rows, panel_key='panel'):
    return metrics([r['human_reference'] for r in rows],[r[panel_key] for r in rows])


def range_mean(values):
    return dict(n=len(values),minimum=min(values),maximum=max(values),mean=sum(values)/len(values))


def review_metrics(rows, panel_key='panel'):
    groups = defaultdict(list)
    for row in rows:
        groups[row['paper_id'],row['reviewer_id']].append(row)
    hz = {k for k,v in groups.items() if not any(r['human_reference']=='CAL' for r in v)}
    pz = {k for k,v in groups.items() if not any(r[panel_key]=='CAL' for r in v)}
    return dict(n_reviewer_paper_instances=len(groups),human_zero_CAL=len(hz),panel_zero_CAL=len(pz),
                human_zero_CAL_rate=len(hz)/len(groups),panel_zero_CAL_rate=len(pz)/len(groups),
                both_zero=len(hz&pz),human_zero_panel_nonzero=len(hz-pz),human_nonzero_panel_zero=len(pz-hz),
                both_nonzero=len(set(groups)-hz-pz),zero_set_jaccard=len(hz&pz)/len(hz|pz) if hz|pz else None,
                status_agreement=1-len(hz^pz)/len(groups),human_zero_ids=[list(k) for k in sorted(hz)],
                panel_zero_ids=[list(k) for k in sorted(pz)])


def leave_one_annotator_out(rows):
    """Recompute only the human reference, holding panel predictions fixed."""
    results = {}
    for omitted in HUMANS:
        reference = []
        tied_labels = Counter()
        for row in rows:
            votes = [row['human_labels'][h] for h in HUMANS if h != omitted]
            reference.append(mode(votes, CATS))
            counts = Counter(votes)
            highest = max(counts.values())
            winners = [label for label in CATS if counts[label] == highest]
            if len(winners) > 1:
                tied_labels['/'.join(winners)] += 1
        panels = {}
        for name, field in [('Open-weight panel', 'panel'), ('Frontier panel', 'frontier_panel')]:
            comparison = metrics(reference, [row[field] for row in rows])
            panels[name] = {'cohen_kappa': comparison['cohen_kappa'],
                            'raw_agreement': comparison['raw_agreement'],
                            'CAL': comparison['CAL']}
        results[omitted] = {'reference_CAL_count': reference.count('CAL'),
                            'ties_by_tied_labels': dict(tied_labels), 'panels': panels}
    ranges = {}
    for name in ('Open-weight panel', 'Frontier panel'):
        other = [result['panels'][name] for h, result in results.items() if h != 'H1']
        kappas = [panel['cohen_kappa'] for panel in other]
        precisions = [panel['CAL']['precision'] for panel in other]
        ranges[name] = {'cohen_kappa': [min(kappas), max(kappas)],
                        'CAL_precision': [min(precisions), max(precisions)]}
    return {'tie_priority': list(CATS), 'omissions': results,
            'range_when_omitting_one_of_H2_to_H5': ranges}


def calculate_dev(label_rows, source_rows):
    labels,source = unique_index(label_rows),unique_index(source_rows)
    require(set(labels)==set(source), 'Dev label/source key sets differ')
    require(len(labels)==470 and len({k[0] for k in labels})==12, 'Expected dev12/470 universe')
    rows = []
    for k in sorted(labels):
        r,s = labels[k],source[k]
        require(set(r['human_labels'])==set(HUMANS), 'Expected five human labels')
        for m in ('Qwen','Nemotron','Gemma','ChatGPT','Gemini','Opus 4.6'):
            require(mode(r['model_runs'][m])==r['saved_model_votes'][m], 'Saved model vote differs from runs')
        for p,members in [('Open-weight panel',('Qwen','Nemotron','Gemma')),('Frontier panel',('ChatGPT','Gemini','Opus 4.6'))]:
            require(mode([r['saved_model_votes'][m] for m in members])==r['saved_panels'][p], 'Saved panel differs from model votes')
        human_votes = [r['human_labels'][h] for h in HUMANS]
        rows.append(dict(paper_id=k[0],comment_uid=k[1],reviewer_id=s['reviewer_id'].removeprefix('Reviewer_'),
                         section=s['comment_section'],human_labels=r['human_labels'],
                         human_reference=mode(human_votes,CATS),panel=r['saved_panels']['Open-weight panel'],
                         frontier_panel=r['saved_panels']['Frontier panel'],human_vote_support=max(Counter(human_votes).values())))
    sections = {sec:row_metrics([r for r in rows if r['section']==sec]) for sec in sorted({r['section'] for r in rows})}
    open_h = {h:metrics([r['human_labels'][h] for r in rows],[r['panel'] for r in rows]) for h in HUMANS}
    frontier_h = {h:metrics([r['human_labels'][h] for r in rows],[r['frontier_panel'] for r in rows]) for h in HUMANS}
    pairs = {f'{a}/{b}':metrics([r['human_labels'][a] for r in rows],[r['human_labels'][b] for r in rows]) for a,b in combinations(HUMANS,2)}
    counts = [Counter(r['human_labels'].values()) for r in rows]
    observed = sum(sum(v*(v-1) for v in c.values())/20 for c in counts)/len(rows)
    marginal = Counter(v for r in rows for v in r['human_labels'].values())
    chance = sum((marginal[c]/(5*len(rows)))**2 for c in CATS)
    fp = [r for r in rows if r['panel']=='CAL' and r['human_reference']!='CAL']
    fn = [r for r in rows if r['panel']!='CAL' and r['human_reference']=='CAL']
    shared_cal = Counter(r['human_reference'] for r in fp if r['frontier_panel'] == 'CAL')
    return dict(overall=row_metrics(rows),sections=sections,
                frontier_sections={sec:row_metrics([r for r in rows if r['section']==sec], 'frontier_panel')
                                   for sec in sections},
                frontier_reviewer_paper=review_metrics(rows, 'frontier_panel'),
                shared_CAL_disagreements={'count': sum(shared_cal.values()), 'by_human_reference': dict(shared_cal)},
                leave_one_annotator_out=leave_one_annotator_out(rows),
                by_paper={p:row_metrics([r for r in rows if r['paper_id']==p]) for p in sorted({r['paper_id'] for r in rows})},
                Strength_Weakness_CAL_rate_ratio={who:sections['Strength'][who+'_CAL_rate']/sections['Weakness'][who+'_CAL_rate'] for who in ('human','panel')},
                reviewer_paper=review_metrics(rows),human_individual_vs_open_panel=open_h,
                human_individual_vs_open_panel_kappa_summary=range_mean([m['cohen_kappa'] for m in open_h.values()]),
                human_individual_vs_frontier_panel=frontier_h,
                human_individual_vs_frontier_panel_kappa_summary=range_mean([m['cohen_kappa'] for m in frontier_h.values()]),
                human_individual_vs_either_panel_kappa_summary=range_mean([m['cohen_kappa'] for m in list(open_h.values())+list(frontier_h.values())]),
                human_pairwise=pairs,human_pairwise_kappa_summary=range_mean([m['cohen_kappa'] for m in pairs.values()]),
                human_fleiss_kappa=(observed-chance)/(1-chance),CAL_false_positive_rows=fp,CAL_false_negative_rows=fn,
                CAL_false_positives_by_section=dict(Counter(r['section'] for r in fp)),
                human_ASM_panel_CAL_by_section=dict(Counter(r['section'] for r in fp if r['human_reference']=='ASM')),
                CAL_false_negatives_by_section=dict(Counter(r['section'] for r in fn)),joined_dev_labels=rows)


def extra_id_example(bundle, final_path=None):
    prompt = json.loads((bundle/INPUTS[3]).read_text(encoding="utf-8"))
    expected = [x for x in prompt['expected_comment_ids'] if x.startswith('cpQL_')]
    needle = ('32QQlzm9ft','cpQL_Q2')
    raw = load_jsonl(bundle/INPUTS[2])
    found = [(i,r) for i,r in enumerate(raw,1) if key(r)==needle]
    final = unique_index(load_jsonl(final_path or bundle/INPUTS[4]))
    require(len(found)==1, 'Expected exactly one raw extra-ID example')
    require('cpQL_Q2' not in expected and needle not in final, 'Extra key unexpectedly belongs to input/final')
    require('| cpQL_Q2 |' not in prompt['user_message'], 'Extra key unexpectedly in prompt table')
    source_q1 = [line for line in prompt['user_message'].split('\n') if line.startswith('| cpQL_Q1 |')]
    require(len(source_q1)==1, 'Expected a single source Q1 row')
    return dict(model='Qwen',run=3,condition='original_score_confidence_provided',paper_id='32QQlzm9ft',
                reviewer_id='Reviewer_cpQL',valid_input_ids=expected,extra_comment_uid='cpQL_Q2',
                parsed_raw_line=found[0][0],parsed_raw_row=found[0][1],input_Q1_row=source_q1[0],
                absent_from_input=True,absent_from_final=True,
                exclusion_reason='Outside the supplied paper/reviewer/comment key universe',
                interpretation='Extra identifier, not proof of invented review content: input Q1 already contains two numbered questions.')




def calculate(bundle, final_path=None):
    return dict(dev=calculate_dev(load_jsonl(bundle/INPUTS[0]),load_jsonl(bundle/INPUTS[1])),
                extra_id_example=extra_id_example(bundle, final_path),
                input_sha256={p:hashlib.sha256((bundle/p).read_bytes()).hexdigest() for p in INPUTS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--final', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = calculate(args.bundle.resolve(), args.final)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    main()
