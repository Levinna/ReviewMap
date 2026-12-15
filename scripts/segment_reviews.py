#!/usr/bin/env python3
"""Reproduce the released segmentation from saved raw review sections.

The main and dev profiles share the original parser; batch2 preserves the
additional-batch parser, including its handling of text before list markers.
Choose the profile for the partition you are processing. The command writes
a new JSONL file and can compare it with an existing segmentation.
"""
import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import sys

def _initial_is_empty_section(text):
    t = text.strip().lower()
    return t in ('', 'n/a', 'none', 'na', 'n/a.', 'none.', '-')

def _initial_segment_section(text, prefix):
    if _initial_is_empty_section(text):
        return []
    lines = text.split('\n')
    numbered_pattern = re.compile('^[\\s]*(?:\\d+[\\.\\)]\\s|\\(\\d+\\)\\s|\\(?[a-zA-Z][\\.\\)]\\s|\\(\\s*[a-zA-Z]\\s*\\)\\s|\\d+、\\s*|\\d+）\\s*|[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮]|[SWQswq]\\d+[\\s:：])')
    numbered_indices = [i for i, line in enumerate(lines) if numbered_pattern.match(line)]
    if len(numbered_indices) >= 2:
        units = []
        if numbered_indices[0] > 0:
            pre = '\n'.join(lines[:numbered_indices[0]]).strip()
            if pre and (not _initial_is_empty_section(pre)):
                units.append((f'{prefix}1', pre, 'numbered'))
        for idx, start in enumerate(numbered_indices):
            end = numbered_indices[idx + 1] if idx + 1 < len(numbered_indices) else len(lines)
            chunk = '\n'.join(lines[start:end]).strip()
            if chunk:
                units.append((f'{prefix}{len(units) + 1}', chunk, 'numbered'))
        return units
    bullet_pattern = re.compile('^[\\s]*[-*•▪]\\s')
    bullet_indices = [i for i, line in enumerate(lines) if bullet_pattern.match(line)]
    if len(bullet_indices) >= 2:
        units = []
        if bullet_indices[0] > 0:
            pre = '\n'.join(lines[:bullet_indices[0]]).strip()
            if pre and (not _initial_is_empty_section(pre)):
                units.append((f'{prefix}1', pre, 'bullet'))
        for idx, start in enumerate(bullet_indices):
            end = bullet_indices[idx + 1] if idx + 1 < len(bullet_indices) else len(lines)
            chunk = '\n'.join(lines[start:end]).strip()
            if chunk:
                units.append((f'{prefix}{len(units) + 1}', chunk, 'bullet'))
        return units
    bold_pattern = re.compile('^[\\s]*(?:\\*\\*[^*]+\\*\\*|\\_{2}[^_]+\\_{2})')
    bold_indices = [i for i, line in enumerate(lines) if bold_pattern.match(line)]
    if len(bold_indices) >= 2:
        units = []
        if bold_indices[0] > 0:
            pre = '\n'.join(lines[:bold_indices[0]]).strip()
            if pre and (not _initial_is_empty_section(pre)):
                units.append((f'{prefix}1', pre, 'bold_header'))
        for idx, start in enumerate(bold_indices):
            end = bold_indices[idx + 1] if idx + 1 < len(bold_indices) else len(lines)
            chunk = '\n'.join(lines[start:end]).strip()
            if chunk:
                units.append((f'{prefix}{len(units) + 1}', chunk, 'bold_header'))
        return units
    paragraphs = re.split('\\n\\s*\\n', text.strip())
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    if len(paragraphs) >= 2:
        units = []
        for idx, para in enumerate(paragraphs):
            if not _initial_is_empty_section(para):
                units.append((f'{prefix}{idx + 1}', para, 'paragraph'))
        return units
    return [(f'{prefix}1', text.strip(), 'single_block')]

def _initial_strip_trailing_citations(text):
    lines = text.split('\n')
    cite_start = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if not line:
            continue
        is_cite = False
        if re.match('^\\[\\d+\\]', line):
            if re.search('(19|20)\\d{2}|arXiv|arxiv|et al\\.?|proceedings|preprint|ICML|NeurIPS|ICLR|AAAI|CVPR|ECCV|ICCV|ACL|EMNLP|NAACL', line, re.I):
                is_cite = True
        if re.match('^(References?|Refs?)\\s*:?\\s*$', line, re.I):
            is_cite = True
        if is_cite:
            cite_start = i
        else:
            break
    if cite_start < len(lines):
        cleaned = '\n'.join(lines[:cite_start]).rstrip()
        if cleaned:
            return cleaned
    return text

def _initial_should_filter_unit(text):
    t = text.strip()
    if re.match('^[-*=_\\s]{3,}$', t):
        return 'separator'
    content = re.sub('^[\\s]*(?:\\d+[\\.\\)]\\s*|\\(\\d+\\)\\s*|[-*•▪]\\s*|\\*\\*[^*]*\\*\\*:?\\s*)', '', t).strip()
    if re.match('^\\*\\*[^*]+\\*\\*:?\\s*$', t) or re.match('^__[^_]+__:?\\s*$', t):
        return 'header_only'
    header_words = {'references', 'minor issues', 'minor comments', 'questions', 'strengths', 'weaknesses', 'summary', 'suggestions', 'detailed comments', 'technical comments', 'other comments', 'general comments', 'major issues', 'major comments', 'additional comments', 'minor', 'major', 'typos', 'presentation issues', 'nitpicks', 'nits'}
    if content.lower().rstrip('.:') in header_words:
        return 'section_header'
    lines = t.split('\n')
    non_empty_lines = [l.strip() for l in lines if l.strip()]
    if len(non_empty_lines) >= 1:
        cite_lines = 0
        for line in non_empty_lines:
            is_cite = False
            if re.match('^\\[\\d+\\]', line):
                if re.search('(19|20)\\d{2}|arXiv|arxiv|et al\\.?|proceedings|conference|journal|preprint|ICML|NeurIPS|ICLR|AAAI|CVPR|ECCV|ICCV|ACL|EMNLP|NAACL', line, re.I):
                    is_cite = True
            if re.match('^[A-Z][a-z]+[\\s,].*(?:(19|20)\\d{2}|et al)', line):
                if not re.search('\\b(the|this|paper|method|model|we|they|however|but|although|should|could|would|lack|miss|limit)\\b', line, re.I):
                    is_cite = True
            if is_cite:
                cite_lines += 1
        if cite_lines >= 2 and cite_lines >= len(non_empty_lines) * 0.5:
            return 'citation_block'
    words = content.split()
    if len(words) <= 5:
        cross_ref_pattern = re.compile('^(see|refer to|check|please see|similar to|the same in|same as|nil|n/a|none)\\b', re.IGNORECASE)
        if cross_ref_pattern.match(content):
            return 'cross_reference'
        if len(words) <= 2 and (not any((len(w) > 5 for w in words))):
            return 'too_short'
    return None

def _initial_renumber(comments):
    prefix_map = {'Strength': 'S', 'Weakness': 'W', 'Question': 'Q'}
    key_func = lambda c: (c['paper_id'], c['reviewer_id'], c['comment_section'])
    comments_sorted = sorted(comments, key=key_func)
    renumbered = []
    for key, group in groupby(comments_sorted, key=key_func):
        _, _, section = key
        prefix = prefix_map[section]
        for idx, c in enumerate(group, 1):
            c_copy = dict(c)
            c_copy['comment_id'] = f'{prefix}{idx}'
            renumbered.append(c_copy)
    return renumbered

def _additional_is_empty_section(text):
    t = text.strip().lower()
    return t in ('', 'n/a', 'none', 'na', 'n/a.', 'none.', '-')

def _additional_segment_section(text, prefix):
    if _additional_is_empty_section(text):
        return []
    lines = text.split('\n')
    numbered = re.compile('^[\\s]*(?:\\d+[\\.\\)]\\s|\\(\\d+\\)\\s|\\(?[a-zA-Z][\\.\\)]\\s|\\(\\s*[a-zA-Z]\\s*\\)\\s|\\d+、\\s*|\\d+）\\s*|[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮]|[SWQswq]\\d+[\\s:：])')
    idx = [i for i, l in enumerate(lines) if numbered.match(l)]
    if len(idx) >= 2:
        units = []
        for i, s in enumerate(idx):
            e = idx[i + 1] if i + 1 < len(idx) else len(lines)
            chunk = '\n'.join(lines[s:e]).strip()
            if chunk:
                units.append((f'{prefix}{i + 1}', chunk, 'numbered'))
        return units
    bullet = re.compile('^[\\s]*[-*•▪]\\s')
    idx = [i for i, l in enumerate(lines) if bullet.match(l)]
    if len(idx) >= 2:
        units = []
        for i, s in enumerate(idx):
            e = idx[i + 1] if i + 1 < len(idx) else len(lines)
            chunk = '\n'.join(lines[s:e]).strip()
            if chunk:
                units.append((f'{prefix}{i + 1}', chunk, 'bullet'))
        return units
    bold = re.compile('^[\\s]*(?:\\*\\*[^*]+\\*\\*|\\_{2}[^_]+\\_{2})')
    idx = [i for i, l in enumerate(lines) if bold.match(l)]
    if len(idx) >= 2:
        units = []
        for i, s in enumerate(idx):
            e = idx[i + 1] if i + 1 < len(idx) else len(lines)
            chunk = '\n'.join(lines[s:e]).strip()
            if chunk:
                units.append((f'{prefix}{i + 1}', chunk, 'bold_header'))
        return units
    paras = re.split('\\n\\s*\\n', text.strip())
    paras = [p.strip() for p in paras if p.strip()]
    if len(paras) >= 2:
        return [(f'{prefix}{i + 1}', p, 'paragraph') for i, p in enumerate(paras) if not _additional_is_empty_section(p)]
    return [(f'{prefix}1', text.strip(), 'single_block')]

def _additional_strip_trailing_citations(text):
    lines = text.split('\n')
    start = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if not line:
            continue
        is_cite = False
        if re.match('^\\[\\d+\\]', line):
            if re.search('(19|20)\\d{2}|arXiv|arxiv|et al\\.?|proceedings|preprint|ICML|NeurIPS|ICLR|AAAI|CVPR|ECCV|ICCV|ACL|EMNLP|NAACL', line, re.I):
                is_cite = True
        if re.match('^(References?|Refs?)\\s*:?\\s*$', line, re.I):
            is_cite = True
        if is_cite:
            start = i
        else:
            break
    if start < len(lines):
        cleaned = '\n'.join(lines[:start]).rstrip()
        if cleaned:
            return cleaned
    return text

def _additional_should_filter_unit(text):
    t = text.strip()
    if re.match('^[-*=_\\s]{3,}$', t):
        return 'separator'
    content = re.sub('^[\\s]*(?:\\d+[\\.\\)]\\s*|\\(\\d+\\)\\s*|[-*•▪]\\s*|\\*\\*[^*]*\\*\\*:?\\s*)', '', t).strip()
    if re.match('^\\*\\*[^*]+\\*\\*:?\\s*$', t) or re.match('^__[^_]+__:?\\s*$', t):
        return 'header_only'
    header_words = {'references', 'minor issues', 'minor comments', 'questions', 'strengths', 'weaknesses', 'summary', 'suggestions', 'detailed comments', 'technical comments', 'other comments', 'general comments', 'major issues', 'major comments', 'additional comments', 'minor', 'major', 'typos', 'presentation issues', 'nitpicks', 'nits'}
    if content.lower().rstrip('.:') in header_words:
        return 'section_header'
    lines = t.split('\n')
    non_empty = [l.strip() for l in lines if l.strip()]
    if non_empty:
        cite_lines = 0
        for l in non_empty:
            if re.match('^\\[\\d+\\]', l) and re.search('(19|20)\\d{2}|arXiv|arxiv|et al\\.?|proceedings|conference|journal|preprint|ICML|NeurIPS|ICLR|AAAI|CVPR|ECCV|ICCV|ACL|EMNLP|NAACL', l, re.I):
                cite_lines += 1
            elif re.match('^[A-Z][a-z]+[\\s,].*(?:(19|20)\\d{2}|et al)', l):
                if not re.search('\\b(the|this|paper|method|model|we|they|however|but|although|should|could|would|lack|miss|limit)\\b', l, re.I):
                    cite_lines += 1
        if cite_lines >= 2 and cite_lines >= len(non_empty) * 0.5:
            return 'citation_block'
    words = content.split()
    if len(words) <= 5:
        cross_ref = re.compile('^(see|refer to|check|please see|similar to|the same in|same as|nil|n/a|none)\\b', re.I)
        if cross_ref.match(content):
            return 'cross_reference'
        if len(words) <= 2 and (not any((len(w) > 5 for w in words))):
            return 'too_short'
    return None

def _additional_renumber(comments):
    from itertools import groupby
    prefix = {'Strength': 'S', 'Weakness': 'W', 'Question': 'Q'}
    k = lambda c: (c['paper_id'], c['reviewer_id'], c['comment_section'])
    sorted_c = sorted(comments, key=k)
    out = []
    for key, g in groupby(sorted_c, key=k):
        _, _, sec = key
        for i, c in enumerate(g, 1):
            cc = dict(c)
            cc['comment_id'] = f'{prefix[sec]}{i}'
            out.append(cc)
    return out

PROFILES = ('main', 'batch2', 'dev')
FIELDS = ('paper_id', 'reviewer_id', 'comment_section', 'comment_id', 'comment_text')
SECTIONS = (('strengths_raw', 'S', 'Strength'),
            ('weaknesses_raw', 'W', 'Weakness'),
            ('questions_raw', 'Q', 'Question'))


def segment_records(records, profile):
    """Return five-field segmented records using one released batch's parser.

    ``records`` supplies paper/reviewer identifiers and raw Strengths,
    Weaknesses, and Questions strings. Identifiers and text are preserved
    according to the selected historical segmentation/filtering rules.
    """
    if profile not in PROFILES:
        raise ValueError('profile must be main, batch2, or dev')
    if profile == 'batch2':
        segment = _additional_segment_section
        strip_citations = _additional_strip_trailing_citations
        should_filter = _additional_should_filter_unit
        renumber = _additional_renumber
    else:
        segment = _initial_segment_section
        strip_citations = _initial_strip_trailing_citations
        should_filter = _initial_should_filter_unit
        renumber = _initial_renumber
    comments = []
    for index, review in enumerate(records, 1):
        if not isinstance(review, dict):
            raise ValueError(f'raw record {index} must be a JSON object')
        for field in ('paper_id', 'reviewer_id', 'strengths_raw', 'weaknesses_raw', 'questions_raw'):
            if field not in review or not isinstance(review[field], str):
                raise ValueError(f'raw record {index}: {field} must be a string')
        for raw_field, prefix, section in SECTIONS:
            for comment_id, text, _method in segment(review[raw_field], prefix):
                text = strip_citations(text)
                if not text.strip():
                    continue
                comments.append({'paper_id': review['paper_id'],
                                 'reviewer_id': review['reviewer_id'],
                                 'comment_section': section,
                                 'comment_id': comment_id,
                                 'comment_text': text})
    filtered = [row for row in comments if should_filter(row['comment_text']) is None]
    return renumber(filtered)


def serialize_records(records):
    """Encode the released JSONL format, including key order and final newlines."""
    return ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records).encode('utf-8')


def _read_jsonl(data, label):
    rows = []
    for line_number, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f'{label}: invalid JSON at line {line_number}') from error
        rows.append(row)
    return rows


def _compare(records, encoded, reference_bytes):
    expected = _read_jsonl(reference_bytes, 'comparison input')
    for index, row in enumerate(expected, 1):
        if not isinstance(row, dict) or any(field not in row or not isinstance(row[field], str) for field in FIELDS):
            raise ValueError(f'comparison input: invalid segmented record {index}')
    def key(row):
        return (row['paper_id'], row['reviewer_id'], row['comment_id'])
    actual_keys = [key(row) for row in records]
    expected_keys = [key(row) for row in expected]
    actual_by_key = {key(row): row for row in records}
    expected_by_key = {key(row): row for row in expected}
    common_keys = actual_by_key.keys() & expected_by_key.keys()
    changed = sum(actual_by_key[k] != expected_by_key[k] for k in common_keys)
    result = {
        'expected_count': len(expected),
        'id_sets_equal': actual_by_key.keys() == expected_by_key.keys(),
        'ordered_identifiers_equal': actual_keys == expected_keys,
        'changed_shared_records': changed,
        'generated_duplicate_identifiers': len(records) - len(actual_by_key),
        'expected_duplicate_identifiers': len(expected) - len(expected_by_key),
        'ordered_records_equal': records == expected,
        'serialized_bytes_equal': encoded == reference_bytes,
        'reference_sha256': hashlib.sha256(reference_bytes).hexdigest(),
    }
    result['passed'] = all((result['id_sets_equal'], result['ordered_identifiers_equal'],
                            result['ordered_records_equal'], result['serialized_bytes_equal'],
                            not result['generated_duplicate_identifiers'],
                            not result['expected_duplicate_identifiers']))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-reviews', type=Path, required=True,
                        help='Saved raw-review JSONL input; no network access is used.')
    parser.add_argument('--profile', choices=PROFILES, required=True,
                        help='Parser for the released main (150), batch2 (350), or dev (12) partition.')
    parser.add_argument('--output', type=Path, required=True,
                        help='New JSONL file; existing files are never overwritten.')
    parser.add_argument('--compare', type=Path,
                        help='Require identical records, ordering, and bytes before creating output.')
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError('output already exists; choose a new file')
        if args.output.resolve() == args.raw_reviews.resolve() or (
                args.compare is not None and args.output.resolve() == args.compare.resolve()):
            raise ValueError('output must differ from input files')
        raw = _read_jsonl(args.raw_reviews.read_bytes(), 'raw-review input')
        records = segment_records(raw, args.profile)
        encoded = serialize_records(records)
        report = {'profile': args.profile, 'raw_review_count': len(raw),
                  'comment_count': len(records),
                  'section_counts': dict(Counter(row['comment_section'] for row in records)),
                  'output_sha256': hashlib.sha256(encoded).hexdigest()}
        if args.compare is not None:
            report['comparison'] = _compare(records, encoded, args.compare.read_bytes())
            if not report['comparison']['passed']:
                report['completed'] = False
                report['output_created'] = False
                print(json.dumps(report, indent=2))
                return 1
        with args.output.open('xb') as stream:
            stream.write(encoded)
        report['completed'] = True
        report['output_created'] = True
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
