"""Import a venue's review sections or write normalized ReviewMap records."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from .iclr_parse import spans
else:
    from iclr_parse import spans

OUTPUTS = ('papers.jsonl', 'reviews_metadata.jsonl', 'raw_reviews.jsonl', 'segmented_comments.jsonl')


class EmptyCorpus(ValueError):
    """The adapter produced no submissions."""


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def segment_inventory_sha256(rows):
    """Identify the mapping from comment IDs to their section and exact source text."""
    segments = {}
    for row in rows:
        paper, reviewer, comment = (row.get(k) for k in ('paper_id', 'reviewer_id', 'comment_id'))
        if not all(isinstance(v, str) and v for v in (paper, reviewer, comment)):
            raise ValueError('A segment inventory requires paper, reviewer and comment identifiers')
        key = (paper, reviewer.removeprefix('Reviewer_'), comment)
        section, text = row.get('comment_section', ''), row.get('comment_text')
        if not isinstance(section, str) or not isinstance(text, str) or not text.strip():
            raise ValueError(f'{key}: expected a section name and nonempty comment text')
        if key in segments:
            raise ValueError(f'{key}: duplicate segment in inventory')
        segments[key] = (section, text)
    digest = hashlib.sha256()
    for key in sorted(segments):
        line = json.dumps((*key, *segments[key]), ensure_ascii=False, separators=(',', ':'))
        digest.update((line + '\n').encode('utf-8'))
    return digest.hexdigest()


def write_corpus(destination, records, *, provenance, reviewed_papers=None):
    """Write the (paper, metadata, raw reviews, comments) emitted by a source adapter."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f'{destination} already exists. Choose a new output directory.')
    if reviewed_papers is not None and reviewed_papers < 1:
        raise ValueError('Choose a positive number of papers with comments.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields, sections, row_counts = Counter(), Counter(), Counter()
    seen = set()
    empty_papers = empty_reviews = skipped = 0
    with TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as tmp:
        stage = Path(tmp)
        with ExitStack() as stack:
            files = [stack.enter_context((stage / name).open('w', encoding='utf-8')) for name in OUTPUTS]
            for paper, metadata, raw, comments in records:
                pid = paper['paper_id']
                if pid in seen:
                    raise ValueError(f'Duplicate paper ID: {pid}')
                seen.add(pid)
                if reviewed_papers is not None and not comments:
                    skipped += 1
                    continue
                empty_papers += int(not metadata)
                empty_reviews += sum(r['num_comments'] == 0 for r in raw)
                sections.update(c['comment_section'] for c in comments)
                for r in raw:
                    fields.update(r.get('unmapped_fields', []))
                for name, handle, rows in zip(OUTPUTS, files, ([paper], metadata, raw, comments)):
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    row_counts[name] += len(rows)
                if reviewed_papers is not None and row_counts['papers.jsonl'] == reviewed_papers:
                    break
        count = row_counts['papers.jsonl']
        if reviewed_papers is not None and count != reviewed_papers:
            raise ValueError(f'Requested {reviewed_papers} papers with comments; found {count}.')
        if not count:
            raise EmptyCorpus('No matching submissions were returned.')
        report = dict(provenance, format_version=1, status='ok' if sections else 'no_codable_comments',
                      processed_utc=datetime.now(timezone.utc).isoformat(),
                      rows={name: row_counts[name] for name in OUTPUTS},
                      papers_without_reviews=empty_papers,
                      reviews_without_codable_text=empty_reviews,
                      sections=dict(sorted(sections.items())), unmapped_fields=dict(sorted(fields.items())))
        if 'year_profile' in provenance:
            report['forums_without_public_official_reviews'] = empty_papers
        if reviewed_papers is not None:
            report.update(requested_papers_with_comments=reviewed_papers, skipped_without_comments=skipped)
        (stage / 'collection.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        stage.rename(destination)
    return report


def normalize_sections(record):
    """Normalize one paper with pseudonymous reviews and a mapping of section names to text."""
    pid = record['paper_id']
    if not isinstance(pid, str) or not re.fullmatch(r'[\w.:-]+', pid) or pid in ('.', '..'):
        raise ValueError(f'Expected a filename-safe paper_id, got {pid!r}')
    for field in ('title', 'abstract'):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f'{pid}: supply a nonempty {field}')
    keywords = record.get('keywords', [])
    if not isinstance(keywords, list) or not all(isinstance(word, str) for word in keywords):
        raise ValueError(f'{pid}: keywords must be a list of strings')
    reviews = record['reviews']
    if not isinstance(reviews, list):
        raise ValueError(f'{pid}: reviews must be a list')
    paper = dict(paper_id=pid, paper_title=record['title'], paper_abstract=record['abstract'],
                 paper_keywords=keywords, num_reviews=len(reviews))
    metadata, raw, comments = [], [], []
    seen = set()
    for review in reviews:
        reviewer = review['reviewer_id']
        short = reviewer.removeprefix('Reviewer_') if isinstance(reviewer, str) else ''
        if not re.fullmatch(r'[\w.:-]+', short) or short in seen:
            raise ValueError(f'{pid}: expected a unique reviewer pseudonym, got {reviewer!r}')
        seen.add(short)
        common = dict(paper_id=pid, reviewer_id=f'Reviewer_{short}', review_id=f'{pid}/{short}')
        for field in ('score', 'confidence'):
            rating = review.get(field)
            if rating is not None and (type(rating) not in (int, float)
                                       or isinstance(rating, float) and not math.isfinite(rating)):
                raise ValueError(f'{pid}/{short}: {field} must be a finite number or null')
        metadata.append(dict(common, reviewer_score=review.get('score'), reviewer_confidence=review.get('confidence')))
        sections = review['sections']
        if not isinstance(sections, dict):
            raise ValueError(f'{pid}/{short}: sections must map names to text')
        count = 0
        omitted = []
        for name, value in sections.items():
            if (not isinstance(name, str) or not name.strip() or re.search(r'[|\r\n]', name)
                    or not isinstance(value, str)):
                raise ValueError(f'{pid}/{short}: invalid review section {name!r}')
            for section, origin, start, end in spans(value, name):
                if section == 'Paper Summary':
                    omitted.append(dict(source_field=name, source_start=start, source_end=end, reason='paper_summary'))
                    continue
                count += 1
                comments.append(dict(common, comment_id=f'C{count}', comment_section=section,
                                     comment_text=value[start:end], source_field=name, source_start=start,
                                     source_end=end, section_origin=origin))
        raw.append(dict(common, source_fields=sections, num_comments=count, omitted_spans=omitted))
    return paper, metadata, raw, comments


def read_sections(stream):
    for number, line in enumerate(stream, 1):
        if line.strip():
            try:
                yield normalize_sections(json.loads(line))
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f'Input row {number}: {exc}') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='JSONL with one paper and its reviews per line')
    parser.add_argument('--output', type=Path, required=True, help='New normalized corpus directory')
    args = parser.parse_args()
    try:
        source = {'kind': 'review-sections-jsonl', 'sha256': file_sha256(args.input)}
        with args.input.open(encoding='utf-8') as stream:
            report = write_corpus(args.output, read_sections(stream), provenance=dict(parser='review-sections-v1', source=source))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(report['rows']))


if __name__ == '__main__':
    main()
