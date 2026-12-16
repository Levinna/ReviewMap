"""Normalize public ICLR submissions and official reviews for fresh ReviewMap annotation.

Each comment is an exact slice of raw_rows[*].source_fields[source_field], using
half-open Python Unicode offsets. Comment IDs identify segments in this snapshot.
"""
import hashlib
import re
from collections import Counter

if __package__:
    from .iclr_source import is_official_review
else:
    from iclr_source import is_official_review

# Keys are exact review-form field names after case/space/punctuation normalization.
FIELDS = {
    'strengths': 'Strength', 'weaknesses': 'Weakness', 'questions': 'Question',
    'questions_for_authors': 'Question', 'questions_for_the_authors': 'Question',
    'strength_and_weaknesses': 'Strengths and Weaknesses',
    'strengths_and_weaknesses': 'Strengths and Weaknesses',
    'clarity_quality_novelty_and_reproducibility': 'Clarity, Quality, Novelty and Reproducibility',
    'review': 'Review', 'main_review': 'Review', 'comment': 'Review', 'comments': 'Review',
}
PREFIX = {
    'Strength': 'S', 'Weakness': 'W', 'Question': 'Q', 'Review': 'R',
    'Strengths and Weaknesses': 'SW', 'Clarity, Quality, Novelty and Reproducibility': 'C',
}
HEADINGS = {'strength': 'Strength', 'strengths': 'Strength', 'weakness': 'Weakness',
            'weaknesses': 'Weakness', 'question': 'Question', 'questions': 'Question',
            'questions for the authors': 'Question', 'questions for authors': 'Question'}
WEAKNESS_SUGGESTIONS = re.compile(r'weakness(?:es)?\s*(?:/|&|\band\b)\s*suggestions?')
COMBINED = re.compile(r'(?:strengths?\s*(?:/|&|\band\b)\s*weakness(?:es)?|pros\s*(?:/|&|\band\b)\s*cons)')
COMBINED_LABEL = re.compile(r'^[ \t#*_]*' + COMBINED.pattern + r'(?=[ \t#*_]*(?::|\r?$))', re.I | re.M)
# A general heading ends any inferred Strength/Weakness/Question block.
PAPER_SUMMARY = 'Paper Summary'
GENERAL_HEADINGS = {'summary', 'review', 'review summary', 'summary of the review', 'comments',
                    'general comments', 'detailed comments', 'other comments', 'overall assessment',
                    'overall', 'limitations', 'minor comments', 'major comments',
                    'major concerns', 'minor concerns'}
MARKDOWN_HEADING = re.compile(r'^\s*#{1,6}\s+')
SCORES = ('rating', 'recommendation', 'overall_recommendation', 'overall_rating')
CONFIDENCES = ('confidence', 'reviewer_confidence')
NON_COMMENT = set(SCORES + CONFIDENCES) | {
    'title', 'summary', 'summary_of_the_paper', 'paper_summary', 'summary_of_the_review',
    'soundness', 'presentation', 'contribution', 'correctness',
    'technical_novelty_and_significance', 'empirical_novelty_and_significance',
    'flag_for_ethics_review', 'ethics_review_area', 'details_of_ethics_concerns',
    'code_of_conduct', 'code_of_ethics', 'experience_assessment',
    'review_assessment_checking_correctness_of_experiments',
    'review_assessment_thoroughness_in_paper_reading',
    'review_assessment_checking_correctness_of_derivations_and_theory',
}
BULLET = re.compile(r'^[ \t]*(?:[-+*•]|\(?\d{1,3}[.)])[ \t]+(?=\S)')
FENCE = re.compile(r'^[ \t]*(`{3,}|~{3,})')
FIELD_NAME = re.compile(r'[^a-z0-9]+')


def public(note):
    readers = note.get('readers')
    return isinstance(readers, list) and 'everyone' in readers and not note.get('ddate') and not note.get('nonreaders')


def public_content(note):
    fields = {}
    for name, entry in note.get('content', {}).items():
        if isinstance(entry, dict):
            if entry.get('nonreaders') or ('readers' in entry and not public(entry)):
                continue
            entry = entry.get('value')
        fields[name] = entry
    return fields


def field_key(name):
    return FIELD_NAME.sub('_', name.lower()).strip('_')


def numeric_header(fields, names):
    for name in names:
        value = fields.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str):
            match = re.match(r'^\s*(\d{1,2})(?=\s*(?:$|[:(.\-–—]))', value)
            if match:
                return int(match[1])
    return None


def review_heading(line, field_section, *, after_summary=False):
    """Return the section and the start of any text after an explicit heading."""
    title, colon, remainder = line.partition(':')
    title = title.strip().strip('#').strip()
    emphasized = any(title.startswith(mark) and title.endswith(mark) for mark in ('**', '__'))
    # A Markdown label can close before or after the colon: **Summary**: / **Summary:**
    for marker in ('**', '__', '*', '_'):
        if title.startswith(marker) and not title.endswith(marker) and remainder.startswith(marker):
            remainder = remainder[len(marker):]
            break
    title = title.strip('*_').strip().casefold()
    if title in ('paper summary', 'summary of the paper'):
        section = PAPER_SUMMARY
    elif title in GENERAL_HEADINGS:
        section = field_section
    elif COMBINED.fullmatch(title):
        section = 'Strengths and Weaknesses'
    elif WEAKNESS_SUGGESTIONS.fullmatch(title):
        section = 'Weakness'
    else:
        section = HEADINGS.get(title)
    # A new label must end the excluded summary even on an unfamiliar review form.
    # Keep the form's own section and do not turn the label into a separate comment.
    if section is None and after_summary and title and not BULLET.match(line):
        # Plain inline labels are ambiguous. Limit them to short phrases and
        # distinguish them from URLs and colons embedded in ordinary prose.
        label = (colon and title[0].isalpha() and not remainder.startswith('//')
                 and (not remainder.strip() or
                      (len(title.split()) <= 6 and re.fullmatch(r"[\w \t/&()'’+,-]+", title))))
        if MARKDOWN_HEADING.match(line) or emphasized or label:
            section = field_section
    if section is not None:
        return section, len(line) - len(remainder.lstrip())
    return None


def spans(value, section):
    """Split list items (including nested items) and paragraphs, retaining preambles."""
    active_section, origin = section, 'field'
    free_text = section in ('Review', 'Strengths and Weaknesses')
    if free_text:
        # Join wrapped labels such as "Strengths and\nWeaknesses" for recognition.
        # One space per newline character keeps offsets into the original text valid.
        value = COMBINED_LABEL.sub(lambda m: re.sub(r'[\r\n]', ' ', m[0]), value)
    start = end = None
    fence = None
    offset = 0
    for line in value.splitlines(keepends=True):
        body = line.rstrip('\r\n')
        marker = FENCE.match(body)
        heading = None
        if free_text and not fence:
            heading = review_heading(body, section, after_summary=active_section == PAPER_SUMMARY)
        general_heading = not heading and not fence and free_text and MARKDOWN_HEADING.match(body)
        if not fence and (heading or general_heading or not body.strip() or BULLET.match(body)):
            if start is not None:
                yield active_section, origin, start, end
                start = end = None
        if heading:
            active_section, content_start = heading
            origin = 'heading'
            if content_start < len(body):
                start = offset + content_start
                end = offset + len(body.rstrip())
        elif fence or body.strip():
            if general_heading:
                # Preserve an unfamiliar heading as text and return to its form field.
                active_section, origin = section, 'field'
            if body.strip():
                if start is None:
                    start = offset + len(body) - len(body.lstrip())
                end = offset + len(body.rstrip())
            if marker:
                token = marker[1]
                if fence is None:
                    fence = token
                elif fence and token.startswith(fence) and not body[marker.end():].strip():
                    fence = None
        offset += len(line)
    if start is not None:
        yield active_section, origin, start, end


def normalize_forum(year, note):
    """Return (paper, review metadata, public coding-source fields, segmented comments)."""
    if not public(note):
        raise ValueError('A publicly readable, active submission is required.')
    paper_id = note['id']
    content = public_content(note)
    keywords = content.get('keywords', [])
    if isinstance(keywords, str):
        keywords = [item.strip() for item in keywords.split(',') if item.strip()]
    paper = {'paper_id': paper_id, 'paper_title': content.get('title') or '',
             'paper_abstract': content.get('abstract') or '',
             'paper_keywords': [k for k in keywords if isinstance(k, str)] if isinstance(keywords, list) else [],
             'year': year, 'num_reviews': 0}
    metadata, raw_rows, comments = [], [], []
    seen = set()
    replies = note['details']['directReplies']
    for review in sorted(replies, key=lambda row: row.get('id', '')):
        if not (public(review) and is_official_review(year, review)
                and review.get('replyto') == paper_id and review.get('forum') == paper_id):
            continue
        review_id = review.get('id')
        if not review_id or review_id in seen:
            raise ValueError(f'Missing or duplicate official review ID in forum {paper_id}')
        seen.add(review_id)
        digest = hashlib.sha256(review_id.encode('utf-8')).hexdigest()[:24]
        common = {'paper_id': paper_id, 'reviewer_id': f'Reviewer_{digest}', 'review_id': review_id}
        fields = public_content(review)
        normalized = {field_key(name): value for name, value in fields.items()}
        metadata.append({**common, 'reviewer_score': numeric_header(normalized, SCORES),
                         'reviewer_confidence': numeric_header(normalized, CONFIDENCES)})
        source_fields, nontext, omitted = {}, [], []
        unmapped = set((review.get('details') or {}).get('unmappedFields', []))
        counts = Counter()
        for name in sorted(fields):
            key, value = field_key(name), fields[name]
            if key not in FIELDS:
                if key not in NON_COMMENT:
                    unmapped.add(name)
                continue
            if not isinstance(value, str):
                nontext.append(name)
                continue
            source_fields[name] = value
            for section, origin, start, end in spans(value, FIELDS[key]):
                if section == PAPER_SUMMARY:
                    omitted.append({'source_field': name, 'source_start': start,
                                    'source_end': end, 'reason': 'explicit_paper_summary'})
                    continue
                counts[section] += 1
                comments.append({**common, 'comment_id': f'{PREFIX[section]}{counts[section]}',
                                 'comment_section': section, 'comment_text': value[start:end],
                                 'source_field': name, 'source_start': start, 'source_end': end,
                                 'section_origin': origin})
        raw_rows.append({**common, 'source_fields': source_fields, 'unmapped_fields': sorted(unmapped),
                         'nontext_fields': nontext, 'omitted_spans': omitted, 'num_comments': sum(counts.values()),
                         'parse_status': 'parsed' if counts else 'no_codable_text'})
    paper['num_reviews'] = len(metadata)
    return paper, metadata, raw_rows, comments
