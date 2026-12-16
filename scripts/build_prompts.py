"""
Build annotation prompts — one prompt per paper containing all its reviews.

Prepare the fixed study sample with --study-500 or a normalized corpus with --data-dir.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from .corpus_adapter import segment_inventory_sha256
else:
    from corpus_adapter import segment_inventory_sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GUIDELINE = ROOT / 'Data/guidelines/annotation_guideline.md'
# Identify the guideline used in the archived requests even if the default file is edited.
STUDY_GUIDELINE_SHA256 = '499fe6723dcec89777c628cc90c3506f9b3438256ba10e93a1bed20f5a66bc80'
CORPUS_FILES = ('papers.jsonl', 'reviews_metadata.jsonl', 'segmented_comments.jsonl')
GROUNDING_RULE = ("For CAL, use yes when the reviewer's text gives traceable evidence for the value judgment. "
                  "Evidence can be the reviewer's assessment, a specific detail of the paper, or a comparison "
                  "with other work. Naming the feature being judged is insufficient. Use no otherwise. "
                  "For ASM and FLAG use NA.")
NOTE_RULE = ("When grounded is yes, briefly identify the evidence in the review. "
             "Also record any secondary function you considered when choosing the act. "
             "Leave the note blank when neither applies.")


def load_jsonl(path):
    rows, _ = read_source(path)
    return rows


def read_source(path):
    digest = sha256()
    rows = []
    with Path(path).open('rb') as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected a JSON object')
            except ValueError as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc
            rows.append(row)
    return rows, digest.hexdigest()


def build_system_message(guideline_text):
    return (
        "You are an annotation assistant for a peer review analysis study. "
        "Your task is to classify each review comment according to the coding scheme "
        "described in the Annotation Guideline below.\n\n"
        "The framework distinguishes between:\n"
        "- ASM (Assessment): comments that evaluate whether something in the paper is true, adequate, or met\n"
        "- CAL (Calibration): comments that calibrate the contribution's novelty, significance, or venue fit\n\n"
        "ASM and CAL are the two coding categories. Use FLAG only if genuinely uncertain.\n\n"
        "IMPORTANT: Output ONLY the requested output. Do not include any thinking, reasoning, or explanation.\n\n"
        f"<annotation_guideline>\n{guideline_text}\n</annotation_guideline>"
    )


def reviewer_short(reviewer_id):
    """Extract short ID from reviewer_id. e.g. 'Reviewer_BY7t' -> 'BY7t'."""
    if reviewer_id.startswith('Reviewer_'):
        return reviewer_id[len('Reviewer_'):]
    return reviewer_id


def make_unique_id(reviewer_id, comment_id):
    """Create reviewer-unique comment ID. e.g. Reviewer_BY7t, S1 -> BY7t_S1."""
    return f"{reviewer_short(reviewer_id)}_{comment_id}"


def available_header_fields(meta):
    fields = {}
    for name in ('score', 'confidence'):
        value = meta.get('reviewer_' + name)
        if value is not None and str(value).strip():
            fields[name] = value
    return fields


def reviewer_heading(reviewer_id, meta, headers):
    if headers == 'remove':
        return f"### {reviewer_id}\n\n"
    if headers != 'include':
        raise ValueError("headers must be 'include' or 'remove'")
    summary = ', '.join(f'{name}: {value}' for name, value in available_header_fields(meta).items())
    suffix = f' ({summary})' if summary else ''
    return f"### {reviewer_id}{suffix}\n\n"


def reviewer_groups(comments, study_order):
    if study_order:
        # Historical prompts sorted IDs as strings, including S10 before S2.
        sections = {'Strength': 0, 'Weakness': 1, 'Question': 2}
        comments = sorted(comments, key=lambda c: (c['reviewer_id'], sections.get(c['comment_section'], 9),
                                                   c['comment_id']))
    return groupby(comments, key=lambda c: c['reviewer_id'])


def require_abstracts(papers):
    missing = [p['paper_id'] for p in papers
               if not isinstance(p.get('paper_abstract'), str) or not p['paper_abstract'].strip()]
    if missing:
        raise ValueError(f"{', '.join(missing)}: a nonempty abstract is required for annotation. "
                         "Supply the abstract or exclude the affected papers before preparing prompts.")


def build_user_message(paper, reviews_meta, comments, headers='include', *, study_order=False, study_instructions=None):
    """Build one user message, optionally replaying the study's ordering and instructions."""
    require_abstracts([paper])
    reviewer_meta = {rm['reviewer_id']: rm for rm in reviews_meta}

    # Paper info section
    keywords = ', '.join(paper.get('paper_keywords', [])) if paper.get('paper_keywords') else ''
    msg = (
        "## Paper Information\n\n"
        f"**Title:** {paper['paper_title']}\n"
        f"**Abstract:** {paper['paper_abstract']}\n"
        f"**Keywords:** {keywords}\n\n"
        "## Step 1: Identify the paper's main claims\n\nRead the abstract above and list the paper's main claims (2-4 claims). Extract each claim as a direct quote from the abstract — do not paraphrase or rewrite. A \"claim\" is any property the paper explicitly asserts — including descriptive assertions, not only experimental results.\n\n"
        "## Step 2: Code each comment\n\nThe comments below have already been segmented. Do NOT re-segment them. Code each comment exactly as given.\n\n"
    )

    # Reviewer sections
    expected_ids = []
    for reviewer_id, reviewer_comments in reviewer_groups(comments, study_order):
        meta = reviewer_meta.get(reviewer_id, {})
        msg += reviewer_heading(reviewer_id, meta, headers)
        msg += "| comment_id | section | text |\n"
        msg += "|------------|---------|------|\n"

        for c in reviewer_comments:
            uid = make_unique_id(reviewer_id, c['comment_id'])
            # Escape pipe characters in text for markdown table
            text = c['comment_text'].replace('|', '\\|').replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
            msg += f"| {uid} | {c['comment_section']} | \"{text}\" |\n"
            expected_ids.append(uid)

        msg += "\n"

    # Output format example uses the unique ID format
    msg += (
        "## Output Format\n\n"
        "### Claims\n"
        "1. [claim 1]\n"
        "2. [claim 2]\n"
        "...\n\n"
        "### Coding Results\n\n"
        "| comment_id | code | claim_relevant | standard_relevant | grounded | note |\n"
        "|------------|------|----------------|-------------------|----------|------|\n"
        "Rules for the table:\n"
        "- comment_id: use exactly the IDs from the input table above\n"
        "- code: ASM, CAL, or FLAG (if genuinely uncertain)\n"
        "- claim_relevant: yes or no if code is ASM (does it evaluate a specific claim?), otherwise NA\n"
        "- standard_relevant: yes or no if code is ASM (does it evaluate a field-wide standard?), otherwise NA\n"
    )
    if study_instructions is None:
        study_instructions = study_order
    if study_instructions:
        msg += (
            "- grounded: yes or no if code is CAL (does the calibration reference a specific assessment?), otherwise NA\n"
            "- note: brief explanation only if you deliberated between codes, otherwise leave blank\n"
        )
    else:
        msg += f"- grounded: {GROUNDING_RULE}\n- note: {NOTE_RULE}\n"

    return msg, expected_ids


def build_human_sheet(paper, reviews_meta, comments, headers='include', *, study_order=False, human_level='full'):
    """Prepare an independent reader's act-only or full annotation materials."""
    require_abstracts([paper])
    reviewer_meta = {rm['reviewer_id']: rm for rm in reviews_meta}
    md = (
        f"# Annotation Sheet — {paper['paper_id']}\n\n"
        f"**Title:** {paper['paper_title']}\n\n"
        f"**Abstract:** {paper['paper_abstract']}\n\n"
    )
    if human_level == 'act':
        md += (
            "Use the abstract and the review context below. Assign one act to each supplied comment. "
            "Use ASM when the reviewer assesses claim support or scholarly standards, CAL when the reviewer "
            "judges novelty, significance, or venue fit, and FLAG when you cannot determine the main function. "
            "For a mixed comment, choose its dominant evaluative function.\n\n"
        )
        answer_line = "- **code:**\n\n"
    elif human_level == 'full':
        keywords = ', '.join(paper.get('paper_keywords') or [])
        md += (
            f"**Keywords:** {keywords}\n\n"
            "## Step 1: Identify the paper's main claims\n\n"
            "Use the supplied abstract as the source for this assignment. List 2–4 claims by quoting "
            "the abstract directly. Include descriptive assertions as well as experimental results.\n\n"
            "1. \n2. \n3. \n4. \n\n"
            "## Step 2: Code each comment\n\n"
            "Assign the dominant evaluative act to every supplied comment and fill in its applicable attributes.\n\n"
        )
        answer_line = ("- **code:** &emsp; - **claim_relevant:** &emsp; - **standard_relevant:** "
                       "&emsp; - **grounded:** &emsp; - **note:**\n\n")
    else:
        raise ValueError("human_level must be 'act' or 'full'")

    # Reviewer sections
    expected_ids = []
    for reviewer_id, reviewer_comments in reviewer_groups(comments, study_order):
        meta = reviewer_meta.get(reviewer_id, {})
        md += reviewer_heading(reviewer_id, meta, headers)

        for c in reviewer_comments:
            uid = make_unique_id(reviewer_id, c['comment_id'])
            md += f"**{uid}** [{c['comment_section']}]\n\n"
            md += f"> {c['comment_text']}\n\n"
            md += answer_line
            expected_ids.append(uid)

    if human_level == 'full':
        md += (
            "---\n\n"
            "## Coding Reference\n\n"
            "- **code:** ASM / CAL / FLAG\n"
            "- **claim_relevant:** yes / no (if ASM, otherwise NA)\n"
            "- **standard_relevant:** yes / no (if ASM, otherwise NA)\n"
            f"- **grounded:** {GROUNDING_RULE}\n"
            f"- **note:** {NOTE_RULE}\n"
        )

    return md, expected_ids


def read_corpus(data_dir, study_500):
    """Read the requested population in source order, recording the files actually read."""
    if study_500 == (data_dir is not None):
        raise ValueError("Choose exactly one of study_500 and data_dir")
    batches = {}
    if study_500:
        batches = json.loads((ROOT / 'Data/corpus_manifest.json').read_bytes())['batches']
        directories = [(ROOT / batches[name]['papers_path']).parent for name in ('main', 'batch2')]
    else:
        directories = [Path(data_dir)]

    papers, reviews, comments = [], [], []
    inputs = []
    for directory in directories:
        files = {}
        for filename, combined in zip(CORPUS_FILES, (papers, reviews, comments)):
            rows, digest = read_source(directory / filename)
            if study_500:
                batch = batches[directory.name]
                if filename == 'papers.jsonl' and [r.get('paper_id') for r in rows] != batch['paper_ids']:
                    raise ValueError(f'{directory}: study paper IDs differ from the released membership')
                if filename == 'segmented_comments.jsonl' and len(rows) != batch['comment_count']:
                    raise ValueError(f'{directory}: study comment count differs from the release')
            files[filename] = {'rows': len(rows), 'sha256': digest}
            combined.extend(rows)
        source = str(directory.relative_to(ROOT)) if study_500 else str(directory)
        entry = {'directory': source, 'files': files}
        if (directory / 'collection.json').is_file():
            entry['collection_sha256'] = sha256((directory / 'collection.json').read_bytes()).hexdigest()
        inputs.append(entry)
    if study_500 and len(papers) != 500:
        raise ValueError('The released study sample must contain 500 papers')
    return papers, reviews, comments, inputs


def corpus_indexes(papers, reviews, comments):
    papers_by_id = {}
    for row in papers:
        pid = row.get('paper_id')
        if (not isinstance(pid, str) or not pid.strip() or pid in ('.', '..')
                or any(c in '/\\' or ord(c) < 32 for c in pid)):
            raise ValueError(f'Invalid paper ID for a prompt filename: {pid!r}')
        if pid in papers_by_id:
            raise ValueError(f'Duplicate paper ID: {pid}')
        papers_by_id[pid] = row
        if not all(isinstance(row.get(k), str) for k in ('paper_title', 'paper_abstract')):
            raise ValueError(f'{pid}: paper_title and paper_abstract must be strings')
        keywords = row.get('paper_keywords')
        if keywords is not None and (not isinstance(keywords, list) or
                                     not all(isinstance(k, str) for k in keywords)):
            raise ValueError(f'{pid}: paper_keywords must be a list of strings')

    by_paper = defaultdict(list)
    review_keys = {}
    for row in reviews:
        pid, reviewer = row.get('paper_id'), row.get('reviewer_id')
        if not isinstance(pid, str) or pid not in papers_by_id:
            raise ValueError(f'Review references unknown paper: {pid!r}')
        if not isinstance(reviewer, str) or not re.fullmatch(r'[^|\s\x00-\x1f\x7f]+', reviewer_short(reviewer)):
            raise ValueError(f'{pid}: invalid reviewer ID {reviewer!r}')
        key = (pid, reviewer_short(reviewer))
        if key in review_keys:
            raise ValueError(f'Duplicate review metadata: {(pid, reviewer)}')
        review_keys[key] = reviewer
        by_paper[pid].append(row)

    grouped_comments = defaultdict(list)
    seen = set()
    for row in comments:
        pid, reviewer, cid = (row.get(k) for k in ('paper_id', 'reviewer_id', 'comment_id'))
        if (not isinstance(pid, str) or not isinstance(reviewer, str)
                or review_keys.get((pid, reviewer_short(reviewer))) != reviewer):
            raise ValueError(f'Comment references unknown review: {(pid, reviewer)}')
        if not isinstance(cid, str) or not re.fullmatch(r'[^_|\s\x00-\x1f\x7f]+', cid):
            raise ValueError(f'{pid}: invalid local comment ID {cid!r}')
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ('comment_section', 'comment_text')):
            raise ValueError(f'{pid}/{reviewer}/{cid}: missing comment section or text')
        if re.search(r'[|\r\n]', row['comment_section']):
            raise ValueError(f'{pid}/{reviewer}/{cid}: section names must be single Markdown table cells')
        key = (pid, make_unique_id(reviewer, cid))
        if key in seen:
            raise ValueError(f'Duplicate prompt comment ID: {key}')
        seen.add(key)
        grouped_comments[pid].append(row)
    require_abstracts(papers_by_id[pid] for pid in grouped_comments)
    return by_paper, grouped_comments


@contextmanager
def staged_directories(prompts_dir, human_dir):
    """Publish completed prompt/sheet directories, accepting new or empty destinations."""
    destinations = [Path(prompts_dir).resolve()]
    if human_dir is not None:
        destinations.append(Path(human_dir).resolve())
    roots = [p for p in dict.fromkeys(destinations) if not any(r in p.parents for r in destinations)]
    with ExitStack() as stack:
        stages = {}
        for root in roots:
            if root.exists() and (not root.is_dir() or any(root.iterdir())):
                raise ValueError(f'Output already exists and is not empty: {root}')
            root.parent.mkdir(parents=True, exist_ok=True)
            stages[root] = Path(stack.enter_context(TemporaryDirectory(prefix='.reviewmap-', dir=root.parent)))
        paths = []
        for dest in destinations:
            root = next(r for r in roots if dest.is_relative_to(r))
            stage = stages[root] / dest.relative_to(root)
            stage.mkdir(parents=True, exist_ok=True)
            paths.append(stage)
        yield paths[0], paths[-1] if human_dir is not None else None
        # Publish the runner manifest only after any separately located human sheets.
        published = []
        try:
            for root in reversed(roots):
                stages[root].rename(root)
                published.append(root)
        except OSError:
            for root in reversed(published):
                root.rename(stages[root])
            raise


def build_prompt(paper, reviews, comments, system_message, headers='include', *, study_order=False, study_instructions=None):
    """Build the complete runner payload for one paper with its pre-segmented comments."""
    if study_instructions is None:
        study_instructions = study_order
    message, ids = build_user_message(paper, reviews, comments, headers, study_order=study_order,
                                      study_instructions=study_instructions)
    if not study_instructions:
        system_message += ("\n\nFor this assignment, use the supplied abstract as the source for paper "
                           "claims. Use the reviewer's text for evidence supporting a calibration.")
    if any(c['comment_section'] not in ('Strength', 'Weakness', 'Question') for c in comments):
        system_message += (
            "\n\nCoding unit for this review form: apply the guideline's codes to every "
            "labeled row in the input, including free-text and combined sections. "
            "Treat the section names as source context and preserve the supplied comment IDs."
        )
    return {'paper_id': paper['paper_id'], 'system_message': system_message,
            'user_message': message, 'num_comments': len(comments), 'expected_comment_ids': ids}


def study_profiles(source):
    """Preserve ordering for released segments and the historical instructions for unchanged inputs."""
    provenance = json.loads((ROOT / 'Data/PROVENANCE.json').read_bytes())
    hashes = {name: info['sha256'] for name, info in source['files'].items()}
    for batch in provenance['prompt_input_sha256'].values():
        if hashes['segmented_comments.jsonl'] == batch['segmented_comments.jsonl']:
            return True, hashes == batch
    return False, False


def header_coverage(reviews, codable_review_ids):
    counts = dict.fromkeys(('score_and_confidence', 'score_only', 'confidence_only', 'neither'), 0)
    for row in reviews:
        if (row['paper_id'], row['reviewer_id']) in codable_review_ids:
            fields = available_header_fields(row)
            if len(fields) == 2:
                counts['score_and_confidence'] += 1
            elif fields:
                counts[next(iter(fields)) + '_only'] += 1
            else:
                counts['neither'] += 1
    return {'reviews_with_comments': len(codable_review_ids), **counts}


def prepare_prompts(prompts_dir, *, study_500=False, data_dir=None, headers='include',
                    human_dir=None, human_level='full', guideline=DEFAULT_GUIDELINE):
    """Prepare a single collection for model annotation, human validation, and aggregation."""
    if headers not in ('include', 'remove'):
        raise ValueError("headers must be 'include' or 'remove'")
    if human_level not in ('act', 'full'):
        raise ValueError("human_level must be 'act' or 'full'")
    if human_level == 'act' and human_dir is None:
        raise ValueError('Choose --human-dir for the act-only reading sheets')
    guideline_bytes = Path(guideline).read_bytes()
    guideline_sha256 = sha256(guideline_bytes).hexdigest()
    guideline_text = guideline_bytes.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n')
    system_message = build_system_message(guideline_text)
    papers, reviews, comments, inputs = read_corpus(data_dir, study_500)
    study_order, study_instructions = (True, True) if study_500 else study_profiles(inputs[0])
    study_instructions = study_instructions and guideline_sha256 == STUDY_GUIDELINE_SHA256
    reviews_by_paper, comments_by_paper = corpus_indexes(papers, reviews, comments)
    if not comments:
        raise ValueError('No codable comments in the selected corpus')

    human_fields = ['code']
    if human_level == 'full':
        human_fields.extend(['claim_relevant', 'standard_relevant', 'grounded', 'note'])
    blank_answers = [''] * len(human_fields)
    manifest, skipped = [], []
    with staged_directories(prompts_dir, human_dir) as (stage, sheets):
        for paper in papers:
            pid = paper['paper_id']
            if pid not in comments_by_paper:
                skipped.append(pid)
                continue
            rows = comments_by_paper[pid]
            metadata = reviews_by_paper[pid]
            prompt = build_prompt(paper, metadata, rows, system_message, headers, study_order=study_order,
                                  study_instructions=study_instructions)
            filename = f'paper_{pid}.json'
            data = json.dumps(prompt, ensure_ascii=False, indent=2).encode('utf-8')
            (stage / filename).write_bytes(data)
            manifest.append({'paper_id': pid, 'num_comments': len(rows),
                             'prompt_file': str(Path(prompts_dir) / filename), 'sha256': sha256(data).hexdigest()})

            if sheets is not None:
                markdown, ids = build_human_sheet(paper, metadata, rows, headers,
                                                  study_order=study_order, human_level=human_level)
                (sheets / f'paper_{pid}.md').write_text(markdown, encoding='utf-8')
                with (sheets / f'paper_{pid}.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['paper_id', 'comment_id', *human_fields])
                    writer.writerows([pid, uid, *blank_answers] for uid in ids)

        with (stage / 'segmented_comments.jsonl').open('w', encoding='utf-8') as stream:
            for row in comments:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        codable_review_ids = {(r['paper_id'], r['reviewer_id']) for r in comments}
        settings = {
            'source': 'study-500' if study_500 else 'data-dir', 'headers': headers,
            'comment_order': 'study' if study_order else 'source',
            'model_instruction_profile': 'study' if study_instructions else 'guideline-grounding-v1',
            'human_level': human_level if sheets is not None else None,
            'segment_inventory_sha256': segment_inventory_sha256(comments),
            'header_metadata_coverage': header_coverage(reviews, codable_review_ids),
            'inputs': inputs, 'guideline_sha256': guideline_sha256,
            'counts': {'papers': len(papers), 'reviews': len(reviews),
                       'reviews_with_comments': len(codable_review_ids),
                       'comments': len(comments), 'prompts': len(manifest)},
            'skipped_paper_ids': skipped,
        }
        for filename, content in [('manifest.json', manifest), ('run_settings.json', settings)]:
            (stage / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf-8')
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--study-500', action='store_true', help='Use all 500 fixed study papers as one corpus')
    source.add_argument('--data-dir', type=Path, help='Normalized corpus containing ' + ', '.join(CORPUS_FILES))
    parser.add_argument('--guideline', type=Path, default=DEFAULT_GUIDELINE, help='Annotation guideline in Markdown')
    parser.add_argument('--headers', choices=('include', 'remove'), default='include',
                        help='Include or remove reviewer score and confidence in model and human headings')
    parser.add_argument('--prompts-dir', type=Path, default=Path('prompts'), help='New or empty output directory')
    parser.add_argument('--human-dir', type=Path, help='Optional output for human Markdown sheets and blank CSVs')
    parser.add_argument('--human-level', choices=('act', 'full'), default='full',
                        help='Request act labels only or the full coding scheme on human sheets (default: full)')
    args = parser.parse_args(argv)
    try:
        settings = prepare_prompts(**vars(args))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    counts = settings['counts']
    print(f"Built {counts['prompts']} prompts ({counts['comments']} total comments) in {args.prompts_dir}")
    if settings['skipped_paper_ids']:
        print(f"Skipped {len(settings['skipped_paper_ids'])} papers without comments; see run_settings.json")
    if args.human_dir:
        print(f"Human annotation sheets saved to {args.human_dir}")


if __name__ == '__main__':
    main()
