"""Check prompt preparation against the fixed requests and a new ICLR collection."""
import csv
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_prompts import (CORPUS_FILES, DEFAULT_GUIDELINE, build_human_sheet, build_user_message,
                                   load_jsonl, main, make_unique_id, prepare_prompts)
from scripts.corpus_adapter import segment_inventory_sha256
from scripts.gui_coding import prepare_normalized
from scripts.iclr_corpus import write_year
from scripts.iclr_parse import normalize_forum


class PrepareTest(unittest.TestCase):
    def test_fixed_500_both_conditions_reproduce_every_archived_prompt(self):
        with TemporaryDirectory() as tmp:
            combined_comments = b''.join(
                (ROOT / 'Data/main/corpus' / batch / 'segmented_comments.jsonl').read_bytes()
                for batch in ('main', 'batch2'))
            for headers, archive in [('include', 'Data/prompts'), ('remove', 'Data/sensitivity/prompts')]:
                with self.subTest(headers=headers):
                    output = Path(tmp) / headers
                    report = prepare_prompts(output, study_500=True, headers=headers)
                    self.assertEqual(report, json.loads((output / 'run_settings.json').read_bytes()))
                    self.assertEqual(report['headers'], headers)
                    self.assertEqual(report['comment_order'], 'study')
                    self.assertEqual(report['model_instruction_profile'], 'study')
                    self.assertIsNone(report['human_level'])
                    self.assertEqual(report['header_metadata_coverage']['score_and_confidence'], 1955)
                    self.assertEqual(report['counts'], {'papers': 500, 'prompts': 500, 'reviews': 1958,
                                                        'reviews_with_comments': 1955, 'comments': 17654})
                    self.assertEqual((output / 'segmented_comments.jsonl').read_bytes(), combined_comments)
                    manifest = json.loads((output / 'manifest.json').read_bytes())
                    self.assertEqual(len({row['paper_id'] for row in manifest}), 500)
                    expected = {}
                    for batch in ('main', 'batch2'):
                        for path in (ROOT / archive / batch).glob('paper_*.json'):
                            expected[path.stem.removeprefix('paper_')] = path
                    self.assertEqual(set(expected), {row['paper_id'] for row in manifest})
                    for row in manifest:
                        payload = Path(row['prompt_file']).read_bytes()
                        self.assertEqual(payload, expected[row['paper_id']].read_bytes(), row['paper_id'])
                        self.assertEqual(sha256(payload).hexdigest(), row['sha256'])

    def test_annual_adapter_and_literal_score_text_in_model_and_human_materials(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            note = json.loads((ROOT / 'examples/iclr2024.json').read_bytes())
            # The same string occurs both in the author text/review and in constructed headings.
            literal = ' (score: 6, confidence: 3)'
            first = note['notes'][0]
            first['content']['title']['value'] += literal
            first['details']['directReplies'][0]['content']['strengths']['value'] += literal
            note['notes'].append(dict(first, id='Unreviewed', forum='Unreviewed', details={'directReplies': []},
                                      content={'title': 'No comments or abstract.'}))
            notes = root / 'notes.json'
            notes.write_text(json.dumps(note))
            write_year(root, 2024, notes_file=notes)
            corpus = root / '2024'

            for headers in ('include', 'remove'):
                output = root / headers
                sheets = output / 'human'
                args = ['--data-dir', str(corpus), '--prompts-dir', str(output), '--human-dir', str(sheets)]
                if headers == 'remove':
                    args += ['--headers', 'remove']
                with redirect_stdout(StringIO()):
                    main(args)
                settings = json.loads((output / 'run_settings.json').read_bytes())
                self.assertEqual(settings['source'], 'data-dir')
                self.assertEqual(settings['skipped_paper_ids'], ['Unreviewed'])
                self.assertEqual(settings['headers'], headers)
                self.assertEqual(settings['human_level'], 'full')
                self.assertEqual(settings['model_instruction_profile'], 'guideline-grounding-v1')
                self.assertEqual(settings['segment_inventory_sha256'],
                                 segment_inventory_sha256(load_jsonl(corpus / 'segmented_comments.jsonl')))
                self.assertEqual(settings['counts'], {'papers': 2, 'reviews': 1, 'reviews_with_comments': 1,
                                                      'comments': 2, 'prompts': 1})
                self.assertIn('collection_sha256', settings['inputs'][0])
                for name in CORPUS_FILES:
                    self.assertEqual(settings['inputs'][0]['files'][name]['sha256'],
                                     sha256((corpus / name).read_bytes()).hexdigest())
                self.assertEqual((output / 'segmented_comments.jsonl').read_bytes(),
                                 (corpus / 'segmented_comments.jsonl').read_bytes())
                prompt = json.loads((output / 'paper_Demo2024.json').read_bytes())
                markdown = (sheets / 'paper_Demo2024.md').read_text()
                for material in (prompt['user_message'], markdown):
                    heading, = [line for line in material.splitlines() if line.startswith('### Reviewer_')]
                    self.assertEqual(heading.endswith(literal), headers == 'include')
                    self.assertEqual(material.count(literal), 3 if headers == 'include' else 2)
                    self.assertIn("specific detail of the paper, or a comparison with other work", material)
                    self.assertIn("When grounded is yes, briefly identify the evidence in the review", material)
                    self.assertNotIn("only if you deliberated", material)
                with (sheets / 'paper_Demo2024.csv').open() as stream:
                    filled = list(csv.DictReader(stream))
                self.assertEqual([r['comment_id'] for r in filled], prompt['expected_comment_ids'])
                self.assertTrue(all(row['note'] == '' for row in filled))
            before = (root / 'include/paper_Demo2024.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'not empty'):
                prepare_prompts(root / 'include', data_dir=corpus, headers='remove')
            self.assertEqual((root / 'include/paper_Demo2024.json').read_bytes(), before)

    def test_act_only_human_materials_preserve_context_ids_and_model_payload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_year(root, 2024, notes_file=ROOT / 'examples/iclr2024.json')
            corpus = root / '2024'
            for headers in ('include', 'remove'):
                with self.subTest(headers=headers):
                    output = root / headers
                    human = output / 'human'
                    with redirect_stdout(StringIO()):
                        main(['--data-dir', str(corpus), '--prompts-dir', str(output), '--human-dir', str(human),
                              '--human-level', 'act', '--headers', headers])
                    settings = json.loads((output / 'run_settings.json').read_bytes())
                    self.assertEqual(settings['human_level'], 'act')
                    self.assertEqual(settings['headers'], headers)
                    md = (human / 'paper_Demo2024.md').read_text()
                    for field in ('**Keywords:**', 'Identify the paper', 'claim_relevant', 'standard_relevant',
                                  'grounded', '**note:**'):
                        self.assertNotIn(field, md)
                    self.assertIn('**Title:**', md)
                    self.assertIn('**Abstract:**', md)
                    self.assertEqual('score: 6, confidence: 3' in md, headers == 'include')
                    for row in load_jsonl(corpus / 'segmented_comments.jsonl'):
                        self.assertIn(row['comment_text'], md)
                        self.assertIn('[' + row['comment_section'] + ']', md)
                    with (human / 'paper_Demo2024.csv').open(newline='') as stream:
                        reader = csv.DictReader(stream)
                        self.assertEqual(reader.fieldnames, ['paper_id', 'comment_id', 'code'])
                        rows = list(reader)
                    payload = (output / 'paper_Demo2024.json').read_bytes()
                    expected_ids = json.loads(payload)['expected_comment_ids']
                    self.assertEqual([row['comment_id'] for row in rows], expected_ids)
                    self.assertTrue(all(row['code'] == '' and row['paper_id'] == 'Demo2024' for row in rows))
                    self.assertTrue(all(f'**{uid}**' in md for uid in expected_ids))
                    full = root / (headers + '-full')
                    prepare_prompts(full, data_dir=corpus, headers=headers, human_dir=full / 'human')
                    self.assertEqual((full / 'paper_Demo2024.json').read_bytes(), payload)

    def test_validate_inputs_before_publishing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            paper = {'paper_id': 'p', 'paper_title': 'T', 'paper_abstract': 'A'}
            review = {'paper_id': 'p', 'reviewer_id': 'Reviewer_r'}
            comment = {**review, 'comment_id': 'S1', 'comment_section': 'Strength', 'comment_text': 'T'}
            bad_inputs = [
                ([paper, paper], [review], [comment], 'Duplicate paper'),
                ([dict(paper, paper_id='../outside')], [], [], 'Invalid paper ID'),
                ([paper], [review, review], [], 'Duplicate review'),
                ([paper], [review, dict(review, reviewer_id='r')], [], 'Duplicate review'),
                ([paper], [dict(review, paper_id='unknown')], [], 'unknown paper'),
                ([paper], [], [comment], 'unknown review'),
                ([paper], [review], [comment, comment], 'Duplicate prompt comment'),
                ([dict(paper, paper_abstract=' \t\n')], [review], [comment], 'p: .*nonempty abstract'),
                ([paper], [review], [dict(comment, comment_section='A|B')], 'section names'),
                ([paper], [review], [dict(comment, comment_id='two words')], 'invalid local comment'),
                ([paper], [review], [], 'No codable comments'),
            ]
            for papers, reviews, comments, error in bad_inputs:
                with self.subTest(error=error):
                    for name, rows in zip(CORPUS_FILES, (papers, reviews, comments)):
                        (corpus / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
                    out = root / 'experiment'
                    with self.assertRaisesRegex(ValueError, error):
                        prepare_prompts(out, data_dir=corpus, human_dir=root / 'sheets')
                    self.assertFalse(out.exists())
                    self.assertFalse((root / 'sheets').exists())
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                main(['--study-500', '--data-dir', str(corpus)])

    def test_private_abstract_blocks_cli_gui_and_direct_requests(self):
        note = json.loads((ROOT / 'examples/iclr2024.json').read_bytes())['notes'][0]
        note['content']['abstract']['readers'] = ['Private_Group']
        record = normalize_forum(2024, note)
        paper, reviews, _, comments = record
        self.assertEqual(paper['paper_abstract'], '')
        reason = 'Demo2024: a nonempty abstract is required'
        for builder in (build_user_message, build_human_sheet):
            with self.subTest(builder=builder), self.assertRaisesRegex(ValueError, reason):
                builder(paper, reviews, comments)
        with self.assertRaisesRegex(ValueError, reason):
            prepare_normalized(record)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'notes.json'
            source.write_text(json.dumps({'notes': [note]}))
            write_year(root, 2024, notes_file=source)
            error = StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                main(['--data-dir', str(root / '2024'), '--prompts-dir', str(root / 'output'),
                      '--human-dir', str(root / 'sheets')])
            self.assertEqual(caught.exception.code, 1)
            self.assertIn(reason, error.getvalue())
            self.assertFalse((root / 'output').exists())
            self.assertFalse((root / 'sheets').exists())

    def test_source_order_and_partial_headers_in_a_new_annual_collection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            export = json.loads((ROOT / 'examples/iclr2024.json').read_bytes())
            forum = export['notes'][0]
            original = forum['details']['directReplies'][0]
            body = 'Questions:\nWhy this choice?\nStrengths:\n' + '\n'.join(
                f'{i}. Supporting evidence {i}.' for i in range(1, 12))
            contents = [
                {'review': body, 'rating': 0},
                {'review': 'Comment B.', 'confidence': 3},
                {'review': 'Comment C.', 'confidence': ''},
                {'review': 'Comment D.', 'rating': 7, 'confidence': 4},
                {'rating': 7, 'confidence': 4},
            ]
            forum['details']['directReplies'] = [dict(original, id=str(i), content=c) for i, c in enumerate(contents)]
            notes = root / 'notes.json'
            notes.write_text(json.dumps(export))
            write_year(root, 2024, notes_file=notes)
            corpus = root / '2024'
            comments = load_jsonl(corpus / 'segmented_comments.jsonl')
            ids = [make_unique_id(r['reviewer_id'], r['comment_id']) for r in comments]
            self.assertEqual([r['comment_id'] for r in comments[:12]], ['Q1', *(f'S{i}' for i in range(1, 12))])
            reviews = load_jsonl(corpus / 'reviews_metadata.jsonl')
            for headers in ('include', 'remove'):
                prompts = root / headers
                sheets = prompts / 'human'
                settings = prepare_prompts(prompts, data_dir=corpus, headers=headers, human_dir=sheets)
                self.assertEqual(settings['comment_order'], 'source')
                self.assertEqual(settings['header_metadata_coverage'], {
                    'reviews_with_comments': 4, 'score_and_confidence': 1, 'score_only': 1,
                    'confidence_only': 1, 'neither': 1})
                prompt = json.loads((prompts / 'paper_Demo2024.json').read_bytes())
                self.assertEqual(prompt['expected_comment_ids'], ids)
                with (sheets / 'paper_Demo2024.csv').open() as stream:
                    self.assertEqual([r['comment_id'] for r in csv.DictReader(stream)], ids)
                markdown = (sheets / 'paper_Demo2024.md').read_text()
                positions = [markdown.index(f'**{uid}**') for uid in ids]
                self.assertEqual(positions, sorted(positions))
                suffixes = [' (score: 0)', ' (confidence: 3)', '', ' (score: 7, confidence: 4)']
                expected = [f"### {r['reviewer_id']}" + (suffix if headers == 'include' else '')
                            for r, suffix in zip(reviews, suffixes)]
                for material in (prompt['user_message'], markdown):
                    self.assertEqual([s for s in material.splitlines() if s.startswith('### Reviewer_')], expected)

    def test_copied_batches_reproduce_archived_prompts(self):
        batches = json.loads((ROOT / 'Data/corpus_manifest.json').read_bytes())['batches']
        for batch, details in batches.items():
            with self.subTest(batch=batch), TemporaryDirectory() as tmp:
                source = (ROOT / details['papers_path']).parent
                corpus = Path(tmp) / 'copied-corpus'
                corpus.mkdir()
                for filename in CORPUS_FILES:
                    (corpus / filename).write_bytes((source / filename).read_bytes())
                output = Path(tmp) / 'prompts'
                report = prepare_prompts(output, data_dir=corpus)
                self.assertEqual(report['comment_order'], 'study')
                self.assertEqual(report['model_instruction_profile'], 'study')
                for pid in details['paper_ids']:
                    original = ROOT / 'Data/prompts' / batch / f'paper_{pid}.json'
                    self.assertEqual((output / original.name).read_bytes(), original.read_bytes(), pid)

    def test_edited_study_inputs_use_new_instructions(self):
        source = ROOT / 'Data/dev/corpus'
        for edited, field, value, order in [
            ('papers.jsonl', 'paper_abstract', 'An alternative abstract.', 'study'),
            ('reviews_metadata.jsonl', 'reviewer_score', 1, 'study'),
            ('segmented_comments.jsonl', 'comment_text', 'A revised comment.', 'source'),
        ]:
            with self.subTest(edited=edited), TemporaryDirectory() as tmp:
                corpus = Path(tmp) / 'corpus'
                corpus.mkdir()
                for filename in CORPUS_FILES:
                    (corpus / filename).write_bytes((source / filename).read_bytes())
                rows = load_jsonl(corpus / edited)
                rows[0][field] = value
                (corpus / edited).write_text(''.join(json.dumps(row) + '\n' for row in rows))
                report = prepare_prompts(Path(tmp) / 'prompts', data_dir=corpus)
                self.assertEqual(report['comment_order'], order)
                self.assertEqual(report['model_instruction_profile'], 'guideline-grounding-v1')

    def test_guideline_profile_depends_on_archived_bytes_even_at_default_path(self):
        original = DEFAULT_GUIDELINE.read_bytes()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            default, custom = root / 'default.md', root / 'custom.md'
            default.write_bytes(original + b'\nEdited instructions.\n')
            for name, data, profile in [('default', None, 'guideline-grounding-v1'),
                                        ('edited_copy', default.read_bytes(), 'guideline-grounding-v1'),
                                        ('archived_copy', original, 'study')]:
                output = root / name
                args = ['--data-dir', str(ROOT / 'Data/dev/corpus'), '--prompts-dir', str(output)]
                if data is not None:
                    custom.write_bytes(data)
                    args += ['--guideline', str(custom)]
                with patch('scripts.build_prompts.DEFAULT_GUIDELINE', default), redirect_stdout(StringIO()):
                    main(args)
                settings = json.loads((output / 'run_settings.json').read_bytes())
                self.assertEqual(settings['comment_order'], 'study')
                self.assertEqual(settings['model_instruction_profile'], profile)
            for archived in (ROOT / 'Data/prompts/dev').glob('paper_*.json'):
                updated = (root / 'default' / archived.name).read_bytes()
                self.assertIn(b'traceable evidence', updated)
                self.assertEqual(updated, (root / 'edited_copy' / archived.name).read_bytes())
                self.assertEqual(archived.read_bytes(), (root / 'archived_copy' / archived.name).read_bytes())

    def test_allow_empty_output_directory_and_preserve_existing_human_ratings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts, sheets = root / 'prompts', root / 'sheets'
            prompts.mkdir()
            sheets.mkdir()
            source = ROOT / 'Data/dev/corpus'
            prepared = prepare_prompts(prompts, data_dir=source, human_dir=sheets)
            self.assertEqual(prepared['comment_order'], 'study')
            for original in (ROOT / 'Data/prompts/dev').glob('paper_*.json'):
                self.assertEqual((prompts / original.name).read_bytes(), original.read_bytes())
            human_csv = next(sheets.glob('*.csv'))
            human_csv.write_text('completed human ratings\n')
            with self.assertRaisesRegex(ValueError, 'not empty'):
                prepare_prompts(root / 'other', data_dir=source, human_dir=sheets)
            self.assertEqual(human_csv.read_text(), 'completed human ratings\n')
            self.assertFalse((root / 'other').exists())


if __name__ == '__main__':
    unittest.main()
