import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.corpus_adapter import normalize_sections, write_corpus
from scripts.iclr_corpus import write_year
from scripts.gui_coding import prepare


class AdapterTest(unittest.TestCase):
    def test_free_text_summary_and_combined_evaluations_match_gui(self):
        value = ('Paper Summary: Recap only.\n\nStrengths and Weaknesses:\n'
                 '- Strong theory.\n- Low impact.\nQuestions:\n- What is the baseline?')
        record = dict(paper_id='paper-a', title='Title', abstract='Abstract.', reviews=[
            dict(reviewer_id='Reader1', sections={'Review': value})])
        _, _, raw, comments = normalize_sections(record)
        preview = prepare(record)
        for rows in (comments, preview['comments']):
            self.assertEqual([row['comment_text'] for row in rows],
                             ['- Strong theory.', '- Low impact.', '- What is the baseline?'])
        span, = raw[0]['omitted_spans']
        self.assertEqual(value[span['source_start']:span['source_end']], 'Recap only.')
        self.assertNotIn('Recap only.', preview['prompt'])

    def test_invalid_section_names_and_optional_ratings(self):
        for fields in ({'sections': {'Title|Summary': 's'}}, {'score': True},
                       {'confidence': 'high'}, {'score': float('inf')}):
            review = dict(reviewer_id='Reader1', sections={'Review': 'Original comment.'})
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, 'paper-a/Reader1'):
                normalize_sections(dict(paper_id='paper-a', title='Title', abstract='Abstract.',
                                        reviews=[{**review, **fields}]))

    def test_custom_sections_preserve_text_offsets_and_section_names(self):
        record = dict(paper_id='paper-a', title='Title', abstract='Abstract.', reviews=[
            dict(reviewer_id='Reader1', score=4, sections={'Methods': '- First point.\n- Second point.'})])
        normalized = normalize_sections(record)
        paper, metadata, raw, comments = normalized
        self.assertEqual(paper['num_reviews'], 1)
        self.assertEqual(metadata[0]['reviewer_score'], 4)
        self.assertEqual([row['comment_id'] for row in comments], ['C1', 'C2'])
        for row in comments:
            self.assertEqual(row['comment_section'], 'Methods')
            self.assertEqual(row['comment_text'], raw[0]['source_fields']['Methods'][row['source_start']:row['source_end']])
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'corpus'
            with self.assertRaisesRegex(ValueError, 'Duplicate paper ID'):
                write_corpus(dest, [normalized, normalized], provenance={})
            self.assertFalse(dest.exists())
            write_corpus(dest, [normalized], provenance={})
            self.assertEqual(json.loads((dest / 'collection.json').read_text())['sections'], {'Methods': 2})

    def test_requested_codable_papers_excludes_empty_submissions_and_checks_shortfall(self):
        fixture = Path(__file__).resolve().parents[1] / 'examples/iclr2024.json'
        record = json.loads(fixture.read_text())['notes'][0]
        empty = dict(record, id='Earlier', forum='Earlier', details={'directReplies': []})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'notes.json'
            source.write_text(json.dumps({'notes': [empty, record]}))
            report = write_year(root / 'good', 2024, notes_file=source, reviewed_papers=1)
            self.assertEqual((report['rows']['papers.jsonl'], report['skipped_without_comments']), (1, 1))
            with self.assertRaisesRegex(ValueError, 'found 1'):
                write_year(root / 'short', 2024, notes_file=source, reviewed_papers=2)
            self.assertFalse((root / 'short/2024').exists())
