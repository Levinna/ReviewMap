import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.iclr_corpus import write_year


class CorpusTest(unittest.TestCase):
    def test_input_offsets_provenance_and_existing_output(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            fixture = ROOT / 'examples' / 'iclr2024.json'
            report = write_year(base, 2024, notes_file=fixture)
            self.assertEqual(report['parser'], 'iclr-fields-v3')
            self.assertEqual(report['sections'], {'Strength': 1, 'Weakness': 1})
            self.assertEqual(len(report['source']['sha256']), 64)
            directory = base / '2024'
            source = json.loads((directory / 'raw_reviews.jsonl').read_text())['source_fields']
            for line in (directory / 'segmented_comments.jsonl').read_text().splitlines():
                row = json.loads(line)
                self.assertEqual(source[row['source_field']][row['source_start']:row['source_end']], row['comment_text'])
            with self.assertRaisesRegex(ValueError, 'already exists'):
                write_year(base, 2024, notes_file=fixture)

    def test_interrupted_year_and_reviewless_year(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            note = json.loads((ROOT / 'examples/iclr2024.json').read_text())['notes'][0]
            note['details']['directReplies'].clear()
            def fail(*args, **kwargs):
                yield note
                raise OSError('disconnected')
            with patch('scripts.iclr_corpus.iter_forums', fail), self.assertRaises(OSError):
                write_year(base, 2024)
            self.assertEqual(list(base.iterdir()), [])
            with patch('scripts.iclr_corpus.iter_forums', return_value=iter([note])):
                report = write_year(base, 2024)
            self.assertEqual(report['status'], 'no_codable_comments')
            self.assertEqual(report['forums_without_public_official_reviews'], 1)
            self.assertEqual(report['rows']['segmented_comments.jsonl'], 0)
