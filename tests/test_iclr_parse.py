"""Offline annual form fixtures. All paper and review texts below are synthetic."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from aggregate_v2 import coding_key
from build_prompts import build_user_message
from iclr_parse import normalize_forum


def review(content, year=2025, **overrides):
    stem = f'ICLR.cc/{year}/Conference'
    invitation = f'{stem}/Submission1/-/Official_Review'
    if year < 2024:
        invitation = f'{stem}/-/Paper1/Official_Review'
    if year == 2017:
        invitation = 'ICLR.cc/2017/conference/-/paper1/official/review'
    return {'id': 'note001', 'forum': 'paper', 'replyto': 'paper',
            'readers': ['everyone'], 'invitation': invitation,
            'signatures': ['~Named_Person42'], 'content': content, **overrides}


def forum(*reviews):
    return {'id': 'paper', 'readers': ['everyone'], 'content': {
        'title': {'value': 'A public title'}, 'abstract': 'An abstract claiming a result.',
        'keywords': {'value': ['method', 'NLP']}},
        'details': {'directReplies': list(reviews)}}


class IclrParserTest(unittest.TestCase):
    def test_legacy_review_and_marked_subsections(self):
        body = ('The evidence consists of two tests.\r\n\r\n'
                '**Strengths:**\r\n1. Short.\r\n   - A nested point.\r\n'
                '     With a continuation.\r\n\r\nQuestions:\r\nHow many runs?')
        note = forum(review({'review': body, 'rating': '8: Accept', 'confidence': '4: confident'}, 2017))
        paper, meta, raw, comments = normalize_forum(2017, note)
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta[0]['reviewer_score'], 8)
        self.assertEqual(meta[0]['reviewer_confidence'], 4)
        self.assertEqual([row['comment_section'] for row in comments], ['Review', 'Strength', 'Strength', 'Question'])
        self.assertEqual([row['section_origin'] for row in comments], ['field', 'heading', 'heading', 'heading'])
        self.assertTrue(comments[2]['comment_text'].endswith('With a continuation.'))
        for row in comments:
            start, end = row['source_start'], row['source_end']
            self.assertEqual(raw[0]['source_fields'][row['source_field']][start:end], row['comment_text'])
        prompt, ids = build_user_message(paper, meta, comments)
        self.assertEqual(set(ids), {coding_key(c)[1] for c in comments})
        self.assertNotIn('~Named_Person42', prompt)

    def test_other_headings_end_inferred_section_and_unmapped_names_survive(self):
        r = review({'review': '**Strengths:**\n- Good.\n### An aside\nA different point.\n'
                              '**Weaknesses:**\n- Missing.\nOverall:\nThe contribution is useful.'},
                   details={'unmappedFields': ['new_public_form_field']})
        _, _, raw, rows = normalize_forum(2025, forum(r))
        self.assertEqual([r['comment_section'] for r in rows], ['Strength', 'Review', 'Weakness', 'Review'])
        self.assertIn('### An aside', rows[1]['comment_text'])
        self.assertEqual(raw[0]['unmapped_fields'], ['new_public_form_field'])

    def test_2017_weaknesses_suggestions_block_and_inline_review_summary(self):
        # Heading sequence from ICLR 2017 official review SJW_QxMVe.
        for heading in ('Weaknesses/Suggestions:', '**Weaknesses and suggestions:**',
                        'Weaknesses & Suggestions:'):
            with self.subTest(heading=heading):
                value = ('Strengths:\r\n1. Clear design.\r\n' + heading
                         + '\r\n1. Accuracy varies.\r\n2. Please compare costs.\r\n'
                           'Review Summary: The result is promising.\r\nIt needs more evidence.')
                note = forum(review({'review': value}, 2017))
                _, _, _, rows = normalize_forum(2017, note)
                self.assertEqual([(r['comment_id'], r['comment_text']) for r in rows], [
                    ('S1', '1. Clear design.'), ('W1', '1. Accuracy varies.'),
                    ('W2', '2. Please compare costs.'),
                    ('R1', 'The result is promising.\r\nIt needs more evidence.')])
                for row in rows:
                    self.assertEqual(value[row['source_start']:row['source_end']], row['comment_text'])

    def test_explicit_inline_headings_keep_text_and_skip_only_paper_summary(self):
        value = ('**Paper Summary:** A synthetic overview.\n**Strengths**:**Concise.**\n'
                 'Weaknesses and suggestions for future work: a possible follow-up.\n'
                 'The review summary: a technical point.\n**Review Summary:** π is well estimated.')
        _, _, raw, rows = normalize_forum(2017, forum(review({'review': value}, 2017)))
        self.assertEqual([(r['comment_section'], r['comment_text']) for r in rows], [
            ('Strength', '**Concise.**\nWeaknesses and suggestions for future work: a possible follow-up.\n'
                         'The review summary: a technical point.'), ('Review', 'π is well estimated.')])
        span, = raw[0]['omitted_spans']
        self.assertEqual(value[span['source_start']:span['source_end']], 'A synthetic overview.')

    def test_exclude_a_labeled_paper_summary_within_free_text(self):
        value = 'Paper summary:\nAn overview.\n\nStrengths:\nGood design.'
        _, _, raw, rows = normalize_forum(2025, forum(review({'review': value})))
        self.assertEqual([r['comment_text'] for r in rows], ['Good design.'])
        span, = raw[0]['omitted_spans']
        self.assertEqual(value[span['source_start']:span['source_end']], 'An overview.')
        self.assertEqual(raw[0]['source_fields']['review'], value)

    def test_combined_and_unfamiliar_headings_end_only_the_paper_summary(self):
        for label, prefix in [('Strengths and Weaknesses:', 'SW'), ('**Strengths and\r\nWeaknesses:**', 'SW'),
                              ('### Strengths & Weaknesses', 'SW'), ('Pros/Cons:', 'SW'),
                              ('Major concerns:', 'R'), ('Unusual review heading:', 'R'),
                              ('**Further observations**', 'R'), ('## Technical issues', 'R')]:
            with self.subTest(label=label):
                value = ('Paper Summary: Recap only.\r\n\r\n' + label + '\r\n'
                         '- Strong theory.\r\n- Low impact.\r\nQuestions:\r\n- What is the baseline?')
                _, _, raw, rows = normalize_forum(2025, forum(review({'review': value})))
                self.assertEqual([(r['comment_id'], r['comment_text']) for r in rows], [
                    (prefix + '1', '- Strong theory.'), (prefix + '2', '- Low impact.'),
                    ('Q1', '- What is the baseline?')])
                span, = raw[0]['omitted_spans']
                self.assertEqual(value[span['source_start']:span['source_end']], 'Recap only.')
                for row in rows:
                    self.assertEqual(value[row['source_start']:row['source_end']], row['comment_text'])

    def test_summary_continuations_and_inline_headings(self):
        value = ('Summary of the Paper:\nFirst paragraph.\nhttps://example.org\n\n'
                 'The paper describes an approach to the following problem: scarcity.\n- Method: a model.\n'
                 '~~~\nPros/Cons:\n~~~\n**Technical issues:** Evidence is missing.\n'
                 'Strengths/Weaknesses: π is well estimated.')
        _, _, raw, rows = normalize_forum(2025, forum(review({'review': value})))
        self.assertEqual([(r['comment_id'], r['comment_text']) for r in rows], [
            ('R1', 'Evidence is missing.'), ('SW1', 'π is well estimated.')])
        self.assertEqual([value[s['source_start']:s['source_end']] for s in raw[0]['omitted_spans']],
                         ['First paragraph.\nhttps://example.org',
                          'The paper describes an approach to the following problem: scarcity.',
                          '- Method: a model.\n~~~\nPros/Cons:\n~~~'])

    def test_combined_and_main_review_fields(self):
        for year, content, sections in (
                (2022, {'main_review': 'Evidence here.', 'summary_of_the_paper': 'Only context.',
                        'correctness': '4: Correct'}, ['Review']),
                (2023, {'strength_and_weaknesses': 'Short combined assessment.',
                        'clarity_quality_novelty_and_reproducibility': 'The design is clear.',
                        'summary_of_the_review': 'A recap.'},
                 ['Clarity, Quality, Novelty and Reproducibility', 'Strengths and Weaknesses'])):
            with self.subTest(year=year):
                _, _, _, comments = normalize_forum(year, forum(review(content, year)))
                self.assertEqual([c['comment_section'] for c in comments], sections)

    def test_structured_fields_keep_original_unicode_and_literal_code(self):
        text = '짧다.\n- π = 3.\n\n```text\n- code\n\n+ code\n```'
        data = {'strengths': {'value': text}, 'weaknesses': {'value': 'A counterexample.'},
                'questions': {'value': 'Why?'}, 'summary': {'value': 'Summary only.'},
                'soundness': {'value': '2: fair'}, 'overall_recommendation': {'value': '6: good'}}
        paper, meta, raw, comments = normalize_forum(2025, forum(review(data)))
        self.assertEqual(set(raw[0]['source_fields']), {'strengths', 'weaknesses', 'questions'})
        self.assertEqual(meta[0]['reviewer_score'], 6)
        self.assertIsNone(meta[0]['reviewer_confidence'])
        self.assertEqual(paper['num_reviews'], 1)
        self.assertEqual([c['comment_text'] for c in comments if c['comment_section'] == 'Strength'],
                         ['짧다.', '- π = 3.', '```text\n- code\n\n+ code\n```'])
        self.assertEqual(len({c['comment_id'] for c in comments}), 5)

    def test_skip_other_reply_roles_and_private_data(self):
        entries = [review({'review': {'value': 'secret', 'readers': ['Private_Group']},
                           'unfamiliar_field': 'do not publish this text',
                           'strengths': {'value': [], 'readers': ['everyone']},
                           'rating': 'A numerical remark of 8'})]
        for suffix in ('Public_Comment', 'Meta_Review', 'Rebuttal'):
            entries.append(review({'review': 'Excluded'}, id=suffix,
                                  invitation='ICLR.cc/2025/Conference/Submission1/-/' + suffix))
        entries.append(review({'review': 'Excluded'}, id='nested', replyto='other'))
        entries.append(review({'review': 'Excluded'}, id='private', readers=['Private_Group']))
        note = forum(*entries)
        note['content']['abstract'] = {'value': 'secret abstract', 'readers': ['Private_Group']}
        paper, meta, raw, comments = normalize_forum(2025, note)
        self.assertEqual((paper['paper_abstract'], paper['num_reviews'], len(comments)), ('', 1, 0))
        self.assertIsNone(meta[0]['reviewer_score'])
        self.assertEqual(raw[0]['parse_status'], 'no_codable_text')
        self.assertEqual(raw[0]['unmapped_fields'], ['unfamiliar_field'])
        self.assertEqual(raw[0]['nontext_fields'], ['strengths'])
        self.assertEqual(raw[0]['source_fields'], {})
        dump = json.dumps([paper, meta, raw, comments])
        for value in ('~Named', 'secret', 'do not publish', 'Private_Group'):
            self.assertNotIn(value, dump)

    def test_reviewer_keys_stable_for_snapshots(self):
        one, two = review({'review': 'First.'}), review({'review': 'Second.'}, id='note002')
        paper, meta, sources, first = normalize_forum(2025, forum(one, two))
        self.assertEqual(len({r['reviewer_id'] for r in meta}), 2)
        self.assertEqual((paper, meta, sources, first), normalize_forum(2025, forum(two, one)))
        _, _, _, only = normalize_forum(2025, forum(two))
        self.assertEqual(only, [r for r in first if r['review_id'] == 'note002'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            normalize_forum(2025, forum(one, one))
        with self.assertRaisesRegex(ValueError, 'public'):
            normalize_forum(2025, dict(forum(one), readers=['Private_Group']))


if __name__ == '__main__':
    unittest.main()
