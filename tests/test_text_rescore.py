"""Input contract tests use artificial fixtures, not fabricated study outcomes."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rescore_primary_text import load_bundle, sha


class TextInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.contexts = [{'context_sha256': sha('test evidence'), 'text': 'test evidence'}]
        self.queries = {'test-query': 'fixture question'}
        self.answer = {'arm': 'fixture', 'packet_id': 'test-packet', 'query_id': 'test-query',
                       'task': 'task2', 'condition': 'available',
                       'selected_context_ids': [sha('test evidence')],
                       'raw_answer': 'test answer', 'final_answer': 'test answer',
                       'raw_sha256': sha('test answer'), 'final_sha256': sha('test answer')}
        self.answers = [self.answer]
        self.expected = [{k: self.answer[k] for k in ('arm', 'packet_id', 'query_id', 'task', 'condition')}]

    def execute(self):
        for name, data in [('answers', self.answers), ('contexts', self.contexts), ('queries', self.queries)]:
            (self.folder / (name + '.json.gz')).write_bytes(gzip.compress(json.dumps(data).encode()))
        return load_bundle(self.folder, self.expected)

    def test_exact_inputs(self):
        usable, _, _, missing = self.execute()
        self.assertEqual(len(usable), 1)
        self.assertEqual(missing, [])

    def test_changed_evidence_rejected(self):
        self.contexts[0]['text'] = 'different evidence'
        with self.assertRaises(ValueError):
            self.execute()

    def test_changed_answer_rejected(self):
        self.answer['final_answer'] = 'different answer'
        with self.assertRaises(ValueError):
            self.execute()

    def test_missing_evidence_is_not_substituted(self):
        self.contexts = []
        usable, _, _, missing = self.execute()
        self.assertEqual(len(usable), 0)
        self.assertEqual(len(missing), 1)

    def test_held_answer_is_not_an_empty_answer(self):
        self.answer.pop('raw_answer')
        usable, _, _, missing = self.execute()
        self.assertEqual(len(usable), 0)
        self.assertIn('raw_answer', missing[0]['missing'])

    def test_missing_query_is_reported(self):
        self.queries = {}
        self.assertIn('query_text', self.execute()[3][0]['missing'])

    def test_duplicate_identity_rejected(self):
        self.answers.append(dict(self.answer))
        with self.assertRaises(ValueError):
            self.execute()

    def test_empty_observed_answer_is_preserved(self):
        self.answer.update(raw_answer='', final_answer='', raw_sha256=sha(''), final_sha256=sha(''))
        self.assertEqual(len(self.execute()[0]), 1)

    def test_source_offset_recipe_reconstructs_exact_answer(self):
        self.answer.pop('raw_answer')
        self.answer['raw_recipe'] = [{'source': sha('test evidence'), 'start': 0, 'end': 4, 'transform': 'identity'},
                                     {'literal': ' answer'}]
        self.assertEqual(self.execute()[0][0]['raw_answer'], 'test answer')

    def test_source_offset_recipe_rejects_changed_output(self):
        self.answer.pop('raw_answer')
        self.answer['raw_recipe'] = [{'source': sha('test evidence'), 'start': 0, 'end': 4, 'transform': 'upper'},
                                     {'literal': ' answer'}]
        with self.assertRaises(ValueError):
            self.execute()


if __name__ == '__main__':
    unittest.main()
