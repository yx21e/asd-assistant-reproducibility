"""Protect diagnostic inputs, non-imputation and versioned acquisition."""
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from acquire_primary_evidence import preprint_with_pmc_keywords
from rescore_new_question_text import METRICS, compare_scores, expected_rows
from rescore_development_text import load
from verify_new_question_release import verify
from replay_new_question_diagnostic import verify as verify_statistics


class DiagnosticScope(unittest.TestCase):
    def test_all_conditions_preserved(self):
        rows = expected_rows()
        self.assertEqual(len(rows), 128)
        self.assertEqual(len({r['example_id'] for r in rows}), 32)
        self.assertEqual(sum(r['original']['selected_task'] != r['task'] for r in rows), 48)
    def test_exact_scores(self):
        values = dict.fromkeys(METRICS, .6)
        self.assertEqual(compare_scores(values, values), dict.fromkeys(METRICS, 0.0))
    def test_missing_score_rejected(self):
        values = dict.fromkeys(METRICS, .6)
        with self.assertRaises(ValueError): compare_scores(dict(values, faithfulness=None), values)
    def test_nonfinite_score_rejected(self):
        values = dict.fromkeys(METRICS, .6)
        with self.assertRaises(ValueError): compare_scores(dict(values, ar=math.nan), values)
    def test_changed_score_rejected(self):
        values = dict.fromkeys(METRICS, .6)
        with self.assertRaises(ValueError): compare_scores(dict(values, faithfulness=.9), values)
    def test_float32_tolerance(self):
        values = dict.fromkeys(METRICS, .6)
        self.assertLess(compare_scores(dict(values, ar=.6000002), values)['ar'], 1e-6)
    def test_recomputed_values_not_ignored(self):
        rows = [deepcopy(r['original']) for r in expected_rows()]
        rows[0]['scores']['faithfulness'] = .1
        with self.assertRaises(AssertionError): verify_statistics(ROOT, rescored_rows=rows, abs_tol=1e-6)
    def test_recomputed_metadata_cannot_change(self):
        rows = [deepcopy(r['original']) for r in expected_rows()]
        rows[0]['selected_task'] = 'task1'
        with self.assertRaises(AssertionError): verify_statistics(ROOT, rescored_rows=rows, abs_tol=1e-6)
    def test_recomputed_missing_condition_rejected(self):
        rows = [r['original'] for r in expected_rows()][1:]
        with self.assertRaises(AssertionError): verify_statistics(ROOT, rescored_rows=rows, abs_tol=1e-6)
    def test_recomputed_duplicate_condition_rejected(self):
        rows = [r['original'] for r in expected_rows()]
        rows[1] = deepcopy(rows[0])
        with self.assertRaises(AssertionError): verify_statistics(ROOT, rescored_rows=rows, abs_tol=1e-6)


class VersionedPreprint(unittest.TestCase):
    def setUp(self):
        self.record = {'primary_pmid': '123', 'source_doi': '10.1000/example', 'source_version': '1'}
        self.versions = {'collection': [{'doi': '10.1000/example', 'version': '1', 'title': 'Fixture title', 'abstract': 'Fixture abstract'}]}
        self.xml = ('<article><front><article-meta><article-id pub-id-type="pmid">123</article-id>'
                    '<article-id pub-id-type="doi">10.1000/example</article-id>'
                    '<kwd-group><kwd>alpha</kwd><kwd>beta</kwd></kwd-group></article-meta></front></article>').encode()
    def render(self):
        return preprint_with_pmc_keywords(self.record, json.dumps(self.versions).encode(), self.xml)
    def test_exact_version_and_keywords(self):
        self.assertEqual(self.render(), '{PMID: 123} Title: Fixture title. Abstract: Fixture abstract Keywords: alpha, beta.')
    def test_missing_version_rejected(self):
        self.record['source_version'] = '2'
        with self.assertRaises(ValueError): self.render()
    def test_ambiguous_version_rejected(self):
        self.versions['collection'] *= 2
        with self.assertRaises(ValueError): self.render()
    def test_wrong_pmid_rejected(self):
        self.record['primary_pmid'] = '456'
        with self.assertRaises(ValueError): self.render()
    def test_wrong_doi_rejected(self):
        self.xml = self.xml.replace(b'10.1000/example', b'10.1000/other')
        with self.assertRaises(ValueError): self.render()
    def test_missing_keyword_metadata_rejected(self):
        self.xml = self.xml.replace(b'<kwd-group><kwd>alpha</kwd><kwd>beta</kwd></kwd-group>', b'')
        with self.assertRaises(ValueError): self.render()


class DiagnosticRelease(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        for name in ('text_inputs/new_question', 'evidence/new_question'):
            shutil.copytree(ROOT / name, self.root / name)
        config = json.loads((ROOT / 'paper_results/new_question_scoring.json').read_text(encoding='utf-8'))
        files = ['paper_results/new_question_scoring.json'] + [r['file'] for r in config['scorer_bindings']]
        for name in files:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, path)
    def mutate(self, name, callback):
        path = self.root / 'text_inputs/new_question' / (name + '.json.gz')
        value = load(path)
        callback(value)
        path.write_bytes(gzip.compress(json.dumps(value).encode()))
    def test_valid_release(self):
        self.assertTrue(verify(self.root)['passed'])
    def test_missing_response_rejected(self):
        self.mutate('answers', lambda r: r.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_duplicate_response_rejected(self):
        self.mutate('answers', lambda r: r.__setitem__(1, deepcopy(r[0])))
        with self.assertRaises(ValueError): verify(self.root)
    def test_wrong_context_order_rejected(self):
        def change(rows):
            row = next(r for r in rows if len(r['context_ids']) > 1)
            row['context_ids'].reverse()
        self.mutate('answers', change)
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_answer_hash_rejected(self):
        self.mutate('answers', lambda r: r[0].update(answer_sha256='0' * 64))
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_query_rejected(self):
        self.mutate('answers', lambda r: r[0].update(query_id='0' * 64))
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_evidence_status_rejected(self):
        self.mutate('answers', lambda r: r[0].update(context_status='run_bound_reconstruction'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_missing_source_root_rejected(self):
        self.mutate('evidence_index', lambda r: r.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_direct_answer_rejected(self):
        self.mutate('answers', lambda r: next(x for x in r if 'answer' in x).update(answer='Changed response'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_source_text_rejected(self):
        self.mutate('contexts', lambda r: r[0].update(text='Changed evidence'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_ambiguous_answer_rejected(self):
        self.mutate('answers', lambda r: next(x for x in r if 'answer_recipe' in x).update(answer='Unreviewed literal'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_scorer_rejected(self):
        with (self.root / 'code_inspection/retained_score_answer.py').open('a', encoding='utf-8') as stream:
            stream.write(chr(10) + '# Altered fixture' + chr(10))
        with self.assertRaises(ValueError): verify(self.root)


if __name__ == '__main__':
    unittest.main()
