"""Protect diagnostic scope, frozen functions and non-imputed requests."""
from copy import deepcopy
import gzip
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rescore_external_direct import METRICS, compare_scores, expected_rows, verify_statistics
from rescore_development_text import load
from verify_external_direct_release import verify

spec = importlib.util.spec_from_file_location('external_scoring_fixture', ROOT / 'code_inspection/external_direct_scoring.py')
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def computed_rows():
    rows = [deepcopy(r['original']) for r in expected_rows()]
    for row in rows:
        for metric in METRICS:
            row[metric] = float(row[metric])
        row['has_question_lead'] = row['has_question_lead'] == 'True'
        row['unit_count'] = int(row['unit_count'])
    return rows


class ScoreChecks(unittest.TestCase):
    def test_complete_scope(self):
        rows = expected_rows()
        self.assertEqual(len(rows), 650)
        self.assertEqual(len({r['original']['query'] for r in rows}), 130)
    def test_safe_mean_dependency(self):
        self.assertEqual(scorer.safe_mean([.4, .6]), .5)
    def test_exact_score(self):
        row = expected_rows()[0]['original']
        self.assertEqual(compare_scores(computed_rows()[0], row), dict.fromkeys(METRICS, 0.0))
    def test_changed_score_rejected(self):
        with self.assertRaises(ValueError):
            compare_scores(dict(computed_rows()[0], reference_support_proxy=-1), expected_rows()[0]['original'])
    def test_nonfinite_score_rejected(self):
        with self.assertRaises(ValueError):
            compare_scores(dict(computed_rows()[0], ar_without_question_lead=math.nan), expected_rows()[0]['original'])
    def test_missing_score_rejected(self):
        with self.assertRaises(ValueError):
            compare_scores(dict(computed_rows()[0], ar_frozen_question_lead=None), expected_rows()[0]['original'])
    def test_diagnostics_not_coerced(self):
        with self.assertRaises(ValueError):
            compare_scores(dict(computed_rows()[0], has_question_lead=1), expected_rows()[0]['original'])
    def test_changed_unit_count_rejected(self):
        with self.assertRaises(ValueError):
            compare_scores(dict(computed_rows()[0], unit_count=-1), expected_rows()[0]['original'])
    def test_complete_statistics(self):
        result = verify_statistics(ROOT, computed_rows(), scorer.bootstrap)
        self.assertEqual((result['checks'], result['bootstrap_intervals']), (262, 64))
    def test_summaries_and_intervals_use_computed_values(self):
        rows = computed_rows()
        original = verify_statistics(ROOT, rows, scorer.bootstrap)
        for row in rows:
            if row['system'] == 'local_historical_final':
                row['ar_without_question_lead'] += 1e-8
        changed = verify_statistics(ROOT, rows, scorer.bootstrap)
        own = lambda r: next(v for v in r['summary_results'] if v['system'] == 'local_historical_final' and v['task'] == 'task2')['ar_without_question_lead']
        self.assertAlmostEqual(own(changed) - own(original), 1e-8, places=13)
        before = next(r for r in original['paired_results'] if r['metric'] == 'ar_without_question_lead')
        after = next(r for r in changed['paired_results'] if r['metric'] == 'ar_without_question_lead')
        self.assertAlmostEqual(after['delta'] - before['delta'], 1e-8, places=13)
        self.assertAlmostEqual(after['query_ci_low'] - before['query_ci_low'], 1e-8, places=13)
    def test_changed_metric_cannot_use_retained_target(self):
        rows = computed_rows()
        rows[0]['reference_support_proxy'] = -1
        with self.assertRaises(ValueError): verify_statistics(ROOT, rows, scorer.bootstrap)
    def test_missing_response_rejected(self):
        with self.assertRaises(ValueError): verify_statistics(ROOT, computed_rows()[1:], scorer.bootstrap)
    def test_duplicate_response_rejected(self):
        rows = computed_rows()
        rows[1] = deepcopy(rows[0])
        with self.assertRaises(ValueError): verify_statistics(ROOT, rows, scorer.bootstrap)
    def test_changed_cluster_rejected(self):
        rows = computed_rows()
        rows[0]['cluster'] = 'not_the_recorded_cluster'
        with self.assertRaises(ValueError): verify_statistics(ROOT, rows, scorer.bootstrap)
    def test_changed_inference_regime_rejected(self):
        rows = computed_rows()
        rows[0]['origin'] = 'pooled'
        with self.assertRaises(ValueError): verify_statistics(ROOT, rows, scorer.bootstrap)


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ('text_inputs/external_direct', 'evidence/external'):
            shutil.copytree(ROOT / name, self.root / name)
        for name in ('text_inputs/matched/contexts.json.gz', 'code_inspection/external_direct_scoring.py'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
    def mutate(self, name, fn):
        path = self.root / 'text_inputs/external_direct' / (name + '.json.gz')
        rows = load(path)
        fn(rows)
        path.write_bytes(gzip.compress(json.dumps(rows).encode()))
    def test_valid_release(self):
        self.assertTrue(verify(self.root)['passed'])
    def test_missing_answer_rejected(self):
        self.mutate('answers', lambda rows: rows.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_duplicate_answer_rejected(self):
        self.mutate('answers', lambda rows: rows.__setitem__(1, deepcopy(rows[0])))
        with self.assertRaises(ValueError): verify(self.root)
    def test_context_order_preserved(self):
        self.mutate('answers', lambda rows: rows[0]['context_ids'].reverse())
        with self.assertRaises(ValueError): verify(self.root)
    def test_answer_text_bound(self):
        self.mutate('answers', lambda rows: next(r for r in rows if 'answer' in r).update(answer='Changed answer'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_evidence_role_not_misrepresented(self):
        self.mutate('answers', lambda rows: rows[0].update(context_status='generation_contexts'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_missing_source_root_rejected(self):
        self.mutate('evidence_index', lambda rows: rows.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_source_text_not_replaced(self):
        self.mutate('contexts', lambda rows: rows[0].update(text='Changed evidence'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_missing_saved_prompt_rejected(self):
        self.mutate('original_requests', lambda rows: rows.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_saved_prompt_rejected(self):
        self.mutate('original_requests', lambda rows: rows[0].update(user_prompt='Changed prompt'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_duplicate_saved_prompt_rejected(self):
        self.mutate('original_requests', lambda rows: rows.__setitem__(1, deepcopy(rows[0])))
        with self.assertRaises(ValueError): verify(self.root)
    def test_missing_prompt_not_imputed(self):
        self.mutate('request_availability', lambda rows: next(r for r in rows if not r['exact_prompt_present']).update(exact_prompt_present=True))
        with self.assertRaises(ValueError): verify(self.root)
    def test_availability_query_bound(self):
        self.mutate('request_availability', lambda rows: rows[0].update(query_sha256='0' * 64))
        with self.assertRaises(ValueError): verify(self.root)
    def test_changed_scorer_rejected(self):
        path = self.root / 'code_inspection/external_direct_scoring.py'
        path.write_bytes(path.read_bytes() + b'\n# Changed fixture\n')
        with self.assertRaises(ValueError): verify(self.root)


if __name__ == '__main__':
    unittest.main()
