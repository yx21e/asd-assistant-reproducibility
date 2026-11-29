"""Guard denominators, pairing, corruption detection and summary comparisons."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('replay', ROOT / 'scripts/reproduce.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary = replay.rows(ROOT / 'data/primary_scores.jsonl')
        cls.budget = replay.rows(ROOT / 'data/budget_scores.jsonl')
        cls.index = replay.read(ROOT / 'data/query_index.json')

    def test_valid_coverage(self):
        replay.validate(self.primary, self.budget, self.index)

    def test_missing_outcome_rejected(self):
        with self.assertRaises(ValueError):
            replay.validate(self.primary[:-1], self.budget, self.index)

    def test_duplicate_outcome_rejected(self):
        changed = self.primary[:-1] + [self.primary[0]]
        with self.assertRaises(ValueError):
            replay.validate(changed, self.budget, self.index)

    def test_empty_answer_not_imputed(self):
        changed = copy.deepcopy(self.primary)
        row = next(r for r in changed if not r['answer_nonempty'])
        row['final']['faithfulness'] = 0.0
        with self.assertRaises(ValueError):
            replay.validate(changed, self.budget, self.index)

    def test_source_clusters_not_reassigned(self):
        changed = copy.deepcopy(self.primary)
        changed[0]['source_group'] = 'different-cluster'
        with self.assertRaises(ValueError):
            replay.validate(changed, self.budget, self.index)

    def test_nan_metric_rejected(self):
        changed = copy.deepcopy(self.primary)
        changed[0]['final']['ar'] = float('nan')
        with self.assertRaises(ValueError):
            replay.validate(changed, self.budget, self.index)

    def test_missing_cap_record_rejected(self):
        with self.assertRaises(ValueError):
            replay.validate(self.primary, self.budget[:-1], self.index)

    def test_duplicate_cap_record_rejected(self):
        with self.assertRaises(ValueError):
            replay.validate(self.primary, self.budget[:-1] + [self.budget[0]], self.index)

    def test_duplicate_query_rejected(self):
        with self.assertRaises(ValueError):
            replay.validate(self.primary, self.budget, self.index[:-1] + [self.index[0]])

    def test_changed_metric_cannot_match_summary(self):
        expected = replay.read(ROOT / 'reference/primary_summary.json')
        changed = copy.deepcopy(expected)
        changed['groups'][0]['final']['ar']['mean'] += 0.001
        with self.assertRaises(ValueError):
            replay.compare(expected, changed)

    def test_table_rounding_mismatch_rejected(self):
        expected = replay.read(ROOT / 'reference/table_rows.json')
        changed = copy.deepcopy(expected)
        changed['main_table_2'][0][3] = '0.9999'
        with self.assertRaises(ValueError):
            replay.compare(expected, changed)

    def test_token_prefix_tampering_detected(self):
        changed = copy.deepcopy(self.budget)
        row = next(r for r in changed if r['cap'] == 768)
        row['first_220_token_sha256'] = '0' * 64
        result = replay.replay_budget(changed, self.primary)
        self.assertFalse(result['all_220_prefixes_identical'])

    def test_cap_baseline_score_mismatch_rejected(self):
        changed = copy.deepcopy(self.budget)
        row = next(r for r in changed if r['cap'] == 220)
        row['final']['faithfulness'] += 0.001
        with self.assertRaises(ValueError):
            replay.replay_budget(changed, self.primary)

    def test_manifest_detects_content_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'example.txt'
            source.write_text('original', encoding='utf-8')
            (root / 'MANIFEST.json').write_text(json.dumps({'files_sha256': {'example.txt': replay.sha(source)}}), encoding='utf-8')
            replay.verify_manifest(root)
            source.write_text('changed', encoding='utf-8')
            with self.assertRaises(ValueError):
                replay.verify_manifest(root)


if __name__ == '__main__':
    unittest.main()
