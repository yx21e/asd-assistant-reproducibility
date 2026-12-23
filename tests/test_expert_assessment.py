"""Protect expert sample membership, undefined values and frozen table parity."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from replay_expert_assessment import EXPERT, load_data, run, spearman, verify_numeric

class ExpertReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()

    def corrupted(self):
        return copy.deepcopy(self.data)

    def test_numeric_reference(self):
        result = verify_numeric(self.data)
        self.assertEqual(result['scientific_claim_ratings'], 6700)
        self.assertEqual(result['spearman_checks'], 144)
        self.assertFalse(result['confidence_intervals_reestimated'])

    def test_all_seven_tables_match(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run(Path(directory) / 'fresh')
            self.assertEqual(len(result['tables_verified']), 7)
            self.assertEqual(result['table_rows'], 150)
            for table in (Path(directory) / 'fresh/tables').glob('*.tex'):
                data = table.read_bytes()
                self.assertIn(b'\r\n', data)
                self.assertNotIn(b'\n', data.replace(b'\r\n', b''))

    def test_missing_rating_rejected(self):
        data = self.corrupted()
        data['answer_scores.csv'].pop()
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_duplicate_rating_rejected(self):
        data = self.corrupted()
        data['answer_scores.csv'][-1] = data['answer_scores.csv'][0]
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_claim_count_corruption_rejected(self):
        data = self.corrupted()
        data['answer_scores.csv'][0]['supported_claims'] = '999'
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_nonfinite_score_rejected(self):
        data = self.corrupted()
        data['answer_scores.csv'][0]['supported_fraction'] = 'nan'
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_mean_value_corruption_rejected(self):
        data = self.corrupted()
        data['mean_of_three.csv'][0]['supported_fraction'] = '0.123456789'
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_mean_output_identity_corruption_rejected(self):
        data = self.corrupted()
        data['mean_of_three.csv'][0]['frozen_ar'] = '0.111'
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_summary_corruption_rejected(self):
        data = self.corrupted()
        data['method_summary.csv'][0]['mean'] = '0.123456789'
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_undefined_correlation_not_replaced_with_zero(self):
        data = self.corrupted()
        next(r for r in data['metric_correlations.csv'] if r['rho'] == '')['rho'] = '0'
        with self.assertRaises(ValueError):
            verify_numeric(data)

    def test_tied_ranks_and_constant_values(self):
        self.assertEqual(spearman([(1, 3), (1, 3), (2, 4)]), 1)
        self.assertIsNone(spearman([(1, 2), (1, 3), (1, 4)]))

    def test_outputs_do_not_overwrite_input_directory(self):
        with self.assertRaises(ValueError):
            run(EXPERT / 'data' / 'must_not_be_created')
        self.assertFalse((EXPERT / 'data' / 'must_not_be_created').exists())

    def test_public_records_exclude_private_timing(self):
        self.assertNotIn('minutes', self.data['answer_scores.csv'][0])

if __name__ == '__main__':
    unittest.main()
