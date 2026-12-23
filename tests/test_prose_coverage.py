"""Assertion linking must not silently turn a partial scan into full coverage."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from replay_paper_inputs import read
from verify_prose_coverage import verify


class ProseCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = read(ROOT / 'paper_results/prose_coverage.json')
        cls.reports = {}
        for name in sorted({r['component'] for r in cls.ledger['assertion_registry'].values()}):
            assertions = [{'claim': r['claim']} for r in cls.ledger['assertion_registry'].values()
                          if r['component'] == name]
            cls.reports[name] = {'passed': True, 'count': len(assertions), 'assertions': assertions}

    def test_partial_coverage_stays_partial(self):
        self.assertFalse(verify(self.ledger, self.reports)['all_paper_numerical_prose_verified'])

    def test_missing_execution_rejected(self):
        reports = copy.deepcopy(self.reports)
        reports['results']['assertions'].pop()
        reports['results']['count'] -= 1
        with self.assertRaises(ValueError):
            verify(self.ledger, reports)

    def test_duplicate_location_rejected(self):
        ledger = copy.deepcopy(self.ledger)
        ledger['paragraphs'].append(ledger['paragraphs'][0])
        with self.assertRaises(ValueError):
            verify(ledger, self.reports)

    def test_unearned_completeness_rejected(self):
        ledger = copy.deepcopy(self.ledger)
        ledger['all_paper_numerical_prose_verified'] = True
        with self.assertRaises(ValueError):
            verify(ledger, self.reports)


if __name__ == '__main__':
    unittest.main()
