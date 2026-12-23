"""Corruption and contract checks for the unified paper entry point."""
import copy
import csv
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from replay_paper_inputs import aggregate_task1, evidence_settings, read, verify
from reproduce_paper import data_numbers, unresolved, validate_inventory
from verify_bank_release import verify as verify_bank_release


class PaperReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT/'paper_results/data/task1/records.csv').open(encoding='utf-8-sig',newline='') as stream:
            cls.lookup=list(csv.DictReader(stream))
        cls.settings=read(ROOT/'paper_results/data/evidence_settings.json')
        cls.inventory=read(ROOT/'paper_results/inventory.json')

    def test_reference(self):
        self.assertTrue(verify(ROOT)['passed'])

    def test_bank_release_uses_current_inventory(self):
        result = verify_bank_release(ROOT)
        self.assertTrue(result['passed'])
        self.assertEqual(result['paper_items_mapped'], len(self.inventory['items']))

    def test_lookup_duplicate_rejected(self):
        with self.assertRaises(ValueError):aggregate_task1(self.lookup+[self.lookup[0]])

    def test_abstention_zero_rejected(self):
        rows=copy.deepcopy(self.lookup)
        next(r for r in rows if r['status']=='abstain')['token_f1']='0'
        with self.assertRaises(ValueError):aggregate_task1(rows)

    def test_nonfinite_lookup_rejected(self):
        rows=copy.deepcopy(self.lookup);rows[0]['token_f1']='nan'
        with self.assertRaises(ValueError):aggregate_task1(rows)

    def test_bad_anchor_counts_rejected(self):
        rows=copy.deepcopy(self.settings)
        r=next(r for r in rows if r['record_type']=='lexical_counts');r['anchor_hits']=r['anchor_count']+1
        with self.assertRaises(ValueError):evidence_settings(rows)

    def test_missing_configuration_rejected(self):
        with self.assertRaises(ValueError):evidence_settings(self.settings[:-1])

    def test_duplicate_settings_rejected(self):
        rows=copy.deepcopy(self.settings);rows[-1]=rows[-2]
        with self.assertRaises(ValueError):evidence_settings(rows)

    def test_missing_paper_item_rejected(self):
        inventory=copy.deepcopy(self.inventory);inventory['items'].pop()
        with self.assertRaises(ValueError):validate_inventory(inventory)

    def test_duplicate_paper_item_rejected(self):
        inventory=copy.deepcopy(self.inventory);inventory['items'][-1]=inventory['items'][0]
        with self.assertRaises(ValueError):validate_inventory(inventory)

    def test_strict_gate_keeps_raw_provenance_gap(self):
        ids=[r['id'] for r in self.inventory['items']]
        gaps=unresolved(self.inventory,ids,True)
        self.assertIn('end_to_end',{r['item'] for r in gaps})
        self.assertIn('numerical_prose',{r['item'] for r in gaps})

    def test_numeric_tex_normalization(self):
        self.assertEqual(data_numbers([[r'Task~2',r'1{,}200',r'\meanstd{0.8646}{0.0123}']]),[['1200','0.8646','0.0123']])


if __name__=='__main__':unittest.main()
