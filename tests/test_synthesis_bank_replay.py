"""Bank aliases must preserve inputs and never fall back to stored scores."""
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import rescore_synthesis_banks as replay


class BankLinks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for path in [ROOT / 'HISTORICAL_PROVENANCE.json', ROOT / 'text_inputs/banks/BANK_LINKS.json', *[ROOT / 'evidence/historical' / (k + '.jsonl') for k in replay.BANK_SIZES]]:
            target = self.root / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    def tearDown(self):
        self.tmp.cleanup()
    def mutate(self, change):
        path = self.root / 'text_inputs/banks/BANK_LINKS.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        change(data)
        path.write_text(json.dumps(data), encoding='utf-8')
    def test_valid(self):
        self.assertEqual(len(replay.verify_links(self.root)), 246)
    def test_missing_response(self):
        self.mutate(lambda d: d['records'].pop())
        with self.assertRaises(ValueError): replay.verify_links(self.root)
    def test_duplicate_response(self):
        self.mutate(lambda d: d['records'].__setitem__(1, copy.deepcopy(d['records'][0])))
        with self.assertRaises(ValueError): replay.verify_links(self.root)
    def test_wrong_configuration(self):
        self.mutate(lambda d: d['records'][0].update(source_configuration='Reference consistency check'))
        with self.assertRaises(ValueError): replay.verify_links(self.root)
    def test_cannot_claim_reconstructed_context_was_logged(self):
        self.mutate(lambda d: d['records'][0].update(context_provenance='original_selected_context_log'))
        with self.assertRaises(ValueError): replay.verify_links(self.root)
    def test_no_embedded_target_score(self):
        self.mutate(lambda d: d['records'][0].update(faithfulness=1))
        with self.assertRaises(ValueError): replay.verify_links(self.root)
    def test_changed_public_bank(self):
        path = self.root / 'evidence/historical/task2_curated.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaises(ValueError): replay.verify_links(self.root)


class ComputedMetrics(unittest.TestCase):
    def setUp(self):
        self.values = dict(faithfulness=.82, ar=.94, csr=1., cvr=1., citation_count=2, verified_citation_count=2)
        self.expected = {'task2_curated': [dict(example_id='x', tier='core', **self.values)]}
        self.computed = [dict(bank='task2_curated', example_id='x', **self.values)]
    def test_recomputed_values_flow_forward(self):
        self.computed[0]['faithfulness'] += 1e-8
        result, delta = replay.assemble(self.expected, self.computed)
        self.assertEqual(result['task2_curated'][0]['faithfulness'], self.computed[0]['faithfulness'])
        self.assertNotEqual(result['task2_curated'][0]['faithfulness'], self.expected['task2_curated'][0]['faithfulness'])
        self.assertEqual(result['task2_curated'][0]['tier'], 'core')
    def test_missing_metric_does_not_use_expected_value(self):
        del self.computed[0]['faithfulness']
        with self.assertRaises(ValueError): replay.assemble(self.expected, self.computed)
    def test_nonfinite_rejected(self):
        for value in (None, math.nan, math.inf):
            with self.subTest(value=value):
                self.computed[0]['faithfulness'] = value
                with self.assertRaises(ValueError): replay.assemble(self.expected, self.computed)
    def test_missing_response_rejected(self):
        with self.assertRaises(ValueError): replay.assemble(self.expected, [])
    def test_drift_rejected(self):
        self.computed[0]['ar'] = .9
        with self.assertRaises(ValueError): replay.assemble(self.expected, self.computed)
    def test_citation_counts_cannot_use_float_tolerance(self):
        self.computed[0]['citation_count'] += 1e-7
        with self.assertRaises(ValueError): replay.assemble(self.expected, self.computed)


class CitationRecipes(unittest.TestCase):
    def setUp(self):
        self.context = 'Study title. Evidence body.'
        self.context_id = replay.sha(self.context)
        self.record = {'pmid': '123', 'title': 'Study title', 'search_text': self.context, 'meta': {'title': 'Study title'}}
        self.record_id = replay.matched.record_digest(self.record)
        recipe = lambda end: [{'source': self.context_id, 'start': 0, 'end': end, 'transform': 'identity'}]
        self.data = {'title_keys_hashed': True, 'lookups': {'task2': {'pmid': {'123': self.record_id}, 'title': {}}},
                     'records': {self.record_id: {'pmid': '123', 'meta': {}, 'restore_meta_title': True,
                                 'title_recipe': recipe(11), 'search_text_recipe': recipe(len(self.context))}}}
    def test_exact_reconstruction(self):
        result = replay.resolve_bibliography(self.data, {self.context_id: self.context})
        self.assertEqual(result['task2']['pmid']['123'], self.record)
    def test_missing_source_rejected(self):
        with self.assertRaises(ValueError): replay.resolve_bibliography(self.data, {})
    def test_changed_source_rejected(self):
        with self.assertRaises(ValueError): replay.resolve_bibliography(self.data, {self.context_id: 'Not the original source'})
    def test_literal_source_field_rejected(self):
        self.data['records'][self.record_id]['title'] = 'Study title'
        with self.assertRaises(ValueError): replay.resolve_bibliography(self.data, {self.context_id: self.context})


if __name__ == '__main__':
    unittest.main()
