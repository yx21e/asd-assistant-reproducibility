"""Guard supplementary scope, scoring identities and printed-table alignment."""
import ast
import copy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rescore_development_text import expected_rows, verify_printed_table
from verify_additional_development_release import verify


class ScopeAndTable(unittest.TestCase):
    def setUp(self):
        self.actual = {'task': 'task2', 'configuration': 'Fixture', 'n': 20, 'faithfulness': .75, 'ar': .85}
        self.printed = ['Task~2', 'Fixture', 'evidence', '20', '0.7500', '0.8500']
    def test_default_scope_stays_main(self):
        self.assertEqual(expected_rows(), expected_rows('main'))
        self.assertEqual(len(expected_rows()), 308)
    def test_supplement_scope_has_252_rows(self):
        rows = expected_rows('supplement')
        self.assertEqual(len(rows), 252)
        self.assertEqual(len({(r['task'], r['configuration']) for r in rows}), 11)
    def test_scopes_do_not_overlap(self):
        keys = lambda name: {(r['task'], r['configuration'], r['example_id']) for r in expected_rows(name)}
        self.assertFalse(keys('main') & keys('supplement'))
    def test_unknown_scope_rejected(self):
        with self.assertRaises(ValueError): expected_rows('combined')
    def test_valid_supplement_row(self):
        self.assertEqual(verify_printed_table([self.actual], [self.printed], 'supplement'), (2, 1))
    def test_wrong_task_rejected(self):
        self.printed[0] = 'Task~3'
        with self.assertRaises(ValueError): verify_printed_table([self.actual], [self.printed], 'supplement')
    def test_wrong_configuration_rejected(self):
        self.printed[1] = 'Other'
        with self.assertRaises(ValueError): verify_printed_table([self.actual], [self.printed], 'supplement')
    def test_wrong_denominator_rejected(self):
        self.printed[3] = '200'
        with self.assertRaises(ValueError): verify_printed_table([self.actual], [self.printed], 'supplement')
    def test_wrong_ar_rejected(self):
        self.printed[5] = '0.9500'
        with self.assertRaises(ValueError): verify_printed_table([self.actual], [self.printed], 'supplement')
    def test_wrong_faithfulness_rejected(self):
        self.printed[4] = '0.9500'
        with self.assertRaises(ValueError): verify_printed_table([self.actual], [self.printed], 'supplement')
    def test_missing_score_does_not_validate_cell(self):
        self.actual['faithfulness'] = None
        self.assertEqual(verify_printed_table([self.actual], [self.printed], 'supplement'), (1, 0))
    def test_extracted_asts_match_source_proofs(self):
        config = json.loads((ROOT / 'paper_results/additional_development_scoring.json').read_text(encoding='utf-8'))
        self.assertEqual(set(config['models']), {'BAAI/bge-base-en-v1.5'})
        self.assertEqual(len(config['configurations']), 11)
        for row in config['configurations']:
            path = ROOT / row['scorer_file']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['scorer_sha256'])
            for node in ast.parse(path.read_text(encoding='utf-8')).body:
                if isinstance(node, ast.FunctionDef):
                    self.assertEqual(hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(), row['function_provenance'][node.name]['ast_sha256'])


class ReleaseIntegrity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        for name in ('text_inputs/additional_development', 'code_inspection/additional_development_scoring'):
            shutil.copytree(ROOT / name, self.root / name)
        for name in ('paper_results/additional_development_scoring.json', 'evidence/historical/development_scores.json'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, path)
    def modify(self, name, function):
        path = self.root / 'text_inputs/additional_development' / (name + '.json.gz')
        value = json.loads(gzip.decompress(path.read_bytes()))
        function(value)
        path.write_bytes(gzip.compress(json.dumps(value).encode()))
    def test_valid_release(self):
        self.assertTrue(verify(self.root)['passed'])
    def test_missing_response_rejected(self):
        self.modify('answers', lambda r: r.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_duplicate_response_rejected(self):
        self.modify('answers', lambda r: r.__setitem__(1, copy.deepcopy(r[0])))
        with self.assertRaises(ValueError): verify(self.root)
    def test_literal_answer_not_silently_added(self):
        self.modify('answers', lambda r: r[0].update(answer='An unreviewed replacement'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_missing_evidence_rejected(self):
        self.modify('evidence_index', lambda r: r.pop())
        with self.assertRaises(ValueError): verify(self.root)
    def test_reconstruction_not_promoted_to_original_log(self):
        self.modify('answers', lambda r: r[0].update(context_status='recorded_contexts'))
        with self.assertRaises(ValueError): verify(self.root)
    def test_source_text_mutation_rejected(self):
        self.modify('contexts', lambda r: r[0].update(text='Altered source'))
        with self.assertRaises(ValueError): verify(self.root)


if __name__ == '__main__':
    unittest.main()
