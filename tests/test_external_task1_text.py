"""Ensure the Task 1 replay depends on actual answers, references and strata."""
import copy
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import rescore_external_task1 as task1


class Task1TextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for folder in ('text_inputs/external_task1', 'evidence/external'):
            shutil.copytree(ROOT / folder, self.root / folder)
        (self.root / 'documentation').mkdir()
        shutil.copy2(ROOT / 'documentation/task1_external_summary.md', self.root / 'documentation')

    def test_all_720_scores(self):
        report, records = task1.verify(self.root)
        self.assertEqual(report['metric_comparisons'], 720)
        self.assertEqual(len(records), 240)

    def test_changed_answer_is_rejected(self):
        path = self.root / 'text_inputs/external_task1/answers.json.gz'
        rows = json.loads(gzip.decompress(path.read_bytes()))
        rows[0]['answer'] += ' unexpected claim'
        path.write_bytes(gzip.compress(json.dumps(rows).encode()))
        with self.assertRaisesRegex(ValueError, 'Changed text input'):
            task1.verify(self.root)

    def test_changed_reference_is_rejected(self):
        path = self.root / 'text_inputs/external_task1/references.json.gz'
        path.write_bytes(path.read_bytes() + b'tamper')
        with self.assertRaisesRegex(ValueError, 'Changed text input'):
            task1.verify(self.root)

    def test_changed_scorer_is_rejected(self):
        path = self.root / 'text_inputs/external_task1/retained_scorer.py'
        path.write_text(path.read_text() + '\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'Changed scorer'):
            task1.verify(self.root)

    def test_stored_targets_do_not_generate_outputs(self):
        answers, refs, code = task1.load_inputs(self.root)
        changed = copy.deepcopy(answers)
        changed[0]['answer'] = refs[changed[0]['query_id']]['reference']
        result = task1.compute(changed[:1], refs, code)[0]
        self.assertEqual(result['exact_match'], 1.0)
        self.assertEqual(result['token_f1'], 1.0)
        self.assertEqual(result['critical_token_recall'], 1.0)

    def test_printed_numbers_are_checked(self):
        path = self.root / 'documentation/task1_external_summary.md'
        path.write_text(path.read_text().replace('0.0932', '0.9999'))
        with self.assertRaisesRegex(ValueError, 'Printed summary mismatch'):
            task1.verify(self.root)


if __name__ == '__main__':
    unittest.main()
