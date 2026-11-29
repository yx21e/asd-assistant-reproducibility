"""Parameter mismatches and fabricated request budgets must fail verification."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import replay_method_records as replay


class MethodReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = replay.load_data(ROOT)

    def changed(self, mutate):
        data = copy.deepcopy(self.data)
        mutate(data)
        with patch.object(replay, 'load_data', return_value=data):
            with self.assertRaises((ValueError, KeyError)):
                replay.verify(ROOT)

    def test_reference(self):
        self.assertTrue(replay.verify(ROOT)['passed'])

    def test_wrong_retrieval_depth(self):
        self.changed(lambda d: d['matched'].update(topk=10))

    def test_wrong_input_budget(self):
        self.changed(lambda d: d['small']['input_budget_by_intended_task'].update(task3=2048))

    def test_wrong_adapter_rank(self):
        self.changed(lambda d: d['adapters'][0].update(r=8))

    def test_wrong_embedding_dimension(self):
        self.changed(lambda d: d['embedding'].update(hidden_size=384))

    def test_missing_provider_request(self):
        self.changed(lambda d: d['external_request_settings'].pop())

    def test_false_request_budget(self):
        self.changed(lambda d: d['external_request_settings'][0].update(output_limit=220))

    def test_failed_request_not_success(self):
        self.changed(lambda d: d['external_request_settings'][0].update(http_status=403))


if __name__ == '__main__':
    unittest.main()
