"""Fail closed when narrative projections lose identities or change denominators."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import replay_narrative_records as replay


class NarrativeReplayTests(unittest.TestCase):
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

    def test_duplicate_router_row(self):
        self.changed(lambda d: d['router'].append(d['router'][0]))

    def test_wrong_router_label(self):
        self.changed(lambda d: d['router'][0].update(label=999))

    def test_bad_question_digest(self):
        self.changed(lambda d: d['router'][0].update(query_hash='invalid'))

    def test_missing_structured_query(self):
        self.changed(lambda d: d['structured_sources'].pop())

    def test_changed_structured_mode(self):
        self.changed(lambda d: d['structured_sources'][0].update(mode='function'))

    def test_missing_matched_row(self):
        self.changed(lambda d: d['matched_identities'].pop())

    def test_fallback_string_rejected(self):
        self.changed(lambda d: d['synthetic_flags'][0].update(fallback_used='False'))

    def test_missing_history_row(self):
        self.changed(lambda d: d['question_histories']['small'].pop())

    def test_duplicate_source_screen(self):
        self.changed(lambda d: d['source_screen'].append(d['source_screen'][0]))

    def test_truncated_corpus_projection(self):
        self.changed(lambda d: d['corpora'][0]['row_hashes'].pop())

    def test_scientific_gold_not_assumed(self):
        self.changed(lambda d: d['citation_review'][0].update(scientific_support_status='validated'))

    def test_prompt_presence_not_invented(self):
        self.changed(lambda d: d['external_coverage'][0].update(exact_prompt_present=True))


if __name__ == '__main__':
    unittest.main()
