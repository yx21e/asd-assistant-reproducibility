"""Reject stale manuscript indices without redistributing manuscript text."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from replay_paper_inputs import read
from verify_manuscript_alignment import verify


class ManuscriptAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.binding = read(ROOT / 'paper_results/source_bindings.json')
        self.inventory = read(ROOT / 'paper_results/inventory.json')
        self.ledger = read(ROOT / 'paper_results/prose_coverage.json')

    def test_current_bindings(self):
        result = verify(self.binding, self.inventory, self.ledger)
        self.assertEqual(result['indexed_items'], 44)
        self.assertFalse(result['local_manuscript_checked'])

    def test_stale_revision(self):
        self.inventory['manuscript_revision'] = 'stale'
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_stale_prose_revision(self):
        self.ledger['manuscript_revision'] = 'stale'
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_stale_item_hash(self):
        self.inventory['items'][0]['source_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_stale_paragraph_hash(self):
        self.ledger['paragraphs'][0]['paragraph_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_stale_line(self):
        self.ledger['paragraphs'][0]['line'] = 99999
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_missing_paragraph(self):
        self.ledger['paragraphs'].pop()
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_duplicate_paragraph(self):
        self.ledger['paragraphs'].append(copy.deepcopy(self.ledger['paragraphs'][0]))
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_unsafe_source(self):
        self.binding['sources']['../private.tex'] = copy.deepcopy(next(iter(self.binding['sources'].values())))
        with self.assertRaises(ValueError):
            verify(self.binding, self.inventory, self.ledger)

    def test_local_content_validation(self):
        content = b'Example count: 3.\n'
        source = {'sha256': hashlib.sha256(content).hexdigest(), 'line_count': 1,
                  'candidate_lines': {'1': hashlib.sha256(content.rstrip(b'\n')).hexdigest()}}
        binding = {'manuscript_round': 'test', 'sources': {'example.tex': source}}
        inventory = {'manuscript_revision': 'test', 'items': [{'source': 'example.tex', 'source_sha256': source['sha256']}]}
        ledger = {'manuscript_revision': 'test', 'paragraphs': [{'source': 'example.tex', 'line': 1,
                  'source_sha256': source['sha256'], 'paragraph_sha256': source['candidate_lines']['1']}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'example.tex'
            path.write_bytes(content)
            result = verify(binding, inventory, ledger, Path(directory))
            self.assertEqual(result['local_source_files_checked'], 1)
            path.write_bytes(b'Example count: 4.\n')
            with self.assertRaises(ValueError):
                verify(binding, inventory, ledger, Path(directory))


if __name__ == '__main__':
    unittest.main()
