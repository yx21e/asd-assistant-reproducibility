import copy
import gzip
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from replay_overlap_and_configuration import overlap, verify
from replay_paper_inputs import read


class IdentityReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=ROOT/'paper_results/data/overlap'
        cls.metadata=read(folder/'sources.json')
        with gzip.open(folder/'identities.jsonl.gz','rt',encoding='utf-8') as stream:
            cls.rows=[json.loads(line) for line in stream if line.strip()]

    def test_complete_record_checks(self):
        self.assertTrue(verify(ROOT)['passed'])

    def test_missing_identity_rejected(self):
        with self.assertRaises(ValueError):
            overlap(self.metadata,self.rows[:-1])

    def test_duplicate_identity_rejected(self):
        rows=list(self.rows)
        rows[-1]=rows[-2]
        with self.assertRaises(ValueError):
            overlap(self.metadata,rows)

    def test_bad_hash_rejected(self):
        rows=list(self.rows)
        rows[0]=dict(rows[0],question_sha256='not-a-hash')
        with self.assertRaises(ValueError):
            overlap(self.metadata,rows)

    def test_wrong_source_size_rejected(self):
        metadata=copy.deepcopy(self.metadata)
        metadata['sources'][0]['n']+=1
        with self.assertRaises(ValueError):
            overlap(metadata,self.rows)

    def test_missing_id_is_not_an_overlap(self):
        rows=list(self.rows)
        index=next(i for i,r in enumerate(rows) if r['source_id']=='task2_curated')
        rows[index]=dict(rows[index],id_sha256=None)
        result=overlap(self.metadata,rows)
        self.assertEqual(next(r for r in result if r['bank']=='task2_curated')['id_sha256'],19)


if __name__=='__main__':
    unittest.main()
