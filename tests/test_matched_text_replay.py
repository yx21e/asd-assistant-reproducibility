"""Artificial fixtures exercise source integrity and citation-map reconstruction."""
import ast
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from rescore_matched_text import load_inputs,record_digest
from rescore_primary_text import sha
from citation_normalization import normalize_title
from replay_matched_bootstrap import apply_text_scores,METRICS

class FreshMetricIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.row={'task':'task2','example_id':'fixture','configuration':'task_conditioned','status':'ok',
                  'metadata':'retained request metadata',**{m:0.0 for m in METRICS}}
        self.scored={k:self.row[k] for k in ('task','example_id','configuration')}|{m:0.5 for m in METRICS}

    def test_replaces_all_metrics_preserving_metadata_and_input(self):
        actual=apply_text_scores([self.row],[self.scored])[0]
        self.assertTrue(all(actual[m]==0.5 for m in METRICS))
        self.assertEqual(actual['metadata'],self.row['metadata'])
        self.assertTrue(all(self.row[m]==0.0 for m in METRICS))

    def test_missing_row_rejected(self):
        with self.assertRaises(ValueError):apply_text_scores([self.row],[])

    def test_duplicate_scoring_row_rejected(self):
        with self.assertRaises(ValueError):apply_text_scores([self.row],[self.scored,self.scored])

    def test_unexpected_identity_rejected(self):
        with self.assertRaises(ValueError):apply_text_scores([self.row],[dict(self.scored,example_id='different')])

    def test_nonfinite_metric_rejected(self):
        with self.assertRaises(ValueError):apply_text_scores([self.row],[dict(self.scored,faithfulness=float('nan'))])

class MatchedInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.text = 'Source finding. Test evidence.'
        self.source_id = sha(self.text)
        self.contexts = [{'context_sha256':self.source_id,'text':self.text}]
        self.answers = [{'task':'task2','example_id':'fixture','configuration':'fixture_arm','query_id':'q',
            'query_sha256':sha('Test question?'),'answer':'Test answer','answer_sha256':sha('Test answer'),
            'context_ids':[self.source_id]}]
        self.queries = {'q':'Test question?'}
        record = {'pmid':'123','title':'Source finding.','search_text':self.text,'meta':{'title':'Source finding.','evidence_tier':'generic'}}
        self.record_id = record_digest(record)
        self.bibliography = {'records':{self.record_id:record},'lookups':{'task2':{'pmid':{'123':self.record_id},
                            'title':{normalize_title(record['title']):self.record_id}}}}
        self.expected = [{k:self.answers[0][k] for k in ('task','example_id','configuration')}]
        self.extra = {}

    def execute(self):
        for name,value in {'answers':self.answers,'queries':self.queries,'contexts':self.contexts,
                            'bibliography':self.bibliography,**self.extra}.items():
            (self.path/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(value).encode()))
        return load_inputs(self.path,self.expected)

    def test_exact_inputs(self):
        self.assertEqual(len(self.execute()[0]),1)

    def test_changed_context_rejected(self):
        self.contexts[0]['text']='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_changed_answer_rejected(self):
        self.answers[0]['answer']='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_changed_query_rejected(self):
        self.queries['q']='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_missing_evidence_rejected(self):
        self.contexts=[]
        with self.assertRaises(ValueError):self.execute()

    def test_duplicate_identity_rejected(self):
        self.answers.append(dict(self.answers[0]))
        with self.assertRaises(ValueError):self.execute()

    def test_incomplete_answer_set_rejected(self):
        self.answers=[]
        with self.assertRaises(ValueError):self.execute()

    def test_changed_citation_record_rejected(self):
        self.bibliography['records'][self.record_id]['search_text']='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_wrong_citation_lookup_key_rejected(self):
        self.bibliography['lookups']['task2']['pmid']={'456':self.record_id}
        with self.assertRaises(ValueError):self.execute()

    def test_hashed_title_keys_restore(self):
        self.bibliography['title_keys_hashed']=True
        self.bibliography['lookups']['task2']['title']={sha('source finding'):self.record_id}
        self.assertIn('source finding',self.execute()[3]['task2']['title'])

    def test_derived_context_recipe_restores(self):
        value='Derived: '+self.text
        key=sha(value)
        self.answers[0]['context_ids']=[key]
        self.extra['context_recipes']={key:[{'literal':'Derived: '},{'source':self.source_id,'start':0,'end':len(self.text),'transform':'identity'}]}
        self.assertEqual(self.execute()[2][key],value)

    def test_cyclic_context_recipe_rejected(self):
        key=sha('cycle')
        self.answers[0]['context_ids']=[key]
        self.extra['context_recipes']={key:[{'source':key,'start':0,'end':1,'transform':'identity'}]}
        with self.assertRaises(ValueError):self.execute()

    def test_citation_fields_reconstruct_exactly(self):
        row=self.bibliography['records'][self.record_id]
        row.pop('title');row.pop('search_text');row['meta'].pop('title')
        row.update(restore_meta_title=True,title_recipe=[{'source':self.source_id,'start':0,'end':len('Source finding.'),'transform':'identity'}],
            search_text_recipe=[{'source':self.source_id,'start':0,'end':len(self.text),'transform':'identity'}])
        self.assertEqual(self.execute()[3]['task2']['pmid']['123']['meta']['title'],'Source finding.')

    def test_observed_empty_answer_preserved(self):
        self.answers[0].update(answer='',answer_sha256=sha(''))
        self.assertEqual(self.execute()[0][0]['answer'],'')

    def test_normalization_matches_retained_function_asts(self):
        def functions(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
        exported=functions(ROOT/'scripts/citation_normalization.py')
        for file,names in [('autism_gpt_mvp.py',('_repair_mojibake','_norm_space')),('evaluate_paper_style.py',('normalize_text','normalize_title'))]:
            retained=functions(ROOT/'code_inspection'/file)
            for name in names:self.assertEqual(exported[name],retained[name])

if __name__=='__main__':
    unittest.main()
