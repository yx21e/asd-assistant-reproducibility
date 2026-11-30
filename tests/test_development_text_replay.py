"""Artificial fixtures check exact inputs and honest partial-scope reporting."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from rescore_development_text import load_inputs,sha,summarize,verify_printed_table


class DevelopmentInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.text = 'Fixture source finding.'
        self.key = sha(self.text)
        self.query = 'Fixture question?'
        self.answers = [{'task':'task2','configuration':'fixture','example_id':'fixture',
            'query_id':sha(self.query),'answer':'Fixture answer.','answer_sha256':sha('Fixture answer.'),
            'context_ids':[self.key],'context_status':'run_bound_reconstruction'}]
        self.expected = [{k:self.answers[0][k] for k in ('task','configuration','example_id')}]
        self.contexts = [{'context_sha256':self.key,'text':self.text}]
        self.queries = {sha(self.query):self.query}
        self.recipes = {}

    def execute(self):
        for name,value in {'answers':self.answers,'queries':self.queries,'contexts':self.contexts,
                           'context_recipes':self.recipes,'query_recipes':{}}.items():
            (self.folder/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(value).encode()))
        return load_inputs(self.folder,self.expected)

    def test_valid_input(self):
        self.assertEqual(self.execute()[0][0]['answer'],'Fixture answer.')

    def test_logged_pipeline_context_is_accepted(self):
        self.answers[0]['context_status']='logged_pipeline_replay'
        self.assertEqual(self.execute()[0][0]['context_ids'],[self.key])

    def test_logged_pipeline_requires_actual_context(self):
        self.answers[0].update(context_status='logged_pipeline_replay',context_ids=[])
        with self.assertRaises(ValueError):self.execute()

    def test_changed_answer_rejected(self):
        self.answers[0]['answer']='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_changed_question_rejected(self):
        self.queries[sha(self.query)]='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_changed_source_rejected(self):
        self.contexts[0]['text']='Changed'
        with self.assertRaises(ValueError):self.execute()

    def test_missing_context_rejected(self):
        self.contexts=[]
        with self.assertRaises(ValueError):self.execute()

    def test_duplicate_response_rejected(self):
        self.answers.append(dict(self.answers[0]))
        with self.assertRaises(ValueError):self.execute()

    def test_missing_response_rejected(self):
        self.answers=[]
        with self.assertRaises(ValueError):self.execute()

    def test_unknown_status_rejected(self):
        self.answers[0]['context_status']='assumed_good'
        with self.assertRaises(ValueError):self.execute()

    def test_deferred_contexts_not_invented(self):
        self.answers[0].update(context_status='missing_original_judge_inputs',context_ids=[])
        self.contexts=[]
        self.assertEqual(self.execute()[0][0]['context_ids'],[])

    def test_deferred_context_substitution_rejected(self):
        self.answers[0]['context_status']='missing_original_judge_inputs'
        with self.assertRaises(ValueError):self.execute()

    def test_source_offset_answer_restores(self):
        row=self.answers[0]
        row.pop('answer')
        row.update(answer_sha256=self.key,answer_recipe=[{'source':self.key,'start':0,'end':len(self.text),'transform':'identity'}])
        self.assertEqual(self.execute()[0][0]['answer'],self.text)

    def test_conflicting_answer_recipe_rejected(self):
        self.answers[0]['answer_recipe']=[{'source':self.key,'start':0,'end':len(self.text),'transform':'identity'}]
        with self.assertRaises(ValueError):self.execute()

    def test_cyclic_recipe_rejected(self):
        self.recipes={self.key:[{'source':self.key,'start':0,'end':len(self.text),'transform':'identity'}]}
        self.contexts=[]
        with self.assertRaises(ValueError):self.execute()

    def test_exact_derived_context(self):
        text='Selected: '+self.text
        key=sha(text)
        self.answers[0]['context_ids']=[key]
        self.recipes={key:[{'literal':'Selected: '},{'source':self.key,'start':0,'end':len(self.text),'transform':'identity'}]}
        self.assertEqual(self.execute()[2][key],text)


class DevelopmentTableTests(unittest.TestCase):
    def test_missing_score_does_not_become_partial_mean(self):
        rows=[{'task':'task2','configuration':'fixture','ar':0.8,'faithfulness':0.6},
              {'task':'task2','configuration':'fixture','ar':0.9,'faithfulness':None}]
        result=summarize(rows,[{'task':'task2','configuration':'fixture','n':2}])[0]
        self.assertIsNone(result['faithfulness'])
        self.assertFalse(result['complete'])
        self.assertAlmostEqual(result['ar'],0.85)

    def test_configuration_cardinality_required(self):
        with self.assertRaises(ValueError):summarize([],[{'task':'task2','configuration':'fixture','n':2}])

    def test_paper_label_alias_preserves_numbers(self):
        row={'configuration':'Primary outcome scoring','n':20,'ar':0.5,'faithfulness':0.6}
        self.assertEqual(verify_printed_table([row],[['Retained reporting configuration','', '20','0.6000','0.5000']]),(2,1))

    def test_wrong_printed_label_rejected(self):
        row={'configuration':'fixture','n':20,'ar':0.5,'faithfulness':0.6}
        with self.assertRaises(ValueError):verify_printed_table([row],[['different','', '20','0.6000','0.5000']])

    def test_missing_cell_never_counted_verified(self):
        row={'configuration':'fixture','n':20,'ar':0.5,'faithfulness':None}
        self.assertEqual(verify_printed_table([row],[['fixture','', '20','0.6000','0.5000']]),(1,0))

    def test_all_scoring_functions_match_recorded_asts(self):
        config=json.loads((ROOT/'paper_results/development_scoring.json').read_text())
        self.assertEqual(len(config['configurations']),13)
        for row in config['configurations']:
            path=ROOT/row['scorer_file']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),row['scorer_sha256'])
            for node in ast.parse(path.read_text(encoding='utf-8')).body:
                if isinstance(node,ast.FunctionDef):
                    actual=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
                    self.assertEqual(actual,row['function_provenance'][node.name]['ast_sha256'])


if __name__=='__main__':
    unittest.main()
