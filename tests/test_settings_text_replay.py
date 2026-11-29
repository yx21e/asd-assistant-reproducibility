"""Artificial fixtures protect the separation of settings evaluation streams."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from rescore_settings_text import validate_streams,lexical_score,summarize,CONFIGS


class SettingsStreamsTests(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.expected=[]
        for config in CONFIGS:
            for stream,prefix in (('paper_scores','p'),('lexical_counts','l')):
                for i in range(28):
                    identity={'configuration':config,'example_id':prefix+str(i)}
                    self.expected.append(dict(identity,record_type=stream))
                    self.rows.append(dict(identity,stream=stream,topic='fixture',anchors=[],
                        context_status='recorded_contexts' if stream=='lexical_counts' else 'run_bound_reconstruction'))

    def test_two_streams_validate(self):
        self.assertEqual(len(validate_streams(self.rows,self.expected)),448)

    def test_stream_substitution_rejected(self):
        self.rows[0]['stream']='lexical_counts'
        with self.assertRaises(ValueError):validate_streams(self.rows,self.expected)

    def test_recorded_provenance_cannot_replace_paper_reconstruction(self):
        self.rows[0]['context_status']='recorded_contexts'
        with self.assertRaises(ValueError):validate_streams(self.rows,self.expected)

    def test_lexical_provenance_cannot_be_assumed(self):
        self.rows[28]['context_status']='run_bound_reconstruction'
        with self.assertRaises(ValueError):validate_streams(self.rows,self.expected)

    def test_missing_record_rejected(self):
        with self.assertRaises(ValueError):validate_streams(self.rows[:-1],self.expected)

    def test_duplicate_record_rejected(self):
        self.rows[1]=dict(self.rows[0])
        with self.assertRaises(ValueError):validate_streams(self.rows,self.expected)

    def test_missing_topic_rejected(self):
        self.rows[28].pop('topic')
        with self.assertRaises(ValueError):validate_streams(self.rows,self.expected)

    def test_anchor_strings_not_accepted_as_lists(self):
        self.rows[28]['anchors']='fixture'
        with self.assertRaises(ValueError):validate_streams(self.rows,self.expected)


class SettingsLexicalTests(unittest.TestCase):
    def setUp(self):
        tokens=lambda text:re.findall(r'\w+',text.lower())
        def grounded(answer,contexts):
            words=tokens(answer)
            source=set(tokens('\n'.join(contexts)))
            return sum(w in source for w in words)/len(words) if words else 0.0
        self.scorer=SimpleNamespace(content_tokens=tokens,grounded_token_ratio=grounded,
            topic_anchor_terms=lambda topic:['alpha','beta'],
            count_anchor_hits=lambda answer,anchors:sum(a in tokens(answer) for a in anchors))

    def test_repeated_answer_tokens_count_individually(self):
        result=lexical_score(self.scorer,'alpha alpha gamma',['alpha'],'fixture',[])
        self.assertEqual(result['grounded_token_count'],2)
        self.assertEqual(result['answer_token_count'],3)
        self.assertEqual(result['grounded'],2/3)

    def test_empty_answer_ratios_are_zero(self):
        result=lexical_score(self.scorer,'',[],'fixture',[])
        self.assertEqual(result['grounded'],0)
        self.assertEqual(result['anchor'],0)

    def test_explicit_anchors_override_topic_defaults(self):
        result=lexical_score(self.scorer,'gamma',['gamma'],'fixture',['gamma'])
        self.assertEqual(result['anchor_count'],1)
        self.assertEqual(result['anchor_hits'],1)

    def test_no_source_gives_zero_grounding(self):
        self.assertEqual(lexical_score(self.scorer,'alpha',[],'fixture',[])['grounded'],0)


class SettingsSummaryTests(unittest.TestCase):
    def rows(self):
        return [dict(configuration=config,stream=stream,faithfulness=0.1,ar=0.2,grounded=0.3,anchor=0.4)
                for config in CONFIGS for stream in ('paper_scores','lexical_counts') for _ in range(28)]

    def test_means_use_the_correct_stream(self):
        rows=self.rows()
        for row in rows:
            if row['stream']=='paper_scores':row.update(grounded=999,anchor=999)
            else:row.update(faithfulness=999,ar=999)
        result=summarize(rows)
        self.assertEqual(len(result),8)
        for row in result:
            self.assertAlmostEqual(row['faithfulness'],0.1)
            self.assertAlmostEqual(row['ar'],0.2)
            self.assertAlmostEqual(row['grounded'],0.3)
            self.assertAlmostEqual(row['anchor'],0.4)

    def test_smaller_denominator_rejected(self):
        with self.assertRaises(ValueError):summarize(self.rows()[:-1])

    def test_scoring_function_asts_match_their_sources(self):
        config=json.loads((ROOT/'paper_results/settings_scoring.json').read_text())
        self.assertEqual(len(config['configurations']),8)
        for item in config['configurations']:
            path=ROOT/item['scorer_file']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),item['scorer_sha256'])
            for node in ast.parse(path.read_text(encoding='utf-8')).body:
                if isinstance(node,ast.FunctionDef):
                    actual=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
                    self.assertEqual(actual,item['function_provenance'][node.name]['ast_sha256'])

    def test_lexical_function_asts_match_retained_code(self):
        config=json.loads((ROOT/'paper_results/settings_scoring.json').read_text())
        exported=ast.parse((ROOT/config['lexical_scorer_file']).read_text(encoding='utf-8'))
        exported={n.name:ast.dump(n,include_attributes=False) for n in exported.body if isinstance(n,ast.FunctionDef)}
        for item in config['lexical_function_provenance']:
            source=ast.parse((ROOT/'code_inspection'/item['file']).read_text(encoding='utf-8'))
            for node in source.body:
                if isinstance(node,ast.FunctionDef) and node.name in item['names']:
                    self.assertEqual(exported[node.name],ast.dump(node,include_attributes=False))


if __name__=='__main__':unittest.main()
