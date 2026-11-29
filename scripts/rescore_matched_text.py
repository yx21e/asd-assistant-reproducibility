"""Recompute Table 1 metrics from retained answers, contexts and citation data."""
import argparse
import gzip
import hashlib
import json
import math
import os
import statistics
from pathlib import Path
import sys

from replay_paper_inputs import read, records, require
from rescore_primary_text import check_model, reconstruct, sha
from citation_normalization import normalize_title

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('faithfulness','ar','ar_without_question_lead','equal_unit_faithfulness','G','S','csr','cvr')

def identity(row):
    return row['task'],row['example_id'],row['configuration']

def record_digest(row):
    return sha(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')))

def table_1_from_scores(computed, paper):
    table=[]
    for task in ('task2','task3'):
        for arm in ('task_conditioned','shared_pool_retained_selection','shared_pool_plain_topk'):
            selected=[r for r in computed if r['task']==task and r['configuration']==arm]
            require(len(selected)==(100 if task=='task2' else 98),'Incomplete Table 1 group')
            table.append({'task':task,'configuration':arm,'n':len(selected),
                **{k:statistics.mean(r[k] for r in selected) for k in ('faithfulness','ar','csr','cvr','ar_without_question_lead')}})
    for actual,expected_row in zip(table,paper['expected_rows']):
        values=[str(actual['n'])]+[format(actual[k],'.4f') for k in ('faithfulness','ar','csr','cvr','ar_without_question_lead')]
        require(values==expected_row[2:],'Recomputed Table 1 differs from the printed table')
    require(len(table)==len(paper['expected_rows'])==6,'Incomplete Table 1 reconstruction')
    return table

def load_inputs(folder, expected):
    def load(name):
        return json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes()))
    answers,queries,evidence,bibliography = [load(n) for n in ('answers','queries','contexts','bibliography')]
    require(len({identity(r) for r in answers}) == len(answers), 'Duplicate answer identity')
    require({identity(r) for r in answers} == {identity(r) for r in expected}, 'Incomplete matched answer coverage')
    contexts = {}
    for row in evidence:
        require(sha(row['text']) == row['context_sha256'], 'Evidence hash mismatch')
        require(row['context_sha256'] not in contexts, 'Duplicate evidence identity')
        contexts[row['context_sha256']] = row['text']
    if (folder/'context_recipes.json.gz').exists():
        pending = load('context_recipes')
        while pending:
            progress = []
            for key,recipe in pending.items():
                value = reconstruct(recipe,contexts)
                if value is not None:
                    require(sha(value) == key, 'Evidence reconstruction mismatch')
                    require(key not in contexts or contexts[key] == value, 'Conflicting reconstructed evidence')
                    contexts[key] = value
                    progress.append(key)
            if not progress:
                break
            pending = {k:v for k,v in pending.items() if k not in progress}
    if (folder/'query_recipes.json.gz').exists():
        for key,recipe in load('query_recipes').items():
            value = reconstruct(recipe['parts'],contexts)
            require(value is not None and sha(value) == recipe['sha256'], 'Missing or changed query recipe source')
            queries[key] = value
    resolved = {}
    for key,original in bibliography['records'].items():
        row = dict(original)
        for field in ('title','search_text'):
            if field+'_recipe' in row:
                row[field] = reconstruct(row.pop(field+'_recipe'),contexts)
            require(isinstance(row.get(field),str), 'Missing citation source text')
        if row.pop('restore_meta_title',False):
            row['meta'] = dict(row['meta'],title=row['title'])
        require(record_digest(row) == key, 'Citation record reconstruction mismatch')
        resolved[key] = row
    lookups = {}
    for task,maps in bibliography['lookups'].items():
        lookups[task] = {'pmid':{},'title':{}}
        for kind,entries in maps.items():
            require(kind in ('pmid','title'),'Unknown citation key type')
            for key,identifier in entries.items():
                require(identifier in resolved,'Unknown citation record')
                row = resolved[identifier]
                actual = row['pmid'] if kind == 'pmid' else normalize_title(row['title'])
                wanted = sha(actual) if kind == 'title' and bibliography.get('title_keys_hashed') else actual
                require(wanted == key,'Citation lookup identity mismatch')
                lookups[task][kind][actual] = row
    expected_map = {identity(r):r for r in expected}
    for row in answers:
        require(row['query_id'] in queries,'Missing query text')
        if 'answer_recipe' in row:
            row['answer'] = reconstruct(row['answer_recipe'],contexts)
        require(isinstance(row.get('answer'),str) and sha(row['answer']) == row['answer_sha256'], 'Missing or changed answer')
        require(all(key in contexts for key in row['context_ids']),'Missing selected evidence')
        require(row['task'] in lookups,'Missing task bibliography')
        if 'query_sha256' in row:
            require(sha(queries[row['query_id']]) == row['query_sha256'],'Query hash mismatch')
        require(identity(row) in expected_map,'Unexpected record')
    return answers,queries,contexts,lookups

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--embedding-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args = parser.parse_args()
    require(not args.out.exists(),'Choose a new output directory')
    expected = records(ROOT/'evidence/matched/outputs.jsonl')
    require(len(expected) == 594,'Matched benchmark coverage changed')
    rows,queries,contexts,bibliography = load_inputs(args.inputs,expected)
    check_model(args.embedding_dir,read(ROOT/'paper_results/text_scoring_model.json'))
    args.out.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for key in ('HF_HOME','TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TEMP','TMP'):
        path = args.out.resolve()/'cache'/key.lower()
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(path)
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    sys.path.insert(0,str(ROOT/'code_inspection'))
    import evaluate_paper_style as ev
    from retained_score_answer import score_answer
    torch.set_num_threads(4)
    class Encoder:
        def __init__(self):
            self.model = SentenceTransformer(str(args.embedding_dir),device=args.device,local_files_only=True)
            self.cache = {}
        def encode(self,texts,**kwargs):
            absent = list(dict.fromkeys(t for t in texts if t not in self.cache))
            if absent:
                self.cache.update(zip(absent,self.model.encode(absent,**kwargs)))
            return np.asarray([self.cache[t] for t in texts],dtype='float32')
    encoder = Encoder()
    targets = {identity(r):r for r in expected}
    maxima = {k:0.0 for k in METRICS}
    mismatches,comparisons,computed = [],0,[]
    with (args.out/'RESCORED.jsonl').open('w',encoding='utf-8',newline=chr(10)) as output:
        for i,row in enumerate(rows):
            task,query,answer = row['task'],queries[row['query_id']],row['answer']
            values = score_answer(ev,task,query,answer,[contexts[k] for k in row['context_ids']],encoder)
            if not answer:
                for key in ('faithfulness','ar','ar_without_question_lead'):
                    values[key] = 0.0
            csr,cvr,verified,cited,diagnostics = ev.citation_support_rate(task=task,answer=answer,
                bibliography=bibliography[task],query=query,citation_mode='paper_proxy',row_topic=str(row.get('topic') or ''))
            values.update(csr=csr,cvr=cvr,verified_citations=verified,detected_citations=cited)
            target = targets[identity(row)]
            for metric in METRICS+('verified_citations','detected_citations'):
                wanted = target.get(metric,row.get(metric))
                actual = values.get(metric)
                comparisons += 1
                if actual is None or wanted is None:
                    good = actual is wanted
                else:
                    require(math.isfinite(actual) and math.isfinite(wanted),'Nonfinite score')
                    difference = abs(actual-wanted)
                    if metric in maxima:
                        maxima[metric] = max(maxima[metric],difference)
                    good = difference <= (1e-6 if metric in METRICS else 0)
                if not good:
                    mismatches.append({'identity':identity(row),'metric':metric,'computed':actual,'expected':wanted})
            if diagnostics != row['citation_diagnostics']:
                mismatches.append({'identity':identity(row),'metric':'citation_diagnostics'})
            scored = {k:row[k] for k in ('task','example_id','configuration')} | {k:values[k] for k in METRICS+('verified_citations','detected_citations')}
            computed.append(scored)
            output.write(json.dumps(scored,separators=(',',':'))+chr(10))
            if (i+1)%25 == 0:
                print(json.dumps({'rescored':i+1,'total':len(rows),'mismatches':len(mismatches)}),flush=True)
    paper = next(r for r in read(ROOT/'paper_results/inventory.json')['items'] if r['id']=='main_table_1')
    table = table_1_from_scores(computed,paper)
    (args.out/'TABLE_1.json').write_text(json.dumps(table,indent=2)+chr(10),encoding='utf-8',newline=chr(10))
    report = {'passed':not mismatches,'records':len(rows),'metric_and_count_comparisons':comparisons,
        'citation_diagnostic_comparisons':len(rows),'metrics':list(METRICS),'max_abs_difference':maxima,
        'printed_table_1_rows_verified':len(table),
        'mismatches':mismatches,'tolerance':1e-6,'citation_mode':'paper_proxy',
        'scope':'Matched retrieval Table 1 saved-answer scoring, including task-scoped CSR/CVR.',
        'fresh_training_or_generation':False,'paid_api_calls':0,'whole_paper_complete':False}
    (args.out/'REPORT.json').write_text(json.dumps(report,indent=2)+chr(10),encoding='utf-8',newline=chr(10))
    print(json.dumps({k:v for k,v in report.items() if k!='mismatches'}),flush=True)
    require(not mismatches,'Retained scoring mismatch; no results were replaced')

if __name__ == '__main__':
    main()
