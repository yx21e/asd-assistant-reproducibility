"""Recompute available Table 3 metrics from exact acquired answer/evidence text.

Missing judge inputs are reported, never filled with stored scores. Use
--available-only to validate the explicit incomplete scope without a failing exit.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import sys

from replay_paper_inputs import read, require
from rescore_primary_text import reconstruct, sha

ROOT = Path(__file__).resolve().parents[1]


def identity(row):
    return row['task'],row['configuration'],row['example_id']


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def expected_rows(group='main', root=ROOT):
    require(group in ('main','supplement'),'Unknown development scope')
    groups = [r for r in read(root/'evidence/historical/development_scores.json') if r['group']==group]
    rows = [dict(r,task=g['task'],configuration=g['configuration']) for g in groups for r in g['scores']]
    size = 308 if group=='main' else 252
    require(len(groups)==(13 if group=='main' else 11),'Development configuration coverage changed')
    require(len(rows)==size and len({identity(r) for r in rows})==size,'Development target coverage changed')
    return rows


def load_inputs(folder,expected,context_statuses=('run_bound_reconstruction','logged_pipeline_replay','missing_original_judge_inputs')):
    rows = load(folder/'answers.json.gz')
    queries = load(folder/'queries.json.gz')
    contexts = {}
    for r in load(folder/'contexts.json.gz'):
        key = r['context_sha256']
        require(key not in contexts and sha(r['text'])==key,'Duplicate or changed evidence')
        contexts[key] = r['text']
    pending = load(folder/'context_recipes.json.gz')
    while pending:
        completed = []
        for key,parts in pending.items():
            value = reconstruct(parts,contexts)
            if value is not None:
                require(sha(value)==key,'Context recipe hash mismatch')
                require(key not in contexts or contexts[key]==value,'Conflicting context recipe')
                contexts[key] = value
                completed.append(key)
        if not completed:
            break
        pending = {k:v for k,v in pending.items() if k not in completed}
    for key,recipe in load(folder/'query_recipes.json.gz').items():
        value = reconstruct(recipe['parts'],contexts)
        require(value is not None and sha(value)==recipe['sha256']==key,'Missing or changed query source')
        require(key not in queries or queries[key]==value,'Conflicting query')
        queries[key] = value
    require(len(rows)==len(expected) and len({identity(r) for r in rows})==len(rows),'Duplicate or missing response')
    require({identity(r) for r in rows}=={identity(r) for r in expected},'Response identity mismatch')
    for row in rows:
        require(row['query_id'] in queries and sha(queries[row['query_id']])==row['query_id'],'Query hash mismatch')
        if 'answer_recipe' in row:
            value = reconstruct(row['answer_recipe'],contexts)
            require('answer' not in row or row['answer']==value,'Conflicting answer text')
            row['answer'] = value
        require(isinstance(row.get('answer'),str) and sha(row['answer'])==row['answer_sha256'],'Missing or changed answer source')
        require(row['context_status'] in context_statuses,'Unknown context status')
        if row['context_status']=='missing_original_judge_inputs':
            require(row['context_ids']==[],'Deferred inputs cannot be silently substituted')
        else:
            require(row['context_ids'] and all(k in contexts for k in row['context_ids']),'Missing verified context')
    return rows,queries,contexts


def summarize(rows,configurations):
    groups = defaultdict(list)
    for row in rows:
        groups[row['task'],row['configuration']].append(row)
    table = []
    for config in configurations:
        selected = groups[config['task'],config['configuration']]
        require(len(selected)==config['n'],'Incomplete configuration')
        faithful = [r['faithfulness'] for r in selected if r['faithfulness'] is not None]
        table.append({'task':config['task'],'configuration':config['configuration'],'n':len(selected),
            'ar':statistics.mean(r['ar'] for r in selected),
            'faithfulness':statistics.mean(faithful) if len(faithful)==len(selected) else None,
            'faithfulness_scored':len(faithful),'complete':len(faithful)==len(selected)})
    return table


def verify_printed_table(table,printed,group='main'):
    require(group in ('main','supplement'),'Unknown development table scope')
    labels = {'Primary outcome scoring':'Retained reporting configuration',
              'Concise evidence summary A':'Concise evidence summary'}
    require(len(table)==len(printed),'Table row count differs')
    cell_checks,complete_rows = 0,0
    for actual,expected in zip(table,printed):
        if group=='main':
            label = labels.get(actual['configuration'],actual['configuration'])
            require(label==expected[0] and str(actual['n'])==expected[2],'Table row identity mismatch')
        else:
            task_label = 'Task~2' if actual['task']=='task2' else 'Task~3'
            require(expected[:2]==[task_label,actual['configuration']] and str(actual['n'])==expected[-3],'Supplement table identity mismatch')
        require(format(actual['ar'],'.4f')==expected[-1],'Printed AR differs')
        cell_checks += 1
        if actual['faithfulness'] is not None:
            require(format(actual['faithfulness'],'.4f')==expected[-2],'Printed Faithfulness differs')
            cell_checks += 1
            complete_rows += 1
    return cell_checks,complete_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--bge-dir',type=Path,required=True)
    parser.add_argument('--minilm-dir',type=Path)
    parser.add_argument('--scope',choices=('main','supplement'),default='main')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--available-only',action='store_true')
    args = parser.parse_args()
    require(not args.out.exists(),'Choose a new output directory')
    wanted = expected_rows(args.scope)
    rows,queries,contexts = load_inputs(args.inputs,wanted)
    config_file = ROOT/'paper_results'/('development_scoring.json' if args.scope=='main' else 'additional_development_scoring.json')
    config = read(config_file)
    require(config['records']==len(rows),'Configuration record count mismatch')
    targets = {identity(r):r for r in wanted}
    supplied_models = {'BAAI/bge-base-en-v1.5':args.bge_dir,'sentence-transformers/all-MiniLM-L6-v2':args.minilm_dir}
    require(set(config['models'])<=set(supplied_models),'Unexpected encoder family')
    models = {name:supplied_models[name] for name in config['models']}
    require(all(path is not None for path in models.values()),'Supply every encoder required by this scope')
    for name,path in models.items():
        for asset,digest in config['models'][name]['files_sha256'].items():
            resolved = (path/asset).resolve()
            require(resolved.is_relative_to(path.resolve()) and resolved.is_file(),'Missing encoder asset')
            require(file_hash(resolved)==digest,'Encoder asset differs from retained snapshot')
    args.out.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for key in ('HF_HOME','TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TEMP','TMP'):
        path = args.out.resolve()/'cache'/key.lower()
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(path)
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    encoders = {name:SentenceTransformer(str(path),device=args.device,local_files_only=True) for name,path in models.items()}
    computed,mismatches,deferred = [],[],[]
    maxima = {'ar':0.0,'faithfulness':0.0}
    comparisons = dict.fromkeys(maxima,0)
    for setting in config['configurations']:
        file = ROOT/setting['scorer_file']
        require(file.resolve().is_relative_to(ROOT.resolve()) and file_hash(file)==setting['scorer_sha256'],'Scoring source changed')
        spec = importlib.util.spec_from_file_location(setting['id'],file)
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        encoder = encoders[setting['model']]
        selected = [r for r in rows if (r['task'],r['configuration'])==(setting['task'],setting['configuration'])]
        require(len(selected)==setting['n'],'Scoring configuration incomplete')
        for row in selected:
            task,answer = row['task'],row['answer']
            params = {'query':queries[row['query_id']],'answer':scorer.answer_body_for_relevance(task,answer),'embed_model':encoder}
            signature = inspect.signature(scorer.answer_relevance).parameters
            if 'task' in signature:
                params['task'] = task
            if 'mode' in signature:
                params['mode'] = setting['ar_mode']
            values = {'ar':scorer.answer_relevance(**params),'faithfulness':None}
            if row['context_status'] in ('run_bound_reconstruction','logged_pipeline_replay'):
                params = {'task':task,'answer':answer,'contexts':[contexts[k] for k in row['context_ids']],'embed_model':encoder}
                if 'mode' in inspect.signature(scorer.faithfulness_score).parameters:
                    params['mode'] = setting['faithfulness_mode']
                values['faithfulness'] = scorer.faithfulness_score(**params)
            else:
                deferred.append({'task':task,'configuration':row['configuration'],'example_id':row['example_id'],
                                 'reason':'Original external judge/refined-retrieval inputs not recovered.'})
            expected = targets[identity(row)]
            for metric,value in values.items():
                if value is None:
                    continue
                require(math.isfinite(value),'Nonfinite computed metric')
                difference = abs(value-expected[metric])
                comparisons[metric] += 1
                maxima[metric] = max(maxima[metric],difference)
                if difference>1e-6:
                    mismatches.append({'identity':identity(row),'metric':metric,'computed':value,'expected':expected[metric]})
            computed.append({k:row[k] for k in ('task','configuration','example_id')} | values)
        print(json.dumps({'configuration':setting['id'],'records':len(computed),'mismatches':len(mismatches)}),flush=True)
    (args.out/'RESCORED.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in computed),encoding='utf-8',newline='\n')
    table = summarize(computed,config['configurations'])
    table_id = 'main_table_3' if args.scope=='main' else 'supplement_table_10'
    printed = next(r['expected_rows'] for r in read(ROOT/'paper_results/inventory.json')['items'] if r['id']==table_id)
    cell_checks,complete_rows = verify_printed_table(table,printed,args.scope)
    table_file = 'TABLE_3.json' if args.scope=='main' else 'TABLE_S10.json'
    (args.out/table_file).write_text(json.dumps(table,indent=2)+'\n',encoding='utf-8')
    complete_key = 'table3_text_replay_complete' if args.scope=='main' else 'supplement_table10_text_replay_complete'
    report = {'available_checks_passed':not mismatches,complete_key:not mismatches and not deferred,
        'records':len(rows),'queries':len(queries),'metric_comparisons':comparisons,'max_abs_difference':maxima,
        'mismatches':mismatches,'deferred_faithfulness':deferred,'complete_table_rows':complete_rows,
        'printed_metric_cells_verified':cell_checks,'full_paper_complete':False,
        'context_provenance':dict((status,sum(r['context_status']==status for r in rows))
            for status in sorted({r['context_status'] for r in rows})),
        'new_answers':0,'paid_api_calls':0,
        'input_sha256':{p.name:file_hash(p) for p in args.inputs.glob('*.json.gz')},
        'scoring_configuration_sha256':file_hash(config_file),'scope':args.scope,'paper_item':table_id}
    (args.out/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('available_checks_passed',complete_key,'metric_comparisons','complete_table_rows','printed_metric_cells_verified')}))
    return 0 if not mismatches and (args.available_only or not deferred) else 1


if __name__ == '__main__':
    sys.exit(main())
