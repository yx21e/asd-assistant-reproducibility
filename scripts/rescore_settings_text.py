"""Rescore the paper and lexical evidence-setting streams without mixing them."""
import argparse
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import sys

from replay_paper_inputs import read,require,CONFIGS
from rescore_development_text import load_inputs,file_hash
from rescore_primary_text import check_model

ROOT=Path(__file__).resolve().parents[1]
COUNT_FIELDS=('grounded_token_count','answer_token_count','anchor_hits','anchor_count')


def expected_rows():
    rows=read(ROOT/'paper_results/data/evidence_settings.json')
    require(len(rows)==448,'Evidence-setting target coverage changed')
    return [dict(row,task='task3') for row in rows]


def validate_streams(rows,expected):
    target={(r['configuration'],r['example_id']):r for r in expected}
    require(len(target)==len(rows)==448,'Evidence-setting identity count changed')
    require({(r['configuration'],r['example_id']) for r in rows}==set(target),'Missing or duplicate stream record')
    for row in rows:
        wanted=target[row['configuration'],row['example_id']]
        require(row.get('stream')==wanted['record_type'],'Paper and lexical streams must not be interchanged')
        status='recorded_contexts' if row['stream']=='lexical_counts' else 'run_bound_reconstruction'
        require(row['context_status']==status,'Context provenance differs from recorded stream')
        if row['stream']=='lexical_counts':
            require(isinstance(row.get('topic'),str) and isinstance(row.get('anchors'),list),'Missing topic/anchor inputs')
    return target


def lexical_score(scorer,answer,contexts,topic,anchors):
    anchors=anchors or scorer.topic_anchor_terms(topic)
    words=scorer.content_tokens(answer)
    sources=set(scorer.content_tokens('\n'.join(contexts)))
    result={'grounded_token_count':sum(word in sources for word in words),'answer_token_count':len(words),
            'anchor_hits':scorer.count_anchor_hits(answer,anchors),'anchor_count':len(anchors)}
    result['grounded']=result['grounded_token_count']/len(words) if words else 0.0
    result['anchor']=result['anchor_hits']/len(anchors) if anchors else 0.0
    require(result['grounded']==scorer.grounded_token_ratio(answer,contexts),'Grounding implementation mismatch')
    return result


def summarize(computed):
    table=[]
    for config in CONFIGS:
        paper=[r for r in computed if r['configuration']==config and r['stream']=='paper_scores']
        lexical=[r for r in computed if r['configuration']==config and r['stream']=='lexical_counts']
        require(len(paper)==len(lexical)==28,'Evidence-setting denominator changed')
        table.append({'configuration':config,'n_paper':28,'n_lexical':28,
            'faithfulness':statistics.mean(r['faithfulness'] for r in paper),
            'ar':statistics.mean(r['ar'] for r in paper),
            'grounded':statistics.mean(r['grounded'] for r in lexical),
            'anchor':statistics.mean(r['anchor'] for r in lexical)})
    return table


def module(path,expected_hash):
    require(path.resolve().is_relative_to(ROOT.resolve()) and file_hash(path)==expected_hash,'Scoring code changed')
    spec=importlib.util.spec_from_file_location(path.stem,path)
    scorer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--embedding-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    require(not args.out.exists(),'Choose a new output directory')
    expected=expected_rows()
    rows,queries,contexts=load_inputs(args.inputs,expected,context_statuses=('run_bound_reconstruction','recorded_contexts'))
    targets=validate_streams(rows,expected)
    config=read(ROOT/'paper_results/settings_scoring.json')
    require([c['configuration'] for c in config['configurations']]==list(CONFIGS),'Configuration order changed')
    check_model(args.embedding_dir,read(ROOT/'paper_results/text_scoring_model.json'))
    args.out.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for key in ('HF_HOME','TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TEMP','TMP'):
        folder=args.out.resolve()/'cache'/key.lower()
        folder.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(folder)
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    encoder=SentenceTransformer(str(args.embedding_dir),device=args.device,local_files_only=True)
    lexical=module(ROOT/config['lexical_scorer_file'],config['lexical_scorer_sha256'])
    computed,mismatches=[],[]
    checks={'paper_metric_comparisons':0,'lexical_count_comparisons':0,'lexical_ratio_comparisons':0}
    maxima={'faithfulness':0.0,'ar':0.0}
    for setting in config['configurations']:
        scorer=module(ROOT/setting['scorer_file'],setting['scorer_sha256'])
        selected=[r for r in rows if r['configuration']==setting['configuration']]
        for row in selected:
            wanted=targets[row['configuration'],row['example_id']]
            evidence=[contexts[k] for k in row['context_ids']]
            if row['stream']=='paper_scores':
                params={'task':'task3','answer':row['answer'],'contexts':evidence,'embed_model':encoder}
                if 'mode' in inspect.signature(scorer.faithfulness_score).parameters:params['mode']=setting['faithfulness_mode']
                faithfulness=scorer.faithfulness_score(**params)
                params={'query':queries[row['query_id']],'answer':scorer.answer_body_for_relevance('task3',row['answer']),'embed_model':encoder}
                signature=inspect.signature(scorer.answer_relevance).parameters
                if 'mode' in signature:params['mode']=setting['ar_mode']
                if 'task' in signature:params['task']='task3'
                values={'faithfulness':faithfulness,'ar':scorer.answer_relevance(**params)}
                for metric,value in values.items():
                    require(math.isfinite(value),'Nonfinite computed score')
                    difference=abs(value-wanted[metric])
                    maxima[metric]=max(maxima[metric],difference)
                    checks['paper_metric_comparisons']+=1
                    if difference>1e-6:mismatches.append({'configuration':row['configuration'],'example_id':row['example_id'],'metric':metric,'computed':value,'expected':wanted[metric]})
            else:
                values=lexical_score(lexical,row['answer'],evidence,row['topic'],row['anchors'])
                for metric in COUNT_FIELDS:
                    checks['lexical_count_comparisons']+=1
                    if values[metric]!=wanted[metric]:mismatches.append({'configuration':row['configuration'],'example_id':row['example_id'],'metric':metric,'computed':values[metric],'expected':wanted[metric]})
                for metric,num,den in (('grounded','grounded_token_count','answer_token_count'),('anchor','anchor_hits','anchor_count')):
                    target=wanted[num]/wanted[den] if wanted[den] else 0.0
                    checks['lexical_ratio_comparisons']+=1
                    if values[metric]!=target:mismatches.append({'configuration':row['configuration'],'example_id':row['example_id'],'metric':metric,'computed':values[metric],'expected':target})
            computed.append({k:row[k] for k in ('configuration','stream','example_id')}|values)
        print(json.dumps({'configuration':setting['configuration'],'records':len(computed),'mismatches':len(mismatches)}),flush=True)
    (args.out/'RESCORED.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in computed),encoding='utf-8',newline='\n')
    table=summarize(computed)
    printed=next(r['expected_rows'] for r in read(ROOT/'paper_results/inventory.json')['items'] if r['id']=='supplement_table_12')
    plotted=read(ROOT/'evidence/historical/plot_payload.json')['optional_stack']
    require(len(printed)==len(plotted)==len(table)==8,'Table/plot configuration coverage changed')
    for actual,expected_cells,plot in zip(table,printed,plotted):
        require([format(actual[k],'.4f') for k in ('faithfulness','ar','grounded','anchor')]==expected_cells[2:],'Printed settings table differs')
        for metric,field in (('faithfulness','paper_faithfulness'),('ar','paper_ar'),('grounded','real_grounded'),('anchor','real_anchor')):
            require(abs(actual[metric]-plot[field])<=1e-6,'Evidence-settings plot differs')
    (args.out/'TABLE_S12.json').write_text(json.dumps(table,indent=2)+'\n',encoding='utf-8')
    report={'passed':not mismatches,'evidence_settings_text_replay_complete':not mismatches,
        'records':len(rows),'distinct_questions':len(queries),'paper_records':224,'lexical_records':224,
        **checks,'max_abs_difference':maxima,'mismatches':mismatches,'printed_metric_cells_verified':32,
        'plot_values_verified':32,'full_paper_complete':False,'new_answers':0,'paid_api_calls':0,
        'context_provenance':{'paper_scores':'Deterministic run-bound reconstruction; original prediction files lack selected-context hashes.',
                              'lexical_counts':'Exact selected contexts stored in retained lexical-evaluation logs.'},
        'input_sha256':{p.name:file_hash(p) for p in args.inputs.glob('*.json.gz')},
        'scoring_configuration_sha256':file_hash(ROOT/'paper_results/settings_scoring.json')}
    (args.out/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('passed','records','paper_metric_comparisons','lexical_count_comparisons','lexical_ratio_comparisons','printed_metric_cells_verified')}))
    return 0 if not mismatches else 1


if __name__=='__main__':sys.exit(main())
