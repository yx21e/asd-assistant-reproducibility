"""Check the development package without claiming unavailable metric inputs."""
from collections import Counter
import hashlib
from pathlib import Path

from replay_paper_inputs import read,require
from rescore_development_text import expected_rows,identity,load,sha

ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    folder = root/'text_inputs/development'
    answers = load(folder/'answers.json.gz')
    queries = load(folder/'queries.json.gz')
    query_recipes = load(folder/'query_recipes.json.gz')
    contexts = load(folder/'contexts.json.gz')
    recipes = load(folder/'context_recipes.json.gz')
    index = load(folder/'evidence_index.json.gz')
    expected = expected_rows()
    require(len(answers)==len(expected)==308,'Development record coverage changed')
    require(len({identity(r) for r in answers})==308,'Duplicate development response')
    require({identity(r) for r in answers}=={identity(r) for r in expected},'Development response identity changed')
    require(Counter(r['context_status'] for r in answers)=={'run_bound_reconstruction':306,'missing_original_judge_inputs':2},'Context availability changed without review')
    deferred = {(r['task'],r['configuration'],r['example_id']) for r in answers if r['context_status']=='missing_original_judge_inputs'}
    require(deferred=={('task2','Reference consistency check','task2_IRF2BPL_2'),
                       ('task3','Reference consistency check','task3_realistic_17')},'Unexpected deferred records')
    available = {r['context_sha256'] for r in index}
    require(len(available)==len(index)==264,'Duplicate or changed source index')
    require(len(contexts)==40 and len({r['context_sha256'] for r in contexts})==40,'Reviewed roots changed')
    for row in contexts:
        require(sha(row['text'])==row['context_sha256'] and row['context_sha256'] in available,'Distributed context integrity mismatch')
    for key,value in queries.items():
        require(sha(value)==key,'Query hash mismatch')
    require(len(set(queries)|set(query_recipes))==68,'Query coverage changed')
    pending = dict(recipes)
    while pending:
        ready = [k for k,parts in pending.items() if all(p['source'] in available for p in parts if 'source' in p)]
        require(ready,'Missing or cyclic evidence recipe')
        available.update(ready)
        pending = {k:v for k,v in pending.items() if k not in ready}
    def references(parts):
        for p in parts:
            if 'literal' in p:
                require(set(p)=={'literal'} and isinstance(p['literal'],str),'Invalid literal')
            else:
                require(set(p)=={'source','start','end','transform'} and p['source'] in available,'Unknown source reference')
                require(type(p['start']) is int and type(p['end']) is int and 0<=p['start']<p['end'],'Invalid offsets')
                require(p['transform'] in ('identity','lower','upper','title'),'Unknown source transform')
    for parts in recipes.values():references(parts)
    for key,row in query_recipes.items():
        require(row['sha256']==key,'Query recipe identity mismatch')
        references(row['parts'])
    for row in answers:
        require(row['query_id'] in queries or row['query_id'] in query_recipes,'Missing question')
        require(('answer' in row)!=('answer_recipe' in row),'Ambiguous answer representation')
        if 'answer' in row:require(sha(row['answer'])==row['answer_sha256'],'Answer hash mismatch')
        else:references(row['answer_recipe'])
        if row['context_status']=='run_bound_reconstruction':
            require(row['context_ids'] and set(row['context_ids'])<=available,'Missing scored evidence')
        else:require(row['context_ids']==[],'Unreviewed deferred-context replacement')
    config = read(root/'paper_results/development_scoring.json')
    require(len(config['configurations'])==13 and config['records']==308,'Scoring configuration mismatch')
    for row in config['configurations']:
        require(hashlib.sha256((root/row['scorer_file']).read_bytes()).hexdigest()==row['scorer_sha256'],'Scorer changed')
    report = read(folder/'LOCAL_RESCORING.json')
    require(report['available_checks_passed'] and report['metric_comparisons']=={'ar':308,'faithfulness':306},'Available text scoring not verified')
    require(not report['table3_text_replay_complete'] and not report['full_paper_complete'],'Incomplete scope cannot be certified complete')
    return {'passed':True,'response_records':308,'questions':68,'available_metric_checks':614,
            'deferred_faithfulness':2,'table3_text_replay_complete':False,'full_paper_complete':False}


if __name__=='__main__':
    import json
    print(json.dumps(verify(ROOT)))
