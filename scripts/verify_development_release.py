"""Check complete Table 3 text inputs and their configuration-bound provenance."""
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
    expected = expected_rows(root=root)
    require(len(answers)==len(expected)==308,'Development record coverage changed')
    require(len({identity(r) for r in answers})==308,'Duplicate development response')
    require({identity(r) for r in answers}=={identity(r) for r in expected},'Development response identity changed')
    require(Counter(r['context_status'] for r in answers)=={'run_bound_reconstruction':260,'logged_pipeline_replay':48},'Context provenance changed without review')
    logged = [r for r in answers if r['context_status']=='logged_pipeline_replay']
    require(Counter((r['task'],r['configuration']) for r in logged)=={
        ('task2','Reference consistency check'):20,('task3','Reference consistency check'):28},
        'Both complete reference-check configurations are required')
    proof = read(folder/'PIPELINE_VERIFICATION.json')
    require(proof['all_trace_fields_replay_exactly'] and proof['unchanged_scoring_functions'],
        'Offline pipeline verification did not pass')
    require(proof['same_query_text_order_and_ids'] and proof['rerun_responses']==48,
        'Reference-check question membership changed')
    receipts = proof['responses']
    require(len(receipts)==len({identity(r) for r in receipts})==48,'Duplicate or missing pipeline receipt')
    by_id = {identity(r):r for r in receipts}
    require(set(by_id)=={identity(r) for r in logged},'Pipeline receipt identities differ')
    targets = {identity(r):r for r in expected}
    for row in logged:
        receipt = by_id[identity(row)]
        require(receipt['query_sha256']==row['query_id'] and receipt['answer_sha256']==row['answer_sha256'],
            'Logged answer/query does not match distributed input')
        require(receipt['context_sha256']==row['context_ids'],'Logged selected evidence differs')
        require(all(receipt['scores'][key]==targets[identity(row)][key] for key in ('faithfulness','ar')),
            'Logged scores do not match result records')
    distribution = read(folder/'DISTRIBUTION.json')
    require(distribution['records']==distribution['verified_context_records']==308
            and distribution['deferred_context_records']==0,'Incomplete distribution')
    available = {r['context_sha256'] for r in index}
    require(len(available)==len(index)==distribution['acquisition_roots'],'Duplicate or changed source index')
    require(len(contexts)==len({r['context_sha256'] for r in contexts})==distribution['distributed_roots'],'Reviewed roots changed')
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
        require(row['context_ids'] and set(row['context_ids'])<=available,'Missing scored evidence')
    config = read(root/'paper_results/development_scoring.json')
    require(len(config['configurations'])==13 and config['records']==308,'Scoring configuration mismatch')
    for row in config['configurations']:
        require(hashlib.sha256((root/row['scorer_file']).read_bytes()).hexdigest()==row['scorer_sha256'],'Scorer changed')
    report = read(folder/'LOCAL_RESCORING.json')
    require(report['available_checks_passed'] and report['metric_comparisons']=={'ar':308,'faithfulness':308},'Complete text scoring not verified')
    require(report['table3_text_replay_complete'] and not report['deferred_faithfulness']
            and not report['mismatches'],'Table 3 scoring has unresolved inputs or differences')
    require(report['complete_table_rows']==13 and report['printed_metric_cells_verified']==26,'Printed cell coverage is incomplete')
    require(not report['full_paper_complete'],'Table 3 is not whole-paper certification')
    for name in ('answers.json.gz','queries.json.gz','query_recipes.json.gz','context_recipes.json.gz'):
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==report['input_sha256'][name],
            'Distributed scoring input changed after verification: '+name)
    return {'passed':True,'response_records':308,'questions':68,'available_metric_checks':616,
            'deferred_faithfulness':0,'table3_text_replay_complete':True,'full_paper_complete':False}


if __name__=='__main__':
    import json
    print(json.dumps(verify(ROOT)))
