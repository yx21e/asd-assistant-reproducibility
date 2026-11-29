"""Verify reviewed settings input coverage without making full-paper claims."""
from collections import Counter
from pathlib import Path
import json

from replay_paper_inputs import read,require,CONFIGS
from rescore_development_text import load,file_hash,sha
from rescore_settings_text import expected_rows,validate_streams

ROOT=Path(__file__).resolve().parents[1]


def verify(root):
    folder=root/'text_inputs/settings'
    answers=load(folder/'answers.json.gz')
    validate_streams(answers,expected_rows())
    require(Counter((r['configuration'],r['stream']) for r in answers)==
        {(c,s):28 for c in CONFIGS for s in ('paper_scores','lexical_counts')},'Stream cardinality mismatch')
    queries=load(folder/'queries.json.gz')
    query_recipes=load(folder/'query_recipes.json.gz')
    require(len(set(queries)|set(query_recipes))==28,'Distinct question count changed')
    for key,value in queries.items():require(sha(value)==key,'Question hash mismatch')
    roots=load(folder/'evidence_index.json.gz')
    available={r['context_sha256'] for r in roots}
    require(len(available)==len(roots),'Duplicate acquisition record')
    public=load(folder/'contexts.json.gz')
    for row in public:require(row['context_sha256'] in available and sha(row['text'])==row['context_sha256'],'Distributed source changed')
    recipes=load(folder/'context_recipes.json.gz')
    pending=dict(recipes)
    while pending:
        ready=[key for key,parts in pending.items() if all(p['source'] in available for p in parts if 'source' in p)]
        require(ready,'Missing or cyclic source recipe')
        available.update(ready)
        pending={k:v for k,v in pending.items() if k not in ready}
    def check_parts(parts):
        for part in parts:
            if 'literal' in part:
                require(set(part)=={'literal'} and isinstance(part['literal'],str),'Invalid literal recipe')
            else:
                require(set(part)=={'source','start','end','transform'} and part['source'] in available,'Unknown recipe source')
                require(type(part['start']) is int and type(part['end']) is int and 0<=part['start']<part['end'],'Invalid recipe offsets')
                require(part['transform'] in ('identity','lower','upper','title'),'Unknown text transform')
    for parts in recipes.values():check_parts(parts)
    for key,row in query_recipes.items():
        require(row['sha256']==key,'Question recipe identity mismatch')
        check_parts(row['parts'])
    for row in answers:
        require(row['query_id'] in queries or row['query_id'] in query_recipes,'Missing question')
        require(row['context_ids'] and set(row['context_ids'])<=available,'Missing context')
        require(('answer' in row)!=('answer_recipe' in row),'Ambiguous response representation')
        if 'answer' in row:require(sha(row['answer'])==row['answer_sha256'],'Response hash mismatch')
        else:check_parts(row['answer_recipe'])
    config=read(root/'paper_results/settings_scoring.json')
    require([r['configuration'] for r in config['configurations']]==list(CONFIGS),'Configuration order mismatch')
    for row in config['configurations']:require(file_hash(root/row['scorer_file'])==row['scorer_sha256'],'Paper-scoring code changed')
    require(file_hash(root/config['lexical_scorer_file'])==config['lexical_scorer_sha256'],'Lexical code changed')
    report=read(folder/'LOCAL_RESCORING.json')
    require(report['passed'] and report['evidence_settings_text_replay_complete'],'Settings text replay not verified')
    require(report['paper_metric_comparisons']==448 and report['lexical_count_comparisons']==896 and report['lexical_ratio_comparisons']==448,'Metric coverage changed')
    require(not report['full_paper_complete'],'Settings verification cannot certify the entire paper')
    return {'passed':True,'records':448,'questions':28,'configurations':8,'paper_metric_comparisons':448,
            'lexical_count_comparisons':896,'lexical_ratio_comparisons':448,'full_paper_complete':False}


if __name__=='__main__':print(json.dumps(verify(ROOT)))
