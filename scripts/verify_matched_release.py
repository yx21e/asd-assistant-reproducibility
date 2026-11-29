"""Check matched text-package identities and rights projections without models."""
import gzip
import hashlib
import json
from pathlib import Path
from replay_paper_inputs import read,records,require
from rescore_matched_text import identity
from rescore_primary_text import sha

ROOT=Path(__file__).resolve().parents[1]

def verify(root):
    folder=root/'text_inputs/matched'
    load=lambda n:json.loads(gzip.decompress((folder/(n+'.json.gz')).read_bytes()))
    answers,queries,contexts,evidence,recipes,bibliography=[load(n) for n in ('answers','queries','contexts','evidence_index','context_recipes','bibliography')]
    expected=records(root/'evidence/matched/outputs.jsonl')
    require(len(answers)==len(expected)==594 and len({identity(r) for r in answers})==594,'Matched identity count')
    require({identity(r) for r in answers}=={identity(r) for r in expected},'Matched identity coverage')
    require(len(queries)==198 and len(contexts)==203 and len(evidence)==889,'Matched input inventory')
    rights=read(folder/'RIGHTS_REVIEW.json')
    approved={r['context_sha256']:r for r in rights['numeric_templates']}
    for r in contexts:
        require(sha(r['text'])==r['context_sha256'] and r['context_sha256'] in approved,'Unreviewed or changed template')
        require(r.get('third_party_prose_included') is False and r.get('omim_text_included') is False,'Unapproved source content')
    known={r['context_sha256'] for r in evidence}|set(recipes)
    def parts_ok(parts):
        for p in parts:
            if 'literal' in p:
                require(set(p)=={'literal'} and isinstance(p['literal'],str),'Invalid literal')
            else:
                require(set(p)=={'source','start','end','transform'} and p['source'] in known,'Unknown recipe source')
                require(type(p['start']) is int and type(p['end']) is int and 0<=p['start']<p['end'],'Invalid recipe offsets')
                require(p['transform'] in ('identity','lower','upper','title'),'Invalid recipe transform')
    for parts in recipes.values():parts_ok(parts)
    for r in answers:
        require(r['query_id'] in queries and sha(queries[r['query_id']])==r['query_sha256'],'Changed matched query')
        require(set(r['context_ids'])<=known,'Unknown selected context')
        if 'answer_recipe' in r:parts_ok(r['answer_recipe'])
        else:require(sha(r['answer'])==r['answer_sha256'],'Changed direct answer')
    require(len(bibliography['records'])==440 and bibliography.get('title_keys_hashed') is True,'Citation record coverage')
    for r in bibliography['records'].values():
        parts_ok(r['title_recipe']);parts_ok(r['search_text_recipe'])
    for task in bibliography['lookups'].values():
        for entries in task.values():require(set(entries.values())<=set(bibliography['records']),'Unknown bibliography record')
    proof=read(folder/'ACQUISITION_VERIFICATION.json')
    require(proof['passed'] and proof['input_string_parity'] and proof['private_context_imports'] is False,'Missing acquired-input verification')
    scoring=read(folder/'LOCAL_RESCORING.json')
    require(scoring['passed'] and not scoring['mismatches'] and scoring['metric_and_count_comparisons']==5940,'Invalid scoring proof')
    require(max(scoring['max_abs_difference'].values())<=1e-6,'Scoring tolerance')
    normalization=read(folder/'NORMALIZATION_PROVENANCE.json')
    for source in normalization['sources']:
        require(hashlib.sha256((root/source['source_file']).read_bytes()).hexdigest()==source['sha256'],'Normalization source drift')
    return {'passed':True,'response_records':594,'queries':198,'selected_contexts':1183,
        'citation_records':440,'text_scoring_executed_here':False,'public_acquisition_command_available':True}

if __name__=='__main__':print(json.dumps(verify(ROOT),indent=2))
