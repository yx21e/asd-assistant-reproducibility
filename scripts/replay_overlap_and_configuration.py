"""Check bank identity overlap and recorded settings without exposing source text."""
import argparse
from collections import Counter
import gzip
import json
import re
from pathlib import Path

from replay_paper_inputs import read, require

ROOT = Path(__file__).resolve().parents[1]
BANKS = ('task1_main','task2_curated','task2_large','task3_curated','task3_large')
FIELDS = ('question_sha256','normalized_question_sha256','id_sha256')


def overlap(metadata, rows):
    sources = metadata['sources']
    require(len({r['source_id'] for r in sources})==len(sources),'Duplicate source IDs')
    require(len(rows)==metadata['records'],'Overlap record count')
    counts = Counter(r['source_id'] for r in rows)
    require(counts == {r['source_id']:r['n'] for r in sources if r['available']},'Missing source identities')
    require(len({(r['source_id'],r['row']) for r in rows})==len(rows),'Duplicate identity rows')
    for row in rows:
        require(type(row['row']) is int and row['row']>=0,'Bad source ordinal')
        for field in FIELDS:
            require((field=='id_sha256' and row[field] is None) or
                    isinstance(row[field],str) and re.fullmatch('[0-9a-f]{64}',row[field]),'Invalid identity digest')
    for source in sources:
        selected=[r for r in rows if r['source_id']==source['source_id']]
        require({r['row'] for r in selected}==set(range(source['n'])),'Incomplete source row ordinals')
    evaluation={r['source_id'] for r in sources if r['role']=='evaluation'}
    require(evaluation==set(BANKS),'Unexpected evaluation banks')
    training={r['source_id'] for r in sources if r['role']=='declared_training' and r['available']}
    identities={f:{r[f] for r in rows if r['source_id'] in training and r[f] is not None} for f in FIELDS}
    result=[]
    for bank in BANKS:
        selected=[r for r in rows if r['source_id']==bank]
        result.append({'bank':bank,'n':len(selected),**{
            field:sum(r[field] is not None and r[field] in identities[field] for r in selected) for field in FIELDS}})
    return result


def verify(root):
    inventory={r['id']:r for r in read(root/'paper_results/inventory.json')['items']}
    directory=root/'paper_results/data/overlap'
    with gzip.open(directory/'identities.jsonl.gz','rt',encoding='utf-8') as stream:
        rows=[json.loads(line) for line in stream if line.strip()]
    summary=overlap(read(directory/'sources.json'),rows)
    expected=inventory['supplement_table_2']['expected_rows']
    require(len(summary)==len(expected),'Overlap table rows')
    for actual, row in zip(summary,expected):
        fields=[int(row[1].replace('{,}','')),int(row[2].split('/')[0]),int(row[3].split('/')[0])]
        require([actual['n'],actual['question_sha256'],actual['id_sha256']]==fields,'Overlap table mismatch')
        require(actual['normalized_question_sha256']==actual['question_sha256'],'Normalization changes overlap counts')
        require(all(int(cell.split('/')[1].replace('{,}',''))==actual['n'] for cell in row[2:4]),'Overlap denominator')
    directory=root/'paper_results/data/configuration'
    config=read(directory/'records.json')
    training=config['training']
    expected=[r for r in inventory['supplement_table_4']['expected_rows'] if r[0].startswith('Task~')]
    require([r['task'] for r in training]==['task2','task3'],'Training settings task order')
    require(len(expected)==len(training),'Training settings row count')
    for actual, row in zip(training,expected):
        values=[actual[k] for k in ('train_rows','eval_rows','train_examples_retained','eval_examples_retained','epochs','input_limit')]
        require(values==[int(c.replace(',','')) for c in row[1:]],'Recorded training settings mismatch')
    sources=config['index_sources']
    require(len(sources)==6 and len({(r['evaluation_task'],r['corpus']) for r in sources})==6,'Index scope')
    assets={}
    for row in sources:
        digest=row['metadata_sha256']
        require(re.fullmatch('[0-9a-f]{64}',digest),'Unsafe index digest')
        if digest not in assets:
            with gzip.open(directory/(digest+'.json.gz'),'rt',encoding='ascii') as stream:
                assets[digest]=json.load(stream)
            require(all(isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h) for h in assets[digest]),'Bad metadata row digest')
        require(len(assets[digest])==int(row['metadata_rows'])==int(row['faiss_vectors']),'Index metadata recount')
    require(len(assets)==config['unique_metadata_assets'],'Index asset count')
    sizes={(r['evaluation_task'],r['corpus']):len(assets[r['metadata_sha256']]) for r in sources}
    expected=[r for r in inventory['supplement_table_5']['expected_rows'] if r[0].startswith('Task~')]
    require(len(expected)==2,'Index table rows')
    for task,row in zip(('task2','task3'),expected):
        require([sizes[(task,corpus)] for corpus in ('task1','task2','task3')]==[int(c.replace(',','')) for c in row[1:]],'Index table mismatch')
    return {'passed':True,'overlap':summary,'overlap_records':len(rows),'training_records_verified':len(training),
            'index_metadata_rows':{task:[sizes[(task,corpus)] for corpus in ('task1','task2','task3')] for task in ('task2','task3')},
            'tables_verified':['supplement_table_2','supplement_table_4','supplement_table_5'],
            'training_reexecuted':False,'indexes_rebuilt':False,'full_text_distributed':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=verify(ROOT)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'RESULTS.json').write_text(json.dumps(result,indent=2)+chr(10),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
