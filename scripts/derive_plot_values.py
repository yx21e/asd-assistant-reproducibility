"""Recompute every numeric plot input; retained payloads are assertions only."""
from collections import Counter
import statistics
from replay_paper_inputs import CONFIGS, evidence_settings, near, read, records, require


def derive(root):
    reference=read(root/'evidence/historical/plot_payload.json')
    banks={name:records(root/'evidence/historical'/f'{name}.jsonl') for name in
           ('task2_curated','task2_large','task3_curated','task3_large')}
    thresholds=[]
    require(len(reference['thresholds'])==16,'Threshold plot grid')
    for row in reference['thresholds']:
        task='task2' if '2' in row['evaluation_set'] else 'task3'
        bank=banks[task+('_curated' if 'curated' in row['evaluation_set'].lower() else '_large')]
        cutoff=row['threshold']
        require(cutoff in (.8,.85,.9,.95),'Threshold configuration changed')
        actual={'evaluation_set':row['evaluation_set'],'threshold':cutoff,'n':len(bank)}
        near(len(bank),row['n'],'Threshold sample count')
        for field in ('faithfulness','ar','csr','cvr'):
            actual[field+'_pass']=statistics.mean(r[field]>=cutoff for r in bank)
            near(actual[field+'_pass'],row[field+'_pass'],'Threshold plot '+field)
        thresholds.append(actual)
    require(len({(r['evaluation_set'],r['threshold']) for r in thresholds})==16,'Duplicate plot threshold')
    development=[]
    raw=read(root/'evidence/historical/development_scores.json')
    for row in reference['development']:
        selected=[r for r in raw if r['group']=='main' and r['configuration']==row['configuration'] and
                  r['task']==('task2' if '2' in row['task'] else 'task3')]
        require(len(selected)==1,'Development plot configuration')
        scores=selected[0]['scores']
        actual={key:row[key] for key in ('task','configuration','source_label','family')}
        actual['samples']=len(scores)
        near(len(scores),row['samples'],'Development plot denominator')
        for field in ('faithfulness','ar'):
            actual[field]=statistics.mean(r[field] for r in scores)
            near(actual[field],row[field],'Development plot '+field)
        development.append(actual)
    settings=evidence_settings(read(root/'paper_results/data/evidence_settings.json'))
    topic_rows=read(root/'paper_results/data/topic_retrieval.json')['rows']
    require(len(topic_rows)==224 and len({(r['configuration'],r['example_id']) for r in topic_rows})==224,'Topic identity coverage')
    require(Counter(r['configuration'] for r in topic_rows)=={k:28 for k in CONFIGS},'Topic configuration coverage')
    stack=[]
    require(len(reference['optional_stack'])==len(settings),'Evidence plot configuration count')
    for row,scores in zip(reference['optional_stack'],settings):
        selected=[r for r in topic_rows if r['configuration']==scores['configuration']]
        require(all(isinstance(r['top_three_topics'],list) and len(r['top_three_topics'])<=3 for r in selected),'Invalid retrieval topic list')
        actual={k:row[k] for k in ('variant','retained_default')}
        for field,key in [('paper_faithfulness','faithfulness'),('paper_ar','ar'),('real_grounded','grounded'),('real_anchor','anchor')]:
            actual[field]=scores[key]
            near(actual[field],row[field],'Evidence-setting plot '+field)
        actual['real_topic_hit']=statistics.mean(r['expected_topic'] in r['top_three_topics'] for r in selected)
        general=[r for r in selected if r['expected_topic']=='general_autism']
        require(len(general)==4,'General-topic denominator')
        actual['general_autism_hit']=statistics.mean(r['expected_topic'] in r['top_three_topics'] for r in general)
        for field in ('real_topic_hit','general_autism_hit'):
            near(actual[field],row[field],'Topic plot '+field)
        stack.append(actual)
    return {'thresholds':thresholds,'development':development,'optional_stack':stack}
