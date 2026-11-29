"""Verify specified numerical prose claims using computed outcomes, not table cells."""
import argparse
from collections import Counter
import json
import statistics
from pathlib import Path

from replay_paper_inputs import read, records, require
from replay_matched_bootstrap import interval, validate_rows
from replay_new_question_diagnostic import verify as verify_small

ROOT=Path(__file__).resolve().parents[1]


def verify(root, source_results, lookup_results):
    summary=read(source_results/'primary_summary.json')
    budget=read(source_results/'budget_summary.json')
    rows=records(root/'prospective_20261126/data/primary_scores.jsonl')
    diagnostic=records(root/'prospective_20261126/data/budget_scores.jsonl')
    checks=[]

    def check(identifier, actual, expected, location, decimals=None):
        if decimals is not None:
            actual=format(actual,'.'+str(decimals)+'f')
            expected=format(expected,'.'+str(decimals)+'f')
        require(type(actual) is type(expected) and actual==expected,'Prose claim mismatch: '+identifier)
        checks.append({'claim':identifier,'computed':actual,'paper_expected':expected,'location':location})

    def group(task,arm,condition='available'):
        selected=[r for r in summary['groups'] if (r['task'],r['arm'],r['condition'])==(task,arm,condition)]
        require(len(selected)==1,'Missing/duplicate result group')
        return selected[0]

    def pair(task,left,right):
        selected=[r for r in summary['paired_differences'] if
            (r['task'],r['left'],r['right'],r['left_condition'],r['right_condition'])==
            (task,left,right,'available','available')]
        require(len(selected)==1,'Missing/duplicate paired comparison')
        return selected[0]['metrics']['faithfulness']

    location='sections/prospective_evaluation.tex'
    local=[r for r in rows if r['arm'] not in ('openai','anthropic','google','deepseek')]
    external=[r for r in rows if r['arm'] in ('openai','anthropic','google','deepseek')]
    check('source-bound.total_outcomes',len(rows),1416,location+':16')
    check('source-bound.local_outcomes',len(local),668,location+':14')
    check('source-bound.external_outcomes',len(external),748,location+':16')
    for provider in ('openai','anthropic','google','deepseek'):
        check('source-bound.outcomes.'+provider,sum(r['arm']==provider for r in external),187,location+':16')
    check('source-bound.empty_outcomes',sum(not r['answer_nonempty'] for r in rows),1,location+':16')
    check('source-bound.empty_claude_task2',sum(not r['answer_nonempty'] and r['arm']=='anthropic' and r['task']=='task2' for r in rows),1,location+':16')
    bank=read(root/'prospective_20261126/data/query_index.json')
    check('abstract.source_bound_questions',len(bank),147,'sections/abstract.tex:5')
    for task,n,routed,fallback,cap in [('task2',47,34,37,47),('task3',100,75,94,97)]:
        check(task+'.questions',sum(r['task']==task for r in bank),n,location+':6')
        check(task+'.withheld_questions',sum(r['task']==task and r['paired_withheld_condition'] for r in bank),20,location+':14')
        check(task+'.correct_routes',group(task,'end_to_end')['intended_route_count'],routed,location+':22')
        check(task+'.fallback',group(task,'oracle_task')['fallback_count'],fallback,location+':24')
        check(task+'.output_cap',group(task,'oracle_task')['output_budget_stop_count'],cap,location+':24')
    for task,right,expected in [('task3','end_to_end',[0.1208,0.0765,0.1681]),
                                ('task2','oracle_shared',[-0.0797,-0.1413,-0.0139]),
                                ('task3','oracle_no_adapter',[0.0017,-0.0030,0.0098])]:
        result=pair(task,'oracle_task',right)
        for key,actual,wanted in zip(('mean','lower','upper'),[result['mean'],*result['ci95']],expected):
            check(task+'.versus.'+right+'.'+key,actual,wanted,location+(':24' if right=='oracle_no_adapter' else ':22'),4)
    for metric,expected in [('ar',0.9670),('ar_without_question_lead',0.8430)]:
        check('task3.supplied.'+metric,group('task3','oracle_task')['final'][metric]['mean'],expected,location+':24',4)
    identity_rows=read(root/'paper_results/data/output_identities.json')['rows']
    require(len(identity_rows)==668 and len({r['packet_id'] for r in identity_rows})==668,'Output identity coverage')
    identities={r['packet_id']:r for r in identity_rows}
    require(set(identities)=={r['packet_id'] for r in local},'Output identity keys differ from local outcomes')
    for task,expected in [('task2',37),('task3',93)]:
        selected=[r for r in local if r['task']==task and r['arm']=='oracle_task' and r['condition']=='available']
        for stage,wanted in [('final',expected),('raw',0)]:
            equal=sum(identities[r['packet_id']][stage+'_sha256']==
                      identities[r['packet_id'].replace('__oracle_task','__oracle_no_adapter')][stage+'_sha256'] for r in selected)
            check(task+'.adapter_identical_'+stage,equal,wanted,location+':24')
    check('budget.paired_score_rows',len(diagnostic),80,location+':31')
    check('budget.additional_generations',sum(r['cap']==768 for r in diagnostic),40,location+':31')
    for task,cap,expected in [('task2',220,9),('task2',768,7),('task3',220,10),('task3',768,5)]:
        selected=[r for r in budget['groups'] if (r['task'],r['arm'],r['cap'])==(task,'oracle_task',cap)]
        require(len(selected)==1,'Budget result group')
        check(task+'.budget.'+str(cap)+'.fallback',selected[0]['fallback_count'],expected,location+':35')
        check(task+'.budget.'+str(cap)+'.denominator',selected[0]['n'],10,location+':31')
    resultloc='sections/03_results.tex'
    for task,f,ar in [('task2',0.6230,0.7469),('task3',0.8196,0.7967)]:
        for metric,expected in [('faithfulness',f),('ar_without_question_lead',ar)]:
            check(task+'.end_to_end.'+metric,group(task,'end_to_end')['final'][metric]['mean'],expected,resultloc+':144',4)
    for task,expected in [('task2',0.6043),('task3',0.9404)]:
        check(task+'.local_faithfulness',group(task,'oracle_task')['final']['faithfulness']['mean'],expected,resultloc+':64',4)
    for task,low,high in [('task2',0.6716,0.7154),('task3',0.7101,0.7771)]:
        means=[group(task,arm)['final']['faithfulness']['mean'] for arm in ('openai','anthropic','google','deepseek')]
        check(task+'.external_faithfulness_min',min(means),low,resultloc+':64',4)
        check(task+'.external_faithfulness_max',max(means),high,resultloc+':64',4)
    lookup=read(lookup_results/'RESULTS.json')['task1']['aggregate']
    check('abstract.structured_lookup_route_accuracy',lookup['accepted']/lookup['samples'],
          .9658,'sections/abstract.tex:5',4)
    for field,expected in [('samples',1200),('accepted',1159),('abstained',41)]:
        check('task1.'+field,lookup[field],expected,resultloc+':36; sections/implementation_details.tex:104')
    for field in ('exact_match','avg_token_f1'):
        check('task1.'+field,lookup[field],1.0,'sections/implementation_details.tex:104')
    banks={name:records(root/'evidence/historical'/f'{name}.jsonl') for name in
           ('task2_curated','task2_large','task3_curated','task3_large')}
    for name,n in [('task2_curated',20),('task2_large',100),('task3_curated',28),('task3_large',98)]:
        check(name+'.size',len(banks[name]),n,'sections/03_results.tex:18; sections/appendix.tex:86')
    for name,f,ar,line in [('task2_curated',.8633,.9680,39),('task2_large',.8646,.9628,39),('task3_large',.9423,.9785,41)]:
        for metric,expected in [('faithfulness',f),('ar',ar)]:
            check(name+'.'+metric,statistics.mean(r[metric] for r in banks[name]),expected,resultloc+':'+str(line),4)
    for prefix,expected,count in [('what',.9430,50),('how',.9425,38),('summarize',.9380,10)]:
        values=[r['faithfulness'] for r in banks['task3_large'] if r['query'].strip().lower().startswith(prefix)]
        check('task3.prompt_family.'+prefix,statistics.mean(values),expected,resultloc+':136',4)
        check('task3.prompt_family.'+prefix+'.n',len(values),count,resultloc+':131')
    matched=records(root/'evidence/matched/outputs.jsonl')
    protocol=read(root/'documentation/bootstrap_protocol.json')
    groups=validate_rows(matched,protocol)
    for task,wanted in [('task2',.0130),('task3',.0028)]:
        left={r['example_id']:r for r in groups[(task,'task_conditioned')]}
        right={r['example_id']:r for r in groups[(task,'shared_pool_plain_topk')]}
        mean,lower,upper=interval([left[k]['faithfulness']-right[k]['faithfulness'] for k in left],protocol)
        check(task+'.matched_difference',mean,wanted,resultloc+':46',4)
        if task=='task2':
            check(task+'.matched_lower',lower,.0035,resultloc+':46',4)
            check(task+'.matched_upper',upper,.0231,resultloc+':46',4)
        else:
            check(task+'.matched_interval_spans_zero',lower<=0<=upper,True,resultloc+':46')
    for arm,value in [('task_conditioned',.8644),('shared_pool_plain_topk',.8758)]:
        check('task3.equal_unit.'+arm,statistics.mean(r['equal_unit_faithfulness'] for r in groups[('task3',arm)]),value,resultloc+':119',4)
    boundary=read(root/'evidence/historical/boundary_routing.json')
    check('routing_diagnostic.size',len(boundary),140,'sections/02_methods.tex:115')
    categories=Counter(r['group'] for r in boundary)
    check('routing_diagnostic.groups',len(categories),7,'sections/02_methods.tex:115')
    check('routing_diagnostic.per_group',sorted(set(categories.values())),[20],'sections/02_methods.tex:115')
    small=records(root/'evidence/new_question/outputs.jsonl')
    check('source_withholding_diagnostic.outcomes',len(small),128,resultloc+':142')
    for task,route,f,ar,visible,truncated,shared_visible,shared_truncated in [
        ('task2',7,.6833,.6996,5,0,16,12),('task3',13,.9117,.7604,6,3,15,15)]:
        selected=[r for r in small if (r['intended_task'],r['configuration'],r['condition'])==(task,'task_conditioned','source_available')]
        check('small.'+task+'.n',len(selected),16,resultloc+':142')
        check('small.'+task+'.routing',sum(r['selected_task']==task for r in selected),route,resultloc+':142')
        for metric,expected in [('faithfulness',f),('ar_without_question_lead',ar)]:
            check('small.'+task+'.'+metric,statistics.mean(r['scores'][metric] for r in selected),expected,resultloc+':142',4)
        check('small.'+task+'.visible',sum(r['diagnostics']['source_marker_in_actual_input'] for r in selected),visible,'sections/new_question_diagnostic.tex:12')
        check('small.'+task+'.truncated',sum(r['diagnostics']['input_truncated'] for r in selected),truncated,'sections/new_question_diagnostic.tex:12')
        shared=[r for r in small if (r['intended_task'],r['configuration'],r['condition'])==(task,'shared_pool_plain_topk','source_available')]
        check('small.'+task+'.shared_visible',sum(r['diagnostics']['source_marker_in_actual_input'] for r in shared),shared_visible,'sections/new_question_diagnostic.tex:12')
        check('small.'+task+'.shared_truncated',sum(r['diagnostics']['input_truncated'] for r in shared),shared_truncated,'sections/new_question_diagnostic.tex:12')
    for task,metric,wanted in [('task2','faithfulness',.7067),('task3','ar_without_question_lead',.7367)]:
        selected=[r for r in small if (r['intended_task'],r['configuration'],r['condition'])==(task,'task_conditioned','source_withheld')]
        check('small.'+task+'.withheld.'+metric,statistics.mean(r['scores'][metric] for r in selected),wanted,'sections/new_question_diagnostic.tex:14',4)
    pairs=verify_small(root)['paired_results']
    for task,metric,wanted in [
        ('task2','faithfulness',[.0496,-.0565,.1514]),
        ('task3','faithfulness',[-.0476,-.1163,-.0054]),
        ('task2','ar_without_question_lead',[-.0066,-.0450,.0276]),
        ('task3','ar_without_question_lead',[-.0612,-.0863,-.0357])]:
        selected=[r for r in pairs if r['task']==task and r['metric']==metric and
                  r['a']==['task_conditioned','source_available'] and
                  r['b']==['shared_pool_plain_topk','source_available']]
        require(len(selected)==1,'Small diagnostic paired contrast')
        r=selected[0]
        for name,actual,expected in zip(('mean','lower','upper'),[r['mean_difference'],*r['ci95']],wanted):
            check('small.'+task+'.paired.'+metric+'.'+name,actual,expected,'sections/new_question_diagnostic.tex:12',4)
    for condition in ('source_available','source_withheld'):
        selected=[r for r in small if r['example_id']=='FC3-01' and
                  r['configuration']=='task_conditioned' and r['condition']==condition]
        require(len(selected)==1,'Small diagnostic example coverage')
        check('small.FC3-01.'+condition+'.ar',selected[0]['scores']['ar'],.9730,
              'sections/new_question_diagnostic.tex:14',4)
    synthetic=read(root/'evidence/historical/evidence_change_hashes.json')
    check('evidence_change.outcomes',len(synthetic),96,'sections/evidence_change_diagnostic.tex:4')
    check('evidence_change.cases',len({r['case_id'] for r in synthetic}),48,'sections/evidence_change_diagnostic.tex:4')
    for task in ('task2','task3'):
        selected=[r for r in synthetic if r['task']==task and r['arm']=='retained_answering']
        check('evidence_change.'+task+'.families',len({r['family_id'] for r in selected}),6,'sections/evidence_change_diagnostic.tex:4')
        check('evidence_change.'+task+'.responses',len(selected),24,'sections/evidence_change_diagnostic.tex:6')
    require(len({r['claim'] for r in checks})==len(checks),'Duplicate prose claim identifiers')
    return {'passed':True,'assertions':checks,'count':len(checks),
            'coverage':'Source-bound comparisons, paired intervals, output identity, cap diagnostic, development means, routing and source-withholding diagnostics.',
            'all_paper_numerical_prose_verified':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-results',type=Path,required=True)
    parser.add_argument('--lookup-results',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=verify(ROOT,args.source_results,args.lookup_results)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'RESULTS.json').write_text(json.dumps(result,indent=2)+chr(10),encoding='utf-8')
    print(json.dumps({'passed':True,'prose_assertions':result['count'],'all_prose_verified':False}))


if __name__=='__main__':
    main()
