"""Render every expert-assessment table from the unchanged numerical records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
OUT=parser.parse_args().out.resolve()
if OUT.exists() or OUT.is_relative_to(DATA.resolve()):
    raise SystemExit('Choose a new output directory outside the immutable data folder.')
OUT.mkdir(parents=True)
H=OUT
B=chr(92)
METHODS=['AutismGPT','OpenAI','Gemini','Claude','DeepSeek']
RATERS=['Rater_A','Rater_B','Rater_C','Mean_of_3']
TABLES=[]

def load(name):
    return list(csv.DictReader((DATA/name).open(encoding='utf-8-sig')))

def display(value):
    return {'AutismGPT':'ASD-Assistant','All methods':'All methods','Rater_A':'A',
            'Rater_B':'B','Rater_C':'C','Mean_of_3':'Mean','task2':'2','task3':'3'}.get(value,value)

def number(v,scale=1,digits=3):
    return '--' if v in ('',None) else f'{float(v)*scale:.{digits}f}'

def interval(r,key='mean',scale=1,digits=3):
    if r[key] in ('',None): return '--'
    return number(r[key],scale,digits)+' ['+number(r['ci_low'],scale,digits)+', '+number(r['ci_high'],scale,digits)+']'

def table(name,label,caption,headers,rows,spec,note,sources):
    head=' & '.join(headers)+' '+B*2
    lines=['{',B+'footnotesize',B+'setlength{'+B+'tabcolsep}{4pt}',
           B+'renewcommand{'+B+'arraystretch}{1.08}',B+'begin{longtable}{'+spec+'}',
           B+'caption{'+caption+'}'+B+'label{'+label+'}'+B*2,
           B+'toprule',head,B+'midrule',B+'endfirsthead',
           B+'multicolumn{'+str(len(headers))+'}{l}{'+B+'textit{Continued from preceding page}}'+B*2,
           B+'toprule',head,B+'midrule',B+'endhead']
    lines += [' & '.join(r)+' '+B*2 for r in rows]
    lines += [B+'bottomrule',B+'end{longtable}',B+'noindent '+B+'textit{Note.} '+note,'}', '']
    text=chr(10).join(lines)
    # Keep the exact manuscript artifact bytes on every operating system.
    (OUT/name).write_text(text,encoding='utf-8',newline='\r\n')
    TABLES.append({'file':'tables/'+name,'label':label,'headers':headers,'rows':rows,
                   'sources':sources,'sha256':hashlib.sha256(text.encode()).hexdigest()})

summary=load('method_summary.csv'); answers=load('answer_scores.csv')
correlations=load('metric_correlations.csv'); agreements=load('rater_agreement.csv')
sections=load('section_summary.csv')

def summary_row(task,method,rater,metric):
    return next(r for r in summary if (r['task'],r['method'],r['rater'],r['metric'])==(task,method,rater,metric))

rows=[]
for task in ['task2','task3']:
    for method in METHODS:
        get=lambda metric: summary_row(task,method,'Mean_of_3',metric)
        rows.append([display(task),display(method),interval(get('supported_fraction'),scale=100,digits=2),
                     number(get('assessable_fraction')['mean'],100,2),
                     number(get('overstated_fraction')['mean'],100,2),number(get('addresses_question')['mean'],1,2)])
table('table_human_method_outcomes.tex','tab:human-method-outcomes',
      'Expert assessment of the direct-answer sample: three-expert mean outcomes, with 20 answers per method and task.',
      ['Task','Method','Fully supported ('+B+'%) [95'+B+'% CI]','Assessable ('+B+'%)','Overstated ('+B+'%)','Coverage (0--2)'],rows,'@{}llrrrr@{}',
      'Support is averaged per answer and expert among assessable scientific claims. Overstatement uses strength-assessable claims. Coverage is an exploratory, separately elicited ordinal outcome. Shared panels were used for retrospective verification, not matched generation.',
      ['method_summary.csv'])

rows=[]
for task in ['task2','task3']:
    for method in METHODS:
        for rater in RATERS[:3]:
            scores=[r for r in answers if (r['task'],r['method'],r['rater'])==(task,method,rater)]
            total=sum(int(r['scientific_claims']) for r in scores)
            assess=sum(int(r['assessable_claims']) for r in scores)
            r=summary_row(task,method,rater,'supported_fraction')
            over=summary_row(task,method,rater,'overstated_fraction')
            rows.append([display(task),display(method),display(rater),f'{assess}/{total}',
                         interval(r,scale=100,digits=2),number(over['mean'],100,2)])
table('table_human_per_rater.tex','tab:human-per-rater','Individual-expert support and strength outcomes; each row represents 20 answers.',
      ['Task','Method','Expert','Assessable/total claims','Fully supported ('+B+'%) [95'+B+'% CI]','Overstated ('+B+'%)'],
      rows,'@{}lllrrr@{}','Claim counts reflect independent segmentation. Percentages are means of answer-level fractions, not ratios of the pooled claim counts. Unassessable claims are excluded only from the support denominator.',
      ['answer_scores.csv','method_summary.csv'])

rows=[]
for task in ['task2','task3']:
    for method in ['All methods']+METHODS:
        for rater in RATERS:
            r=next(x for x in correlations if (x['task'],x['method'],x['rater'],x['automatic_metric'])==(task,method,rater,'frozen_faithfulness'))
            rows.append([display(task),display(method),display(rater),r['n_answers'],interval(r,'rho'),r['valid_bootstraps']])
table('table_human_faithfulness.tex','tab:human-faithfulness','Association of frozen Faithfulness with expert fully supported fractions, separately by task, method and expert.',
      ['Task','Method','Expert','Answers',B+'rho [95'+B+'% CI]','Defined resamples'],rows,'@{}lllrrr@{}'.replace(B+'rho',B+'rho'),
      'Intervals use 5,000 question-cluster bootstrap resamples. Mean denotes the secondary three-expert mean. A dash denotes undefined correlation due to constant values; such cases are not assigned a perfect correlation. Defined-resample counts report bootstrap samples with nonconstant marginals.',
      ['metric_correlations.csv'])

names={'overall_support':'Overall support','overall_calibration':'Strength calibration','addresses_question':'Question coverage'}
rows=[]
for r in agreements:
    pair=r['rater_pair'].replace('Rater_','').replace(' / ','--')
    rows.append([display(r['task']),pair,names[r['outcome']],interval(r,'linear_weighted_kappa'),
                 number(r['exact_agreement'],100,1),number(r['quadratic_kappa_sensitivity'])])
table('table_human_agreement.tex','tab:human-agreement','Answer-level inter-expert agreement across 100 answers per task.',
      ['Task','Experts','Outcome','Linear '+B+'kappa [95'+B+'% CI]','Exact ('+B+'%)','Quadratic '+B+'kappa'],rows,'@{}lllrrr@{}',
      'Linear weights define the primary ordinal agreement statistic; quadratic weights are a sensitivity analysis. Claim-level kappa is not computed on independently split, unmatched claims. Question-coverage agreement is exploratory.',
      ['rater_agreement.csv'])

rows=[]
for task in ['task2','task3']:
    for rater in RATERS[:3]:
        for section in ['answer','reasoning','reference']:
            r=next(x for x in sections if (x['task'],x['method'],x['rater'],x['section'])==(task,'AutismGPT',rater,section))
            local=[x for x in load('section_scores.csv') if (x['task'],x['method'],x['rater'],x['section'])==(task,'AutismGPT',rater,section)]
            assess=sum(int(x['assessable_claims']) for x in local)
            rows.append([display(task),display(rater),section.capitalize(),f"{assess}/{r['scientific_claims']}",r['n_answers'],interval(r,scale=100,digits=2)])
table('table_human_section_support.tex','tab:human-section-support','Section-level support in ASD-Assistant answers.',
      ['Task','Expert','Section','Assessable/total claims','Answers','Fully supported ('+B+'%) [95'+B+'% CI]'],
      rows,'@{}lllrrr@{}','Only scientific assertions are counted, including those in reference descriptions; identifiers and headings are excluded. Rows with no scientific claims are not scored. Section composition therefore contributes to the whole-answer support fraction.',
      ['section_summary.csv','section_scores.csv'])

rows=[]
for task in ['task2','task3']:
    for rater in RATERS:
        for metric,label in [('frozen_ar','AR'),('frozen_content_ar','AR content')]:
            r=next(x for x in correlations if (x['task'],x['method'],x['rater'],x['automatic_metric'])==(task,'All methods',rater,metric))
            rows.append([display(task),display(rater),label,r['n_answers'],interval(r,'rho',digits=4)])
table('table_human_relevance.tex','tab:human-relevance','Exploratory association of AR variants with expert question-coverage ratings across methods.',
      ['Task','Expert','Metric','Answers',B+'rho [95'+B+'% CI]'],rows,'@{}lllrr@{}',
      'Coverage is ordinal (0--2), not factual accuracy. Near-identical interval bounds can arise from fixed method ordering and tied coverage scores; they do not establish equally precise within-method validity. Complete within-method estimates are retained in the numerical companion.',
      ['metric_correlations.csv'])

rows=[]
for task in ['task2','task3']:
    for method in METHODS:
        missing=summary_row(task,method,'Mean_of_3','missing_citation_fraction')
        supported=summary_row(task,method,'Mean_of_3','mapped_citation_support')
        rows.append([display(task),display(method),number(missing['mean'],100,2),
                     number(supported['mean'],100,2),supported['n_answers']])
table('table_human_citations.tex','tab:human-citations','Descriptive returned citation-to-claim labels under the common manual protocol.',
      ['Task','Method','Missing citations ('+B+'%)','Mapped fully supported ('+B+'%)','Complete-answer means'],
      rows,'@{}llrrr@{}','Missing-citation fractions use scientific claims. Mapped support uses assessable mapped citations, first per answer and expert; three-expert means require all three values. Citation notes remain missing for 810 expert-A rows and two expert-B rows, so these labels are not a completed citation-note audit. An absent denominator is not assigned full support.',
      ['method_summary.csv'])

# Put mathematical symbols in math mode without changing numeric values.
for item in TABLES:
    path=OUT/Path(item['file']).name
    txt=path.read_text(encoding='utf-8')
    for token in ['rho','kappa']:
        txt=txt.replace(B+token,'$'+B+token+'$')
    path.write_text(txt,encoding='utf-8',newline='\r\n')
    item['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.csv')}
(H/'EXPERT_TABLE_MANIFEST.json').write_text(json.dumps({'tables':TABLES,'source_hashes':source_hashes},indent=2)+chr(10),encoding='utf-8',newline='\n')
print(json.dumps({'tables':len(TABLES),'rows':sum(len(t['rows']) for t in TABLES),'scientific_scores_changed':False}))
