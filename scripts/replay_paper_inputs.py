"""Recompute paper-facing aggregates from explicitly projected records."""
import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ('baseline', 'selfroute1', 'generalroute1', 'generalroute1_graphrag1',
           'generalroute1_iter1', 'fullstack1', 'generalroute1_dynamic1', 'fullstack1_dynamic1')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def records(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def near(actual, expected, name):
    require(math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10), name)


def unit_score(value, name):
    value = float(value)
    require(math.isfinite(value) and 0 <= value <= 1, name)
    return value


def aggregate_task1(rows):
    require(bool(rows), 'Empty structured bank')
    require(len({r['example_id'] for r in rows}) == len(rows), 'Duplicate structured IDs')
    fields = ('exact_match', 'token_f1', 'grounded_token_ratio', 'critical_token_recall')
    for row in rows:
        require(row['status'] in ('ok', 'abstain'), 'Unknown structured status')
        require(row['fallback_used'] in ('True', 'False'), 'Invalid fallback flag')
        for key in fields:
            if row['status'] == 'abstain':
                require(row[key] == '', 'Abstentions must remain unscored')
            else:
                unit_score(row[key], key)
    accepted = [r for r in rows if r['status'] == 'ok']
    require(bool(accepted), 'No accepted structured answers')
    result = dict(samples=len(rows), accepted=len(accepted), abstained=len(rows)-len(accepted),
        route_accuracy=sum(r['selected_task'] == 'task1' for r in rows)/len(rows),
        abstain_rate=(len(rows)-len(accepted))/len(rows),
        fallback_rate=sum(r['fallback_used'] == 'True' for r in accepted)/len(accepted))
    for field, output in zip(fields, ('exact_match', 'avg_token_f1', 'avg_grounded_token_ratio', 'avg_critical_token_recall')):
        result[output] = statistics.mean(float(r[field]) for r in accepted)
    return result


def task1(root):
    with (root/'paper_results/data/task1/records.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1200, 'Task 1 coverage')
    require(Counter(r['mode'] for r in rows) == {'coordinates': 200, 'function': 400, 'qtl': 600}, 'Task 1 modes')
    result = {'aggregate': aggregate_task1(rows), 'per_mode': {
        mode: aggregate_task1([r for r in rows if r['mode'] == mode]) for mode in ('coordinates', 'function', 'qtl')}}
    reference = read(root/'paper_results/data/task1/reference.json')
    compared = 0
    for scope, actual, expected in [('aggregate', result['aggregate'], reference['aggregate'])] + [
            (mode, actual, reference['per_mode'][mode]) for mode, actual in result['per_mode'].items()]:
        require(set(actual) == set(expected), 'Structured reference keys '+scope)
        for metric, value in actual.items():
            near(value, expected[metric], scope+':'+metric)
            compared += 1
    plotted = read(root/'evidence/historical/task1_recorded_summary.json')['values']
    for metric in ('samples', 'route_accuracy', 'abstain_rate', 'avg_grounded_token_ratio'):
        near(result['aggregate'][metric], plotted[metric], 'Figure Task 1 '+metric)
    for mode in result['per_mode']:
        for metric in ('samples', 'route_accuracy', 'avg_grounded_token_ratio'):
            near(result['per_mode'][mode][metric], plotted['per_mode'][mode][metric], 'Figure Task 1 '+mode+metric)
    return dict(passed=True, records=len(rows), comparisons=compared, **result,
                scope='Numeric aggregation of logged verification records; no inference or original-log recovery.')


def evidence_settings(rows):
    require(len(rows) == 448, 'Evidence-settings record coverage')
    require({r['configuration'] for r in rows} == set(CONFIGS), 'Evidence-settings configurations')
    require(len({(r['configuration'], r['record_type'], r['example_id']) for r in rows}) == len(rows), 'Duplicate evidence-setting IDs')
    result = []
    for config in CONFIGS:
        selected = [r for r in rows if r['configuration'] == config]
        scored = [r for r in selected if r['record_type'] == 'paper_scores']
        counted = [r for r in selected if r['record_type'] == 'lexical_counts']
        require(len(scored) == len(counted) == 28 and len(selected) == 56, 'Evidence-setting denominators')
        fractions = {'grounded': [], 'anchor': []}
        for row in counted:
            for metric, num, den in [('grounded', 'grounded_token_count', 'answer_token_count'),
                                     ('anchor', 'anchor_hits', 'anchor_count')]:
                require(type(row[num]) is int and type(row[den]) is int and 0 <= row[num] <= row[den], 'Invalid lexical counts')
                fractions[metric].append(row[num]/row[den] if row[den] else 0.0)
        result.append({'configuration': config, 'n_paper': len(scored), 'n_lexical': len(counted),
            'faithfulness': statistics.mean(unit_score(r['faithfulness'], 'Evidence F') for r in scored),
            'ar': statistics.mean(unit_score(r['ar'], 'Evidence AR') for r in scored),
            **{key: statistics.mean(values) for key, values in fractions.items()}})
    return result


def query_banks(root, lookup):
    data = {name: records(root/'evidence/historical'/f'{name}.jsonl')
            for name in ('task2_curated', 'task2_large', 'task3_curated', 'task3_large')}
    counts = {name: len(rows) for name, rows in data.items()}
    require(counts == {'task2_curated': 20, 'task2_large': 100, 'task3_curated': 28, 'task3_large': 98}, 'Query bank coverage')
    for name, rows in data.items():
        require(len({r['example_id'] for r in rows}) == len(rows), 'Duplicate bank IDs '+name)
    genes = {}
    for name in ('task2_curated', 'task2_large'):
        genes[name] = set()
        for row in data[name]:
            match = re.fullmatch(r'task2_(.+?)_(?:large_)?\d+', row['example_id'])
            require(match is not None, 'Unrecognized gene key')
            genes[name].add(match.group(1))
    require(len(genes['task2_curated']) == 20 and len(genes['task2_large']) == 100, 'Gene-bank sizes')
    require(not genes['task2_curated'] & genes['task2_large'], 'Curated-gene exclusion failed')
    topics = {name: dict(Counter(r['topic'] for r in data[name])) for name in ('task3_curated', 'task3_large')}
    require(len(topics['task3_curated']) == len(topics['task3_large']) == 7, 'Topic counts')
    require(set(topics['task3_curated'].values()) == {4} and set(topics['task3_large'].values()) == {14}, 'Queries per topic')
    return {'counts': {'task1_lookup': lookup['records'], **counts}, 'topic_counts': topics,
            'task2_gene_overlap': len(genes['task2_curated'] & genes['task2_large'])}


def verify(root):
    lookup = task1(root)
    settings = evidence_settings(read(root/'paper_results/data/evidence_settings.json'))
    inventory = read(root/'paper_results/inventory.json')
    item = next(r for r in inventory['items'] if r['id'] == 'supplement_table_12')
    require(len(item['expected_rows']) == len(settings), 'Evidence table rows')
    for i, (expected, computed) in enumerate(zip(item['expected_rows'], settings)):
        require(expected[1] == ('Yes' if i == 0 else 'No'), 'Evidence configuration label')
        require(expected[2:] == [f'{computed[k]:.4f}' for k in ('faithfulness','ar','grounded','anchor')], 'Evidence table values')
    plotted = read(root/'evidence/historical/plot_payload.json')['optional_stack']
    require(len(plotted) == len(settings), 'Evidence figure configurations')
    for computed, recorded in zip(settings, plotted):
        for key, field in [('faithfulness','paper_faithfulness'),('ar','paper_ar'),('grounded','real_grounded'),('anchor','real_anchor')]:
            near(computed[key],recorded[field],'Evidence figure '+computed['configuration']+key)
    banks = query_banks(root, lookup)
    bank_table = next(r for r in inventory['items'] if r['id'] == 'supplement_table_3')['expected_rows']
    expected_sizes = [banks['counts'][k] for k in ('task1_lookup','task2_curated','task2_large','task3_curated','task3_large')]
    require([int(r[1].replace('{,}','')) for r in bank_table] == expected_sizes, 'Current paper query-bank counts')
    return {'passed': True, 'task1': lookup, 'evidence_settings': settings, 'query_banks': banks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(ROOT)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'RESULTS.json').write_text(json.dumps(result, indent=2)+chr(10), encoding='utf-8')
    with (args.out/'supplement_table_12.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result['evidence_settings'][0]))
        writer.writeheader()
        writer.writerows(result['evidence_settings'])
    print(json.dumps({'passed':True,'task1_records':lookup_count(result),'evidence_settings':len(result['evidence_settings']),
                      'query_banks':result['query_banks']['counts']}))


def lookup_count(result):
    return result['task1']['records']


if __name__ == '__main__':
    main()
