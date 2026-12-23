"""Recount expert numeric ratings and reproduce all seven published tables."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from replay_paper_inputs import read, require

ROOT = Path(__file__).resolve().parents[1]
EXPERT = ROOT / 'expert_assessment'
RATERS = {'Rater_A', 'Rater_B', 'Rater_C'}
METHODS = {'AutismGPT', 'OpenAI', 'Claude', 'Gemini', 'DeepSeek'}

def value(text):
    if text == '':
        return None
    result = float(text)
    require(math.isfinite(result), 'Nonfinite expert value')
    return result

def equal(actual, expected, label):
    if actual is None or expected is None:
        require(actual is None and expected is None, label + ': undefined-value mismatch')
    else:
        require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), label + ': numeric mismatch')

def ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in ordered[start:end]:
            result[index] = rank
        start = end
    return result

def spearman(pairs):
    if len(pairs) < 3:
        return None
    x, y = (ranks(list(values)) for values in zip(*pairs))
    x = [v - statistics.mean(x) for v in x]
    y = [v - statistics.mean(y) for v in y]
    denominator = math.sqrt(sum(v*v for v in x) * sum(v*v for v in y))
    return sum(a*b for a, b in zip(x, y)) / denominator if denominator else None

def load_data(folder=EXPERT):
    manifest = read(folder / 'DATA_MANIFEST.json')
    data = {}
    for filename, item in manifest['files'].items():
        require(Path(filename).name == filename and filename.endswith('.csv'), 'Unsafe expert input name')
        path = folder / 'data' / filename
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], 'Changed expert input: ' + filename)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == item['fields'] and 'minutes' not in reader.fieldnames, 'Expert field projection changed')
            data[filename] = list(reader)
        require(len(data[filename]) == item['rows'], 'Expert row count changed')
    require(len(data) == 8, 'Missing expert numeric file')
    return data

def verify_numeric(data):
    answers = data['answer_scores.csv']
    means = data['mean_of_three.csv']
    require(len(answers) == 600 and len(means) == 200, 'Expert sample size changed')
    groups = defaultdict(list)
    keys = set()
    ratio_checks = 0
    for row in answers:
        key = (row['rater'], row['answer_id'])
        require(key not in keys, 'Duplicate expert answer rating')
        keys.add(key)
        require(row['rater'] in RATERS and row['method'] in METHODS and row['task'] in {'task2', 'task3'}, 'Unexpected expert group')
        groups[row['answer_id']].append(row)
        counts = {name: int(row[name]) for name in ('scientific_claims', 'assessable_claims',
            'supported_claims', 'partial_claims', 'unsupported_claims', 'contradicted_claims',
            'unassessable_claims', 'strength_assessable_claims', 'overstated_claims', 'understated_claims')}
        require(all(v >= 0 for v in counts.values()), 'Negative claim count')
        require(sum(counts[name] for name in ('supported_claims', 'partial_claims', 'unsupported_claims', 'contradicted_claims')) == counts['assessable_claims'], 'Support categories do not sum')
        require(counts['assessable_claims'] + counts['unassessable_claims'] == counts['scientific_claims'], 'Assessability counts do not sum')
        for metric, numerator, denominator in (
            ('supported_fraction', counts['supported_claims'], counts['assessable_claims']),
            ('soft_support', counts['supported_claims'] + 0.5*counts['partial_claims'], counts['assessable_claims']),
            ('assessable_fraction', counts['assessable_claims'], counts['scientific_claims']),
            ('unassessable_fraction', counts['unassessable_claims'], counts['scientific_claims']),
            ('overstated_fraction', counts['overstated_claims'], counts['strength_assessable_claims']),
            ('understated_fraction', counts['understated_claims'], counts['strength_assessable_claims'])):
            equal(value(row[metric]), numerator / denominator if denominator else None, metric)
            ratio_checks += 1
    require(len(groups) == 200 and len({r['question_id'] for r in answers}) == 40, 'Answer/question coverage changed')
    require(sum(int(r['scientific_claims']) for r in answers) == 6700, 'Scientific-claim total changed')
    require(sum(int(r['unassessable_claims']) for r in answers) == 612, 'Unassessable claims changed')
    for rows in groups.values():
        require({r['rater'] for r in rows} == RATERS and len(rows) == 3, 'Incomplete rater coverage')
        for field in ('question_id', 'task', 'method', 'system', 'frozen_faithfulness', 'frozen_ar', 'frozen_content_ar'):
            require(len({r[field] for r in rows}) == 1, 'Mismatched expert answer identity: ' + field)
    mean_checks = 0
    mean_ids = set()
    for row in means:
        require(row['answer_id'] not in mean_ids and row['answer_id'] in groups, 'Invalid mean-answer identity')
        mean_ids.add(row['answer_id'])
        raters = groups[row['answer_id']]
        require(row['rater'] == 'Mean_of_3', 'Incorrect mean rater identity')
        for field in ('question_id', 'task', 'method', 'system', 'frozen_faithfulness', 'frozen_ar', 'frozen_content_ar'):
            require(row[field] == raters[0][field], 'Mean-answer identity mismatch: ' + field)
        for field in ('supported_fraction', 'soft_support', 'assessable_fraction', 'unassessable_fraction',
                      'overstated_fraction', 'understated_fraction', 'missing_citation_fraction',
                      'mapped_citation_support', 'overall_support', 'overall_calibration', 'addresses_question'):
            values = [value(r[field]) for r in raters]
            expected = statistics.mean(values) if all(v is not None for v in values) else None
            equal(value(row[field]), expected, 'Three-expert mean: ' + field)
            mean_checks += 1
    assertions = [dict(claim=name, value=number) for name, number in (
        ('sample.questions', len({r['question_id'] for r in answers})),
        ('sample.answers', len(groups)), ('sample.answer_ratings', len(answers)),
        ('sample.raters', len(RATERS)),
        ('sample.scientific_claim_ratings', sum(int(r['scientific_claims']) for r in answers)),
        ('sample.unassessable_claim_ratings', sum(int(r['unassessable_claims']) for r in answers)))]
    summary_checks = 0
    all_rows = answers + means
    for row in data['method_summary.csv']:
        selected = [r for r in all_rows if (r['task'], r['method'], r['rater']) == (row['task'], row['method'], row['rater']) and value(r[row['metric']]) is not None]
        require(len(selected) == int(row['n_answers']), 'Method-summary denominator changed')
        actual = statistics.mean(value(r[row['metric']]) for r in selected) if selected else None
        equal(value(row['mean']), actual, 'Method summary')
        assertions.append({'claim': 'method.' + '.'.join(row[k] for k in ('task', 'method', 'rater', 'metric')), 'value': actual})
        summary_checks += 1
    correlation_checks = 0
    for row in data['metric_correlations.csv']:
        selected = [r for r in all_rows if r['task'] == row['task'] and r['rater'] == row['rater'] and (row['method'] == 'All methods' or r['method'] == row['method'])]
        pairs = [(value(r[row['automatic_metric']]), value(r[row['human_outcome']])) for r in selected]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        require(len(pairs) == int(row['n_answers']), 'Correlation denominator changed')
        actual = spearman(pairs)
        equal(value(row['rho']), actual, 'Spearman correlation')
        assertions.append({'claim': 'correlation.' + '.'.join(row[k] for k in ('task', 'method', 'rater', 'automatic_metric')), 'value': actual})
        correlation_checks += 1
    return {'passed': True, 'questions': 40, 'answers': 200, 'answer_ratings': 600,
        'scientific_claim_ratings': 6700, 'unassessable_claim_ratings': 612,
        'fraction_checks': ratio_checks, 'three_expert_mean_checks': mean_checks,
        'method_summary_checks': summary_checks, 'spearman_checks': correlation_checks,
        'confidence_intervals_reestimated': False, 'expert_judgments_regenerated': False,
        'count': len(assertions), 'assertions': assertions}

def run(out, expert=EXPERT):
    require(not out.exists(), 'Choose a new output directory')
    require(not out.resolve().is_relative_to(expert.resolve()), 'Output must not modify expert inputs')
    result = verify_numeric(load_data(expert))
    out.mkdir(parents=True)
    proc = subprocess.run([sys.executable, '-B', str(expert / 'rebuild_tables.py'), '--out', str(out / 'tables')],
                          capture_output=True, text=True, encoding='utf-8')
    (out / 'render.log').write_text(proc.stdout + proc.stderr, encoding='utf-8')
    require(proc.returncode == 0, 'Expert table rendering failed')
    expected = read(expert / 'EXPECTED_TABLES.json')
    actual = read(out / 'tables/EXPERT_TABLE_MANIFEST.json')
    require(actual == expected, 'Expert table cells or source identities differ')
    require(len(actual['tables']) == 7 and sum(len(t['rows']) for t in actual['tables']) == 150, 'Expert table coverage changed')
    for table in actual['tables']:
        rendered = out / 'tables' / Path(table['file']).name
        require(hashlib.sha256(rendered.read_bytes()).hexdigest() == table['sha256'], 'Changed rendered table')
    result.update(tables_verified=['supplement_table_' + str(n) for n in range(30, 37)],
        table_rows=150, frozen_intervals_preserved=True, paid_calls=0, network_calls=0)
    (out / 'RESULTS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    report = run(parser.parse_args().out.resolve())
    print(json.dumps({key: value for key, value in report.items() if key != 'assertions'}, indent=2))
