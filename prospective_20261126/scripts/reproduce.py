"""Replay saved numerical outcomes; never generate or rescore answers."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from retained_aggregation import METRICS, aggregate, budget_summary

TABLE_METRICS = ('faithfulness', 'ar', 'ar_without_question_lead', 'csr', 'cvr')
ARMS = ('end_to_end', 'oracle_task', 'oracle_shared', 'oracle_no_adapter',
        'openai', 'anthropic', 'google', 'deepseek')
WITHHELD_ARMS = ('end_to_end', 'oracle_task', 'openai', 'anthropic', 'google', 'deepseek')
NAMES = {'end_to_end': 'End-to-end', 'oracle_task': 'Supplied task: task-specific',
         'oracle_shared': 'Supplied task: shared dense', 'oracle_no_adapter': 'Supplied task: no adapter',
         'openai': 'OpenAI', 'anthropic': 'Claude', 'google': 'Gemini', 'deepseek': 'DeepSeek'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(expected, actual, path='root', differences=None, tolerance=1e-12):
    differences = [] if differences is None else differences
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), path + ': keys differ')
        for key in expected:
            compare(expected[key], actual[key], path + '.' + key, differences, tolerance)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), path + ': list length differs')
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, path + '.' + str(index), differences, tolerance)
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and math.isfinite(actual), path + ': nonfinite/non-numeric')
        difference = abs(expected - actual)
        require(difference <= tolerance, path + ': numeric mismatch')
        differences.append(difference)
    else:
        require(expected == actual and type(expected) is type(actual), path + ': value/type differs')
    return differences


def verify_manifest(root):
    manifest = read(root / 'MANIFEST.json')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
              and p.relative_to(root).parts[0] != 'replay'
              and '__pycache__' not in p.relative_to(root).parts}
    require(actual == set(manifest['files_sha256']) | {'MANIFEST.json'}, 'Unexpected/missing artifact file')
    for relative, digest in manifest['files_sha256'].items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()), 'Unsafe artifact path')
        require(sha(path) == digest, 'SHA256 mismatch: ' + relative)
    return len(manifest['files_sha256'])


def validate(primary, diagnostic, index):
    require(len(primary) == 1416 and len(diagnostic) == 80 and len(index) == 147, 'Unexpected study size')
    bank = {r['query_id']: r for r in index}
    require(len(bank) == len(index), 'Duplicate query ID')
    require(Counter(r['task'] for r in index) == {'task2': 47, 'task3': 100}, 'Task denominator mismatch')
    wanted = set()
    for query in index:
        for arm in ARMS:
            wanted.add((query['task'], arm, 'available', query['query_id']))
        if query['paired_withheld_condition']:
            for arm in WITHHELD_ARMS:
                wanted.add((query['task'], arm, 'withheld', query['query_id']))
    keys = [(r['task'], r['arm'], r['condition'], r['query_id']) for r in primary]
    require(len(keys) == len(set(keys)) and set(keys) == wanted, 'Primary coverage/duplicate mismatch')
    for row in primary:
        require(row['source_group'] == bank[row['query_id']]['source_group'], 'Source-group mismatch')
        require(row['record_present'] is True, 'Expected outcome missing')
        require(row['record_status'] in ('ok', 'empty'), 'Unexpected outcome status')
        for stage in ('raw', 'final'):
            require(set(row[stage]) == set(METRICS), 'Unexpected score fields')
            for metric in METRICS:
                value = row[stage][metric]
                require(value is None or (type(value) in (int, float) and math.isfinite(value)), 'Invalid metric value')
                if stage == 'final' and not row['answer_nonempty']:
                    require(value is None, 'Empty answer must not enter score means')
    empty = [r for r in primary if not r['answer_nonempty']]
    require(len(empty) == 1 and empty[0]['task'] == 'task2' and empty[0]['arm'] == 'anthropic'
            and empty[0]['condition'] == 'available', 'Empty-outcome accounting changed')
    diagnostic_keys = [(r['packet_id'], r['cap']) for r in diagnostic]
    require(len(set(diagnostic_keys)) == 80, 'Duplicate diagnostic record')
    require(Counter((r['task'], r['arm'], r['cap']) for r in diagnostic) ==
            {(task, arm, cap): 10 for task in ('task2', 'task3')
             for arm in ('oracle_task', 'oracle_no_adapter') for cap in (220, 768)}, 'Diagnostic groups differ')
    require({r['packet_id'] for r in diagnostic if r['cap'] == 220} ==
            {r['packet_id'] for r in diagnostic if r['cap'] == 768}, 'Unpaired cap outcomes')
    for row in diagnostic:
        require(row['source_group'] == bank[row['query_id']]['source_group'], 'Diagnostic source mismatch')
        for stage in ('raw', 'final'):
            require(set(row[stage]) == set(METRICS), 'Unexpected diagnostic score fields')
            for value in row[stage].values():
                require(type(value) in (int, float) and math.isfinite(value), 'Invalid diagnostic metric')


def replay_budget(diagnostic, primary):
    original = {(r['arm'], r['packet_id']): r for r in primary}
    baseline, outputs, packets, differences, complete_check_differences = {}, {}, [], [], []
    for row in diagnostic:
        item = {'final_answer': row['final_answer_sha256']}
        if row['cap'] == 220:
            baseline[row['packet_id']] = item
            matched = original[row['arm'], row['packet_id']]
            for stage in ('raw', 'final'):
                differences.extend(compare(matched[stage], row[stage], tolerance=1e-6))
            full_check = row['archived_full_baseline_check']
            require(full_check['passed'] and full_check['tolerance'] == 1e-6, 'Baseline check contract changed')
            require(0 <= full_check['max_absolute_difference'] <= 1e-6, 'Full baseline check failed')
            complete_check_differences.append(full_check['max_absolute_difference'])
        else:
            item['original_220_token_prefix_identical'] = row['original_token_prefix_sha256'] == row['first_220_token_sha256']
            outputs[row['packet_id']] = item
            packets.append({'packet_id': row['packet_id'], 'intended_task': row['task'], 'arm': row['arm']})
    result = budget_summary(diagnostic, outputs, baseline, packets)
    result['original_220_scores_match'] = True
    # This archived full-unit check also covers diagnostic numeric leaves not distributed as text.
    result['original_220_max_difference'] = max(complete_check_differences, default=0.0)
    require(max(differences, default=0.0) <= result['original_220_max_difference'], 'Selected metric differences exceed full check')
    return result


def table_rows(summary, diagnostic):
    mapping = {(r['task'], r['arm'], r['condition']): r for r in summary['groups']}
    result = {}
    for condition, name in [('available', 'supplement_table_26'), ('withheld', 'supplement_table_27')]:
        selected = ARMS if condition == 'available' else WITHHELD_ARMS
        result[name] = []
        for task in ('task2', 'task3'):
            for arm in selected:
                group = mapping[task, arm, condition]
                result[name].append([task[-1], NAMES[arm], f"{group['nonempty_answers']}/{group['expected']}"] +
                                    [f"{group['final'][m]['mean']:.4f}" for m in TABLE_METRICS])
    result['main_table_2'] = []
    for task in ('task2', 'task3'):
        for arm in ('oracle_task', 'openai', 'anthropic', 'google', 'deepseek'):
            group = mapping[task, arm, 'available']
            result['main_table_2'].append([task[-1], 'ASD-Assistant' if arm == 'oracle_task' else NAMES[arm],
                f"{group['nonempty_answers']}/{group['expected']}"] +
                [f"{group['final'][m]['mean']:.4f}" for m in TABLE_METRICS])
    result['supplement_table_28'] = []
    for group in sorted(diagnostic['groups'], key=lambda r: (r['task'], r['arm'], r['cap'])):
        result['supplement_table_28'].append([group['task'][-1], 'No' if group['arm'] == 'oracle_no_adapter' else 'Yes',
            str(group['cap']), str(group['output_budget_stops']), str(group['fallback_count']),
            f"{group['raw']['faithfulness']['mean']:.4f}", f"{group['final']['faithfulness']['mean']:.4f}",
            f"{group['final']['ar']['mean']:.4f}", f"{group['final']['ar_without_question_lead']['mean']:.4f}"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'replay')
    args = parser.parse_args()
    checked = verify_manifest(ROOT)
    primary = rows(ROOT / 'data/primary_scores.jsonl')
    diagnostic = rows(ROOT / 'data/budget_scores.jsonl')
    index = read(ROOT / 'data/query_index.json')
    validate(primary, diagnostic, index)
    summary = aggregate(primary)
    budget = replay_budget(diagnostic, primary)
    differences = compare(read(ROOT / 'reference/primary_summary.json'), summary)
    differences.extend(compare(read(ROOT / 'reference/budget_summary.json'), budget))
    tables = table_rows(summary, budget)
    compare(read(ROOT / 'reference/table_rows.json'), tables)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in [('primary_summary', summary), ('budget_summary', budget), ('tables', tables)]:
        (args.output / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    for name, data in tables.items():
        headings = (['Task', 'Adapter', 'Cap', 'Stops', 'Fallback', 'Raw F', 'Final F', 'AR', 'AR_content']
                    if name == 'supplement_table_28' else ['Task', 'System', 'Nonempty/expected', 'F', 'AR', 'AR_content', 'CSR', 'CVR'])
        with (args.output / (name + '.csv')).open('w', encoding='utf-8', newline='') as output:
            writer = csv.writer(output)
            writer.writerow(headings)
            writer.writerows(data)
    report = {'passed': True, 'manifest_files': checked, 'query_counts': {'task2': 47, 'task3': 100},
              'expected_primary_outcomes': len(primary), 'nonempty_primary_outcomes': sum(r['answer_nonempty'] for r in primary),
              'primary_groups': len(summary['groups']), 'paired_contrasts': len(summary['paired_differences']),
              'diagnostic_records': len(diagnostic), 'new_diagnostic_generations': 40,
              'table_rows_checked': {k: len(v) for k, v in tables.items()},
              'numeric_values_checked': len(differences), 'max_absolute_difference': max(differences, default=0.0),
              'fresh_generation_or_rescoring': False, 'network_or_paid_calls': False}
    (args.output / 'VERIFICATION.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
