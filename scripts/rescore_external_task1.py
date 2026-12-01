"""Recompute six external Task 1 response rows from retained answer/reference text."""
import argparse
import ast
from collections import defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('exact_match', 'token_f1', 'critical_token_recall')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode('utf-8')).hexdigest()


def load_inputs(root):
    folder = root / 'text_inputs/external_task1'
    provenance = json.loads((folder / 'SOURCE_PROVENANCE.json').read_text(encoding='utf-8'))
    for name, digest in provenance['inputs_sha256'].items():
        require(sha((folder / name).read_bytes()) == digest, 'Changed text input: ' + name)
    code = folder / 'retained_scorer.py'
    require(sha(code.read_bytes()) == provenance['scorer_sha256'], 'Changed scorer')
    nodes = {n.name: sha(ast.dump(n, include_attributes=False)) for n in ast.parse(code.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef)}
    require(nodes == provenance['function_asts'], 'Scoring function AST mismatch')
    answers = json.loads(gzip.decompress((folder / 'answers.json.gz').read_bytes()))
    refs = json.loads(gzip.decompress((folder / 'references.json.gz').read_bytes()))
    require(len(answers) == len({r['record_id'] for r in answers}) == 240, 'Missing/duplicate answers')
    require(len(refs) == 60, 'Wrong query/reference count')
    for qid, ref in refs.items():
        require(sha(ref['query']) == qid and sha(ref['reference']) == ref['reference_sha256'], 'Reference identity mismatch')
    for row in answers:
        require(row['query_id'] in refs and row['reference_sha256'] == refs[row['query_id']]['reference_sha256'], 'Wrong reference binding')
        require(sha(row['answer']) == row['answer_sha256'], 'Answer identity mismatch')
    return answers, refs, code


def compute(answers, refs, code):
    spec = importlib.util.spec_from_file_location('retained_task1', code)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    resources = {'task1_refs': {r['query']: {'response': r['reference']} for r in refs.values()}}
    calculated = []
    for row in answers:
        query = refs[row['query_id']]['query']
        score = scorer.score_task1([dict(row, query=query)], resources)[0]
        calculated.append({**{k: row[k] for k in ('record_id', 'system', 'origin', 'model', 'response_model')},
                           'query': query, **{k: score[k] for k in METRICS}})
    return calculated


def verify(root):
    answers, refs, code = load_inputs(root)
    calculated = compute(answers, refs, code)
    fields = ('system', 'origin', 'model', 'response_model', 'query')
    with (root / 'evidence/external/per_query_scores.csv').open(encoding='utf-8-sig', newline='') as stream:
        expected_rows = [r for r in csv.DictReader(stream) if r['task'] == 'task1']
    expected = {tuple(r[k] for k in fields): r for r in expected_rows}
    require(len(expected) == len(expected_rows) == 240, 'Expected identity scope mismatch')
    require({tuple(r[k] for k in fields) for r in calculated} == set(expected), 'Missing/duplicate query or provider regime')
    groups = defaultdict(list)
    for row in calculated:
        target = expected[tuple(row[k] for k in fields)]
        for metric in METRICS:
            require(row[metric] == float(target[metric]), 'Score mismatch: ' + row['record_id'] + '/' + metric)
        groups[tuple(row[k] for k in fields[:-1])].append(row)
    require(len(groups) == 6, 'Provider/request regimes must not be pooled')
    labels = {'openai':'OpenAI', 'anthropic':'Claude', 'google':'Gemini', 'deepseek':'DeepSeek'}
    document = (root / 'documentation/task1_external_summary.md').read_text(encoding='utf-8')
    summaries, printed = [], []
    for key, rows in sorted(groups.items()):
        summary = dict(zip(fields[:-1], key), n=len(rows), **{m: statistics.mean(r[m] for r in rows) for m in METRICS})
        regime = 'Archived' if summary['origin'] == 'archived_v2' else 'Supplemental'
        line = '| ' + ' | '.join([labels[summary['system']], regime, str(summary['n'])] + [format(summary[m], '.4f') for m in METRICS]) + ' |'
        require(line in document, 'Printed summary mismatch: ' + line)
        summaries.append(summary)
        printed.append(line)
    report = {'passed': True, 'records': 240, 'unique_queries': 60, 'metric_comparisons': 720,
              'max_abs_difference': 0.0, 'rows_verified': 6, 'printed_metric_cells': 18,
              'printed_count_cells': 6, 'summaries': summaries, 'printed_rows': printed,
              'raw_text_rescoring': True, 'stored_scores_used_as_outputs': False,
              'fresh_generation': False, 'paid_calls': 0, 'full_paper_complete': False}
    return report, calculated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'Use a new output directory')
    report, records = verify(ROOT)
    args.out.mkdir(parents=True)
    for name, value in [('REPORT', report), ('RECORDS', records)]:
        (args.out / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('summaries', 'printed_rows')}))


if __name__ == '__main__':
    main()
