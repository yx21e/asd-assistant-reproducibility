"""Recompute Supplement Table 24 from retained answers and acquired evidence.

All 128 conditions, including incorrect routes, remain in the original scope.
Stored scores are comparison targets only; no missing value is imputed.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from replay_paper_inputs import read, records, require
from replay_new_question_diagnostic import verify as verify_statistics
from rescore_development_text import identity, load_inputs
from rescore_primary_text import check_model, sha

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('faithfulness', 'ar', 'ar_without_question_lead', 'equal_unit_faithfulness', 'G', 'S')


def expected_rows(root=ROOT):
    retained = records(root / 'evidence/new_question/outputs.jsonl')
    require(len(retained) == 128, 'Diagnostic response count changed')
    result = [dict(task=r['intended_task'], configuration=r['configuration'] + '/' + r['condition'],
                   example_id=r['example_id'], original=r) for r in retained]
    require(len({identity(r) for r in result}) == 128, 'Duplicate diagnostic identity')
    return result


def validate_bindings(rows, provenance):
    bindings = provenance['identities']
    require(len(bindings) == len({identity(r) for r in bindings}) == len(rows) == 128, 'Incomplete input binding')
    index = {identity(r): r for r in bindings}
    for row in rows:
        require(identity(row) in index, 'Unbound scoring record')
        expected = index[identity(row)]
        for field in ('query_id', 'answer_sha256', 'context_ids'):
            require(row[field] == expected[field], 'Original input binding mismatch: ' + field)
        require(row['context_status'] == 'original_selected_context_logs', 'Diagnostic evidence is not an original log')


def compare_scores(actual, expected, tolerance=1e-6):
    differences = {}
    for metric in METRICS:
        value, wanted = actual[metric], expected[metric]
        require(value is not None and wanted is not None, 'Missing diagnostic metric: ' + metric)
        require(math.isfinite(value) and math.isfinite(wanted), 'Nonfinite diagnostic metric: ' + metric)
        differences[metric] = abs(value - wanted)
        require(differences[metric] <= tolerance, 'Text metric differs: ' + metric)
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    require(not args.out.exists(), 'Choose a new output directory')
    targets = expected_rows()
    rows, queries, contexts = load_inputs(args.inputs, targets, ('original_selected_context_logs',))
    config = read(ROOT / 'paper_results/new_question_scoring.json')
    provenance = read(ROOT / 'text_inputs/new_question/SOURCE_PROVENANCE.json')
    validate_bindings(rows, provenance)
    for binding in config['scorer_bindings']:
        path = (ROOT / binding['file']).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(), 'Invalid scorer path')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == binding['sha256'], 'Frozen diagnostic scorer changed')
    check_model(args.embedding_dir, read(ROOT / 'paper_results/text_scoring_model.json'))
    args.out.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1')
    for name in ('HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TEMP', 'TMP'):
        cache = args.out.resolve() / 'cache' / name.lower()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(cache)
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    sys.path.insert(0, str(ROOT / 'code_inspection'))
    import evaluate_paper_style as ev
    from retained_score_answer import score_answer
    torch.set_num_threads(4)

    class CachedEncoder:
        def __init__(self, model):
            self.model, self.cache = model, {}

        def encode(self, texts, **kwargs):
            missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
            if missing:
                self.cache.update(zip(missing, self.model.encode(missing, **kwargs)))
            return np.asarray([self.cache[t] for t in texts], dtype='float32')

    embedder = CachedEncoder(SentenceTransformer(str(args.embedding_dir), device=args.device, local_files_only=True))
    originals = {identity(r): r['original'] for r in targets}
    maxima = dict.fromkeys(METRICS, 0.0)
    computed, failures = [], []
    with (args.out / 'RESCORED.jsonl').open('w', encoding='utf-8', newline=chr(10)) as stream:
        for i, row in enumerate(rows):
            original = originals[identity(row)]
            scored = score_answer(ev, row['task'], queries[row['query_id']], row['answer'],
                                  [contexts[k] for k in row['context_ids']], embedder)
            actual = {k: scored[k] for k in METRICS}
            try:
                differences = compare_scores(actual, original['scores'])
                for metric in METRICS:
                    maxima[metric] = max(maxima[metric], differences[metric])
            except (ValueError, AssertionError) as exc:
                failures.append({'identity': list(identity(row)), 'reason': str(exc), 'computed': actual})
            result = deepcopy(original)
            result['scores'] = actual
            computed.append(result)
            stream.write(json.dumps(result, separators=(',', ':')) + chr(10))
            if (i + 1) % 16 == 0:
                print(json.dumps({'rescored': i + 1, 'total': len(rows), 'failures': len(failures)}), flush=True)
    statistics = None
    if not failures:
        statistics = verify_statistics(ROOT, rescored_rows=computed, abs_tol=1e-6)
        (args.out / 'TABLE_S24.json').write_text(json.dumps(statistics, indent=2) + chr(10), encoding='utf-8')
    complete = len(computed) == 128 and not failures and bool(statistics and statistics['passed'])
    report = {'new_question_text_replay_complete': complete, 'available_checks_passed': complete,
              'records': len(computed), 'questions': 32, 'conditions_per_question': 4,
              'original_context_logs': True, 'selected_contexts': len({k for r in rows for k in r['context_ids']}),
              'metric_comparisons': len(computed) * len(METRICS), 'max_abs_difference': maxima,
              'metrics': list(METRICS), 'tolerance': 1e-6, 'failures': failures, 'device': args.device,
              'table_rows': statistics['table_rows'] if statistics else 0,
              'printed_metric_cells_verified': 16 if complete else 0,
              'paired_intervals': statistics['paired_intervals'] if statistics else 0,
              'statistic_checks': statistics['check_count'] if statistics else 0,
              'route_mismatch_records_retained': sum(r['selected_task'] != r['intended_task'] for r in computed),
              'fresh_inference': False, 'paid_api_calls': 0, 'full_paper_complete': False}
    (args.out / 'REPORT.json').write_text(json.dumps(report, indent=2) + chr(10), encoding='utf-8')
    print(json.dumps(report), flush=True)
    require(complete, 'Diagnostic text replay is incomplete; see REPORT.json')


if __name__ == '__main__':
    main()
