"""Recompute the 650 direct-answer synthesis diagnostics from exact text.

Reference contexts are retrospective scoring evidence, not external generation
inputs. This does not recover missing prompts or execute new API inference.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from replay_paper_inputs import read, require
from replay_reported_tables import tex_rows
from rescore_development_text import identity, load_inputs
from rescore_primary_text import check_model, sha

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('system', 'task', 'origin', 'model', 'response_model', 'query')
METRICS = ('reference_support_proxy', 'ar_frozen_question_lead', 'ar_without_question_lead', 'equal_unit_support_proxy')
PROVIDERS = ('openai', 'anthropic', 'google', 'deepseek')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def record_id(row):
    return sha(json.dumps(tuple(row[k] for k in FIELDS), ensure_ascii=False, separators=(',', ':')))


def expected_rows(root=ROOT):
    retained = csv_rows(root / 'evidence/external/per_query_scores.csv')
    require(len(retained) == 890, 'External diagnostic denominator changed')
    rows = [dict(task=r['task'], configuration=r['system'], example_id=record_id(r), original=r)
            for r in retained if r['task'] in ('task2', 'task3')]
    require(len(rows) == len({identity(r) for r in rows}) == 650, 'Missing or duplicate synthesis response')
    require(Counter(r['task'] for r in rows) == {'task2': 300, 'task3': 350}, 'Task denominators changed')
    return rows


def validate_bindings(rows, provenance):
    links = {identity(r): r for r in provenance['identities']}
    require(len(links) == len(provenance['identities']) == len(rows) == 650, 'Incomplete response binding')
    require(set(links) == {identity(r) for r in rows}, 'Response bindings differ')
    for row in rows:
        original = links[identity(row)]
        require(row['context_status'] == 'retained_local_reference_contexts', 'Incorrect evidence role')
        for key in ('query_id', 'answer_sha256', 'context_ids'):
            require(row[key] == original[key], 'Original text binding differs: ' + key)


def compare_scores(actual, expected):
    deltas = {}
    for metric in METRICS:
        require(metric in actual and actual[metric] is not None and expected[metric] != '', 'Missing metric: ' + metric)
        value, wanted = float(actual[metric]), float(expected[metric])
        require(math.isfinite(value) and math.isfinite(wanted), 'Nonfinite metric')
        deltas[metric] = abs(value - wanted)
        require(deltas[metric] <= 1e-6, 'Text score differs: ' + metric)
    require(type(actual['has_question_lead']) is bool, 'Lead diagnostic must be boolean')
    require(actual['has_question_lead'] == (expected['has_question_lead'] == 'True'), 'Question-lead diagnostic differs')
    require(type(actual['unit_count']) is int and actual['unit_count'] == int(expected['unit_count']), 'Unit count differs')
    return deltas


def verify_statistics(root, computed, bootstrap):
    targets = expected_rows(root)
    require(len(computed) == 650 and len({record_id(r) for r in computed}) == 650, 'Statistical scope incomplete')
    require({record_id(r) for r in computed} == {r['example_id'] for r in targets}, 'Statistical identities differ')
    expected = {r['example_id']: r['original'] for r in targets}
    for row in computed:
        original = expected[record_id(row)]
        require(row['cluster'] == original['cluster'], 'Cluster metadata changed')
        compare_scores(row, original)
    checks = []
    def near(label, actual, wanted):
        require(math.isfinite(float(actual)) and math.isclose(float(actual), float(wanted), abs_tol=1e-6, rel_tol=0), label)
        checks.append(label)
    group_fields = ('system', 'task', 'origin', 'model', 'response_model')
    groups = defaultdict(list)
    for row in computed:
        groups[tuple(row[k] for k in group_fields)].append(row)
    summaries = [r for r in csv_rows(root / 'evidence/external/summary_by_inference_regime.csv') if r['task'] in ('task2', 'task3')]
    require(len(groups) == len(summaries) == 10, 'Synthesis inference-regime count changed')
    require({tuple(r[k] for k in group_fields) for r in summaries} == set(groups), 'Inference-regime identities differ')
    means = {}
    for summary in summaries:
        key = tuple(summary[k] for k in group_fields)
        rows = groups[key]
        require(len(rows) == int(summary['n']) == (60 if summary['task'] == 'task2' else 70), 'Invalid group denominator')
        require(summary['complete_single_regime'] == 'True', 'Mixed or incomplete inference regime')
        result = {metric: float(np.mean([r[metric] for r in rows])) for metric in METRICS}
        for metric in METRICS:
            near('summary/' + '/'.join(key) + '/' + metric, result[metric], summary[metric])
        means[summary['task'], summary['system']] = result
    table = tex_rows(root / 'latex/tables/table_external_baselines_numeric.tex')
    require(len(table) == 10, 'Printed table row count changed')
    for cells, key in zip(table, [(t, p) for t in ('task2', 'task3') for p in ('local_historical_final',) + PROVIDERS]):
        for col, metric in enumerate(METRICS[:3], 2):
            require(cells[col] == format(means[key][metric], '.4f'), 'Printed diagnostic metric differs')
            checks.append('table/' + '/'.join(key) + '/' + metric)
    paired = csv_rows(root / 'evidence/external/paired_complete_bank_diagnostics.csv')
    require(len(paired) == len({(r['external_system'], r['task'], r['metric']) for r in paired}) == 32, 'Paired contrast scope changed')
    intervals = []
    for target in paired:
        task, provider, metric = target['task'], target['external_system'], target['metric']
        require(provider in PROVIDERS and task in ('task2', 'task3') and metric in METRICS, 'Unexpected paired contrast')
        members = [r for r in computed if r['system'] == provider and r['task'] == task]
        own = {r['query']: r for r in computed if r['system'] == 'local_historical_final' and r['task'] == task}
        require(len(members) == len(own) == int(target['n_pairs']) and {r['query'] for r in members} == set(own), 'Broken paired-query alignment')
        deltas, clusters = [], defaultdict(list)
        for row in members:
            difference = own[row['query']][metric] - row[metric]
            deltas.append(difference)
            clusters[row['cluster']].append(difference)
        lo, hi = bootstrap(deltas)
        cluster_values = [float(np.mean(v)) for v in clusters.values()]
        clo, chi = bootstrap(cluster_values)
        require(len(clusters) == int(target['n_clusters']), 'Cluster denominator differs')
        values = {'delta': float(np.mean(deltas)), 'query_ci_low': lo, 'query_ci_high': hi,
                  'macro_cluster_delta': float(np.mean(cluster_values)), 'cluster_ci_low': clo, 'cluster_ci_high': chi}
        for name, value in values.items():
            near('paired/' + provider + '/' + task + '/' + metric + '/' + name, value, target[name])
        intervals.append({'system': provider, 'task': task, 'metric': metric, **values})
    return {'passed': True, 'checks': len(checks), 'summary_metric_checks': 40, 'table_rows': 10,
            'printed_metric_cells': 30, 'paired_contrasts': 32, 'bootstrap_intervals': 64,
            'resamples_per_interval': 5000, 'paired_results': intervals,
            'summary_results': [{'task': task, 'system': system, **values}
                                for (task, system), values in means.items()], 'fresh_inference': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    require(not args.out.exists(), 'Use a new output directory')
    targets = expected_rows()
    rows, queries, contexts = load_inputs(args.inputs, targets, ('retained_local_reference_contexts',))
    provenance = read(ROOT / 'text_inputs/external_direct/SOURCE_PROVENANCE.json')
    validate_bindings(rows, provenance)
    source = ROOT / 'code_inspection/external_direct_scoring.py'
    require(hashlib.sha256(source.read_bytes()).hexdigest() == provenance['scorer_sha256'], 'Frozen scoring closure changed')
    check_model(args.embedding_dir, read(ROOT / 'paper_results/text_scoring_model.json'))
    args.out.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
    for name in ('HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TEMP', 'TMP'):
        path = args.out.resolve() / 'cache' / name.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    spec = importlib.util.spec_from_file_location('retained_external_scorer', source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    originals = {identity(r): r['original'] for r in targets}
    records, texts = [], []
    for row in rows:
        task, answer, query = row['task'], row['answer'], queries[row['query_id']]
        ctx = [contexts[k] for k in row['context_ids']]
        mode = 'default' if task == 'task2' else 'task3_evidence_weighted'
        body = scorer.answer_body_for_relevance(task, answer)
        lead = scorer.extract_question_lead(body)
        nolead = scorer._norm_space(body).replace(lead, '', 1).strip() if lead else body
        units = scorer.split_task_units(task, answer, mode=mode)
        texts.extend(ctx + units + [query, lead or body, nolead])
        records.append((row, ctx, body, nolead, lead, units, mode))
    texts = list(dict.fromkeys(texts))
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    model = SentenceTransformer(str(args.embedding_dir), device=args.device, local_files_only=True)
    vectors = model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    lookup = dict(zip(texts, vectors))
    class Cache:
        def encode(self, values, **kwargs):
            return np.asarray([lookup[v] for v in values], dtype='float32')
    cache = Cache()
    computed, failures = [], []
    maxima = dict.fromkeys(METRICS, 0.0)
    for row, ctx, body, nolead, lead, units, mode in records:
        original = originals[identity(row)]
        task, query = row['task'], queries[row['query_id']]
        unit_scores = [.55 * scorer.grounded_token_ratio(u, ctx) +
            .45 * float(np.clip(cache.encode([u]) @ cache.encode(ctx).T, 0, 1).max()) for u in units]
        values = dict(reference_support_proxy=scorer.faithfulness_score(task, row['answer'], ctx, cache, mode=mode),
            ar_frozen_question_lead=scorer.answer_relevance(query, body, cache, task=task, mode=task + '_question_lead'),
            ar_without_question_lead=scorer.answer_relevance(query, nolead, cache),
            equal_unit_support_proxy=float(np.mean(unit_scores)) if unit_scores else 0.0,
            has_question_lead=bool(lead), unit_count=len(units))
        try:
            differences = compare_scores(values, original)
            for key, value in differences.items(): maxima[key] = max(maxima[key], value)
        except ValueError as exc:
            failures.append({'record_id': row['example_id'], 'reason': str(exc), 'computed': values})
        computed.append(dict(original, **values))
    (args.out / 'RESCORED.jsonl').write_text(''.join(json.dumps(r, separators=(',', ':')) + chr(10) for r in computed), encoding='utf-8')
    stats = verify_statistics(ROOT, computed, scorer.bootstrap) if not failures else None
    if stats:
        (args.out / 'TABLE_S29.json').write_text(json.dumps(stats, indent=2) + chr(10), encoding='utf-8')
    complete = not failures and len(computed) == 650 and bool(stats and stats['passed'])
    report = {'external_synthesis_text_replay_complete': complete, 'available_checks_passed': complete,
              'responses': len(computed), 'questions': 130, 'selected_contexts': len({k for r in rows for k in r['context_ids']}),
              'metric_comparisons': len(computed) * 4, 'diagnostic_comparisons': len(computed) * 2,
              'max_abs_difference': maxima, 'tolerance': 1e-6, 'failures': failures,
              'table_rows': stats['table_rows'] if stats else 0, 'printed_metric_cells_verified': stats['printed_metric_cells'] if stats else 0,
              'paired_contrasts': stats['paired_contrasts'] if stats else 0, 'bootstrap_intervals': stats['bootstrap_intervals'] if stats else 0,
              'statistical_checks': stats['checks'] if stats else 0, 'device': args.device,
              'structured_external_text_replay_complete': False, 'original_external_request_recovery_complete': False,
              'missing_original_prompt_pairs': 398, 'new_answers': 0, 'paid_api_calls': 0, 'full_paper_complete': False}
    (args.out / 'REPORT.json').write_text(json.dumps(report, indent=2) + chr(10), encoding='utf-8')
    print(json.dumps(report), flush=True)
    require(complete, 'External synthesis text replay incomplete; see REPORT.json')


if __name__ == '__main__':
    main()
