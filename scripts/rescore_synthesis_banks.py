"""Recompute the four synthesis banks using published answer/evidence recipes.

The bank links reuse exact inputs, not saved score values. Large-bank contexts
are recorded selections; curated contexts retain their reconstruction scope.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys

import rescore_matched_text as matched
import rescore_development_text as development
from replay_paper_inputs import read, records, require
from rescore_primary_text import check_model, reconstruct, sha
from citation_normalization import normalize_title

ROOT = Path(__file__).resolve().parents[1]
BANK_SIZES = {'task2_curated': 20, 'task2_large': 100, 'task3_curated': 28, 'task3_large': 98}
METRICS = ('faithfulness', 'ar', 'csr', 'cvr', 'citation_count', 'verified_citation_count')


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_links(root=ROOT):
    data = read(root / 'text_inputs/banks/BANK_LINKS.json')
    links = data['records']
    require(Counter(r['bank'] for r in links) == BANK_SIZES, 'Bank coverage changed')
    require(len({(r['bank'], r['example_id']) for r in links}) == 246, 'Duplicate bank identity')
    provenance = {r['file']: r for r in read(root / 'HISTORICAL_PROVENANCE.json')['files']}
    require(len(data['banks']) == len(provenance) == 4, 'Incomplete bank provenance')
    for bank in data['banks']:
        expected = provenance[bank['file']]
        require(all(bank[k] == expected[k] for k in ('source_sha256', 'public_sha256', 'rows')), 'Bank provenance mismatch')
        require(file_sha(root / bank['file']) == bank['public_sha256'], 'Public bank projection changed')
    for link in links:
        large = link['bank'].endswith('_large')
        require(link['task'] == link['bank'].split('_')[0], 'Task alias mismatch')
        require(link['source_scope'] == ('matched' if large else 'development'), 'Wrong source scope')
        require(link['source_configuration'] == ('task_conditioned' if large else 'Primary outcome scoring'), 'Wrong source configuration')
        require(link['context_provenance'] == ('original_selected_context_log' if large else 'run_bound_reconstruction'), 'Context provenance mismatch')
        require(link['citation_mode'] == 'paper_proxy', 'Citation mode changed')
        require(link['context_ids'] and not any(k in link for k in METRICS), 'Invalid bank link or embedded score')
    return links


def resolve_bibliography(data, contexts):
    resolved = {}
    require(data.get('title_keys_hashed') is True, 'Unreviewed title lookup')
    for key, original in data['records'].items():
        row = dict(original)
        for field in ('title', 'search_text'):
            require(field not in row and field + '_recipe' in row, 'Source prose must remain an acquisition recipe')
            row[field] = reconstruct(row.pop(field + '_recipe'), contexts)
            require(isinstance(row[field], str), 'Missing citation source')
        if row.pop('restore_meta_title', False):
            row['meta'] = dict(row['meta'], title=row['title'])
        require(matched.record_digest(row) == key, 'Citation reconstruction differs')
        resolved[key] = row
    lookups = {}
    for task, maps in data['lookups'].items():
        lookups[task] = {'pmid': {}, 'title': {}}
        for kind, entries in maps.items():
            require(kind in ('pmid', 'title'), 'Invalid citation kind')
            for key, identifier in entries.items():
                require(identifier in resolved, 'Unknown bibliography record')
                row = resolved[identifier]
                actual = row['pmid'] if kind == 'pmid' else normalize_title(row['title'])
                require((actual if kind == 'pmid' else sha(actual)) == key, 'Citation identity mismatch')
                lookups[task][kind][actual] = row
    return lookups


def load_inputs(matched_inputs, development_inputs, root=ROOT):
    mr, mq, mc, mb = matched.load_inputs(matched_inputs, records(root / 'evidence/matched/outputs.jsonl'))
    dr, dq, dc = development.load_inputs(development_inputs, development.expected_rows())
    contexts = dict(mc)
    for key, value in dc.items():
        require(key not in contexts or contexts[key] == value, 'Conflicting evidence identity')
        contexts[key] = value
    require(load(root / 'text_inputs/banks/context_recipes.json.gz') == {}, 'Unexpected extra source recipes')
    require(load(root / 'text_inputs/banks/evidence_index.json.gz') == [], 'Unexpected additional evidence sources')
    require(load(root / 'text_inputs/banks/contexts.json.gz') == [], 'Unexpected distributed source text')
    cb = resolve_bibliography(load(root / 'text_inputs/banks/bibliography.json.gz'), contexts)
    mm = {(r['task'], r['example_id']): r for r in mr if r['configuration'] == 'task_conditioned'}
    dm = {(r['task'], r['example_id']): r for r in dr if r['configuration'] == 'Primary outcome scoring'}
    selected = []
    for link in verify_links(root):
        large = link['source_scope'] == 'matched'
        row = (mm if large else dm)[link['task'], link['example_id']]
        query = (mq if large else dq)[row['query_id']]
        require(sha(query) == link['query_sha256'] and sha(row['answer']) == link['answer_sha256'], 'Bank answer/query identity differs')
        require(row['context_ids'] == link['context_ids'] and all(k in contexts for k in link['context_ids']), 'Bank context sequence differs')
        selected.append(dict(link, query=query, answer=row['answer']))
    return selected, contexts, {'matched': mb, 'development': cb}


def citation_units(ev, row, diagnostics):
    if row['task'] == 'task2':
        total, supported = 1, int(row['csr'] > 0)
    else:
        total, supported = diagnostics['scoped_units'], diagnostics['supported_units']
    pmids = {c['value'] for c in ev.extract_citations(row['answer']) if c['type'] == 'pmid'}
    return {'example_id': row['example_id'], 'distinct_pmid_count': len(pmids), 'citation_mode': 'paper_proxy',
            'csr_supported_count': supported, 'csr_total_count': total}


def assemble(expected, computed):
    wanted = {(bank, r['example_id']) for bank, rows in expected.items() for r in rows}
    actual = {(r['bank'], r['example_id']): r for r in computed}
    require(len(actual) == len(computed) == len(wanted) and set(actual) == wanted, 'Incomplete recomputed bank rows')
    maxima = dict.fromkeys(METRICS, 0.0)
    banks = {}
    for bank, rows in expected.items():
        banks[bank] = []
        for old in rows:
            value = actual[bank, old['example_id']]
            for metric in METRICS:
                require(metric in value and isinstance(value[metric], (int, float)) and math.isfinite(value[metric]), 'Missing or nonfinite computed metric')
                delta = abs(value[metric] - old[metric])
                maxima[metric] = max(maxima[metric], delta)
                require(delta <= (1e-6 if metric in ('faithfulness', 'ar') else 1e-12), 'Recomputed metric mismatch: ' + bank + '/' + old['example_id'] + '/' + metric)
            metadata = {k: v for k, v in old.items() if k not in METRICS}
            banks[bank].append(dict(metadata, **{k: value[k] for k in METRICS}))
    return banks, maxima


def verify_plot_values(root, banks):
    reference = read(root / 'evidence/historical/plot_payload.json')['thresholds']
    threshold_values = []
    for expected in reference:
        task = 'task2' if '2' in expected['evaluation_set'] else 'task3'
        bank = task + ('_curated' if 'curated' in expected['evaluation_set'].lower() else '_large')
        rows, cutoff = banks[bank], expected['threshold']
        require(cutoff in (.8, .85, .9, .95) and expected['n'] == len(rows), 'Threshold identity changed')
        result = dict(evaluation_set=expected['evaluation_set'], threshold=cutoff, n=len(rows))
        for metric in ('faithfulness', 'ar', 'csr', 'cvr'):
            result[metric + '_pass'] = statistics.mean(r[metric] >= cutoff for r in rows)
            require(result[metric + '_pass'] == expected[metric + '_pass'], 'Threshold plot value differs')
        threshold_values.append(result)
    require(len(threshold_values) == 16, 'Threshold grid incomplete')
    families = ('what', 'how', 'summarize')
    topics = ('clinical_features', 'diagnosis_screening', 'biomarkers', 'epidemiology_population', 'methods_study_design', 'risk_pathogenesis', 'general_autism')
    retained = records(root / 'evidence/historical/task3_large.jsonl')
    heatmap = []
    for topic in topics:
        for family in families:
            chosen = [r for r in banks['task3_large'] if r['topic'] == topic and r['query'].strip().lower().startswith(family)]
            original = [r for r in retained if r['topic'] == topic and r['query'].strip().lower().startswith(family)]
            require(len(chosen) == len(original) and chosen, 'Heatmap grouping differs')
            value = statistics.mean(r['faithfulness'] for r in chosen)
            require(format(value, '.3f') == format(statistics.mean(r['faithfulness'] for r in original), '.3f'), 'Printed heatmap cell differs')
            heatmap.append({'topic': topic, 'family': family, 'n': len(chosen), 'faithfulness': value})
    scorecard = {bank: {k: statistics.mean(r[k] for r in rows) for k in ('faithfulness', 'ar', 'csr', 'cvr')} for bank, rows in banks.items()}
    return {'thresholds': threshold_values, 'topic_heatmap': heatmap, 'synthesis_scorecard': scorecard,
            'scatter': {bank: [{k: r[k] for k in ('example_id', 'faithfulness', 'ar', 'cvr')} for r in rows] for bank, rows in banks.items() if bank.endswith('_large')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matched-inputs', type=Path, required=True)
    parser.add_argument('--development-inputs', type=Path, required=True)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'Choose a new output directory')
    selected, contexts, bibliographies = load_inputs(args.matched_inputs, args.development_inputs)
    check_model(args.embedding_dir, read(ROOT / 'paper_results/text_scoring_model.json'))
    settings = [r for r in read(ROOT / 'paper_results/development_scoring.json')['configurations'] if r['configuration'] == 'Primary outcome scoring']
    require(len(settings) == 2 and all(s['model'] == 'BAAI/bge-base-en-v1.5' for s in settings), 'Unexpected curated scoring configuration')
    scorers = {}
    for setting in settings:
        path = (ROOT / setting['scorer_file']).resolve()
        require(path.is_relative_to(ROOT) and file_sha(path) == setting['scorer_sha256'], 'Scoring closure changed')
        spec = importlib.util.spec_from_file_location(setting['id'], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        scorers[setting['task']] = (module, setting)
    args.out.mkdir(parents=True)
    for key in ('HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TEMP', 'TMP'):
        path = args.out.resolve() / 'cache' / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    sys.path.insert(0, str(ROOT / 'code_inspection'))
    import evaluate_paper_style as ev
    torch.set_num_threads(4)
    class Encoder:
        def __init__(self):
            self.model = SentenceTransformer(str(args.embedding_dir), device=args.device, local_files_only=True)
            self.cache = {}
        def encode(self, texts, **kwargs):
            missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
            if missing:
                self.cache.update(zip(missing, self.model.encode(missing, **kwargs)))
            return np.asarray([self.cache[t] for t in texts], dtype='float32')
    encoder = Encoder()
    expected = {bank: records(ROOT / 'evidence/historical' / (bank + '.jsonl')) for bank in BANK_SIZES}
    expected_units = read(ROOT / 'evidence/historical/citation_unit_counts.json')
    units = {bank: [] for bank in BANK_SIZES}
    computed = []
    for index, row in enumerate(selected):
        task, answer, query = row['task'], row['answer'], row['query']
        scorer, setting = scorers[task] if row['source_scope'] == 'development' else (ev, {'faithfulness_mode': 'default' if task == 'task2' else 'task3_evidence_weighted', 'ar_mode': task + '_question_lead'})
        faithful = scorer.faithfulness_score(task, answer, [contexts[k] for k in row['context_ids']], encoder, mode=setting['faithfulness_mode'])
        ar = scorer.answer_relevance(query, scorer.answer_body_for_relevance(task, answer), encoder, task=task, mode=setting['ar_mode'])
        csr, cvr, verified, cited, diagnostics = ev.citation_support_rate(task, answer, bibliographies[row['source_scope']][task], query=query, citation_mode=row['citation_mode'], row_topic=row['topic'])
        result = {'bank': row['bank'], 'example_id': row['example_id'], 'faithfulness': faithful, 'ar': ar, 'csr': csr, 'cvr': cvr, 'verified_citation_count': verified, 'citation_count': cited}
        computed.append(result)
        units[row['bank']].append(citation_units(ev, dict(row, csr=csr), diagnostics))
        if (index + 1) % 25 == 0:
            print('Scored ' + str(index + 1) + '/246', flush=True)
    banks, maxima = assemble(expected, computed)
    for bank in BANK_SIZES:
        require({r['example_id']: r for r in units[bank]} == {r['example_id']: r for r in expected_units[bank]}, 'Citation unit counts differ: ' + bank)
    from replay_historical_statistics import verify as verify_statistics
    from replay_revision_tables import verify as verify_revision
    stats = verify_statistics(ROOT, banks=banks, include_development=False)
    citations = verify_revision(ROOT, banks_override=banks, units_override=units)
    plots = verify_plot_values(ROOT, banks)
    for name, value in (('BANKS.json', banks), ('CITATION_UNITS.json', units), ('PLOT_VALUES.json', plots)):
        (args.out / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    (args.out / 'RESCORED.jsonl').write_text(''.join(json.dumps(r, separators=(',', ':')) + '\n' for r in computed), encoding='utf-8')
    report = {'passed': True, 'records': len(computed), 'banks': BANK_SIZES, 'metric_and_count_comparisons': len(computed) * len(METRICS),
              'citation_unit_records_verified': 246, 'max_abs_difference': maxima,
              'statistics_checks': stats['checks'], 'citation_table_checks': citations['checks'],
              'threshold_plot_values_verified': 64, 'heatmap_cells_verified': 21, 'scatter_points_verified': 198,
              'synthesis_bank_text_replay_complete': True, 'full_paper_complete': False,
              'source_context_provenance': {'large': 'original_selected_context_log', 'curated': 'run_bound_reconstruction'},
              'task1_rescored': False, 'additional_development_configurations_rescored': False,
              'new_answers': 0, 'paid_api_calls': 0, 'additional_network_requests': 0,
              'input_sha256': {scope: {p.name: file_sha(p) for p in folder.glob('*.json.gz')} for scope, folder in [('matched', args.matched_inputs), ('development', args.development_inputs)]},
              'bank_links_sha256': file_sha(ROOT / 'text_inputs/banks/BANK_LINKS.json'),
              'rescorer_sha256': file_sha(Path(__file__)), 'computed_output_sha256': file_sha(args.out / 'RESCORED.jsonl')}
    (args.out / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'input_sha256'}, indent=2))


if __name__ == '__main__':
    main()
