"""Recompute primary Faithfulness/AR from exact strings with the retained encoder.

Requires all exact evidence and authorized answer inputs by default. A partial
run is explicitly marked and never reported as whole-paper reproduction.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from replay_paper_inputs import read, records, require
from replay_narrative_records import unique

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('faithfulness', 'ar', 'ar_without_question_lead', 'equal_unit_faithfulness')


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def reconstruct(parts, contexts):
    result = []
    for piece in parts:
        if 'literal' in piece:
            require(set(piece) == {'literal'} and isinstance(piece['literal'], str), 'Invalid literal recipe')
            result.append(piece['literal'])
        else:
            require(set(piece) == {'source', 'start', 'end', 'transform'}, 'Invalid source recipe')
            require(piece['transform'] in ('identity', 'lower', 'upper', 'title'), 'Unknown text transform')
            if piece['source'] not in contexts:
                return None
            source = contexts[piece['source']]
            require(type(piece['start']) is int and type(piece['end']) is int and
                    0 <= piece['start'] < piece['end'] <= len(source), 'Invalid source offsets')
            value = source[piece['start']:piece['end']]
            result.append(value if piece['transform'] == 'identity' else getattr(value, piece['transform'])())
    return ''.join(result)


def load_bundle(directory, expected):
    def load(name):
        return json.loads(gzip.decompress((directory / (name + '.json.gz')).read_bytes()))
    answers, queries, contexts = load('answers'), load('queries'), load('contexts')
    unique(answers, ('arm', 'packet_id'))
    unique(contexts, ('context_sha256',))
    indexed = {}
    for r in contexts:
        require(isinstance(r.get('text'), str) and sha(r['text']) == r['context_sha256'], 'Evidence text/hash mismatch')
        indexed[r['context_sha256']] = r['text']
    if (directory / 'query_recipes.json.gz').exists():
        for identifier, recipe in load('query_recipes').items():
            text = reconstruct(recipe['parts'], indexed)
            if text is not None:
                require(sha(text) == recipe['sha256'], 'Query reconstruction mismatch')
                require(identifier not in queries or queries[identifier] == text, 'Conflicting query values')
                queries[identifier] = text
    expected = {(r['arm'], r['packet_id']): r for r in expected}
    usable, missing = [], []
    for original in answers:
        r = dict(original)
        key = (r['arm'], r['packet_id'])
        require(key in expected, 'Unexpected scoring identity')
        e = expected[key]
        require(all(r[k] == e[k] for k in ('task', 'query_id', 'condition')), 'Scoring metadata mismatch')
        absent = [identifier for identifier in r['selected_context_ids'] if identifier not in indexed]
        if r['query_id'] not in queries or not isinstance(queries[r['query_id']], str):
            absent.append('query_text')
        for stage in ('raw', 'final'):
            text = r.get(stage + '_answer')
            if text is None and stage + '_recipe' in r:
                text = reconstruct(r[stage + '_recipe'], indexed)
                if text is not None:
                    r[stage + '_answer'] = text
            if not isinstance(text, str):
                absent.append(stage + '_answer')
            else:
                require(sha(text) == r[stage + '_sha256'], 'Answer text/hash mismatch')
        if absent:
            missing.append({'arm': r['arm'], 'packet_id': r['packet_id'], 'missing': absent})
        else:
            usable.append(r)
    supplied = {(r['arm'], r['packet_id']) for r in answers}
    missing.extend({'arm': a, 'packet_id': p, 'missing': ['answer_record']} for a, p in sorted(set(expected) - supplied))
    return usable, queries, indexed, missing


def check_model(directory, manifest):
    for name, wanted in manifest['files_sha256'].items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()) and path.is_file(), 'Missing embedding asset: ' + name)
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(actual == wanted, 'Embedding asset changed: ' + name)
    source = ROOT / manifest['scorer_file']
    require(hashlib.sha256(source.read_bytes()).hexdigest() == manifest['scorer_file_sha256'], 'Retained scorer changed')
    frozen = read(ROOT / 'MANIFEST.json')['files_sha256']
    for name in ('evaluate_paper_style.py', 'autism_gpt_mvp.py', 'evaluate_autism_gpt.py',
                 'evaluate_task3_realistic.py', 'gene_registry.py', 'task3_topic_rules.py'):
        relative = 'code_inspection/' + name
        require(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == frozen[relative], 'Evaluator dependency changed: ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--available-only', action='store_true')
    args = parser.parse_args()
    require(args.limit >= 0 and not args.out.exists(), 'Choose a new output directory and nonnegative limit')
    expected_rows = records(ROOT / 'prospective_20261126/data/primary_scores.jsonl')
    require(len(expected_rows) == 1416, 'Primary comparison coverage changed')
    usable, queries, contexts, missing = load_bundle(args.inputs, expected_rows)
    args.out.mkdir(parents=True)
    if missing and not args.available_only:
        (args.out / 'MISSING_INPUTS.json').write_text(json.dumps(missing, indent=2), encoding='utf-8', newline=chr(10))
        raise SystemExit('Exact inputs are missing; no scores were imputed. See MISSING_INPUTS.json.')
    if args.limit:
        usable = usable[:args.limit]
    check_model(args.embedding_dir, read(ROOT / 'paper_results/text_scoring_model.json'))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1')
    for name in ('HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TEMP', 'TMP'):
        directory = args.out.resolve() / 'cache' / name.lower()
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    sys.path.insert(0, str(ROOT / 'code_inspection'))
    import torch
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import evaluate_paper_style as ev
    from retained_score_answer import score_answer
    torch.set_num_threads(4)

    class CachedEncoder:
        def __init__(self, model):
            self.model, self.cache = model, {}

        def encode(self, texts, **kwargs):
            missing_texts = list(dict.fromkeys(text for text in texts if text not in self.cache))
            if missing_texts:
                self.cache.update(zip(missing_texts, self.model.encode(missing_texts, **kwargs)))
            return np.asarray([self.cache[text] for text in texts], dtype='float32')

    embedder = CachedEncoder(SentenceTransformer(str(args.embedding_dir), device=args.device, local_files_only=True))
    expected = {(r['arm'], r['packet_id']): r for r in expected_rows}
    differences = {stage + '.' + metric: 0.0 for stage in ('raw', 'final') for metric in METRICS}
    failures, comparisons = [], 0
    with (args.out / 'RESCORED.jsonl').open('w', encoding='utf-8', newline=chr(10)) as output:
        for i, row in enumerate(usable):
            target = expected[(row['arm'], row['packet_id'])]
            result = {k: row[k] for k in ('arm', 'packet_id', 'task', 'query_id', 'condition')}
            for stage in ('raw', 'final'):
                values = score_answer(ev, row['task'], queries[row['query_id']], row[stage + '_answer'],
                                      [contexts[k] for k in row['selected_context_ids']], embedder)
                result[stage] = {k: values[k] for k in METRICS}
                for metric in METRICS:
                    actual, wanted = values[metric], target[stage][metric]
                    label = stage + '.' + metric
                    if actual is None or wanted is None:
                        good = actual is wanted
                    else:
                        require(math.isfinite(actual) and math.isfinite(wanted), 'Nonfinite score')
                        difference = abs(actual - wanted)
                        differences[label] = max(differences[label], difference)
                        good = difference <= 1e-6
                    comparisons += 1
                    if not good:
                        failures.append({'arm': row['arm'], 'packet_id': row['packet_id'], 'metric': label,
                                         'computed': actual, 'expected': wanted})
            output.write(json.dumps(result, separators=(',', ':')) + chr(10))
            if (i + 1) % 25 == 0:
                print(json.dumps({'rescored': i+1, 'selected': len(usable), 'mismatches': len(failures)}), flush=True)
    report = {'passed_for_executed_scope': not failures, 'primary_text_rescoring_complete': len(usable) == 1416 and not missing and not failures,
              'expected_records': 1416, 'rescored_records': len(usable), 'metric_comparisons': comparisons,
              'missing_records': len(missing), 'mismatches': failures, 'max_abs_difference': differences,
              'tolerance': 1e-6, 'metrics': list(METRICS), 'device': args.device,
              'fresh_answer_generation': False, 'training_executed': False, 'paid_api_calls': 0,
              'whole_paper_rescoring_claimed': False}
    (args.out / 'REPORT.json').write_text(json.dumps(report, indent=2) + chr(10), encoding='utf-8', newline=chr(10))
    print(json.dumps({k: v for k, v in report.items() if k != 'mismatches'}), flush=True)
    if failures:
        raise SystemExit('Text metric comparison failed; inspect REPORT.json.')


if __name__ == '__main__':
    main()
