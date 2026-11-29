"""Verify reported parameters against archived records and executable source."""
import argparse
import ast
from collections import Counter
import gzip
import json
from pathlib import Path

from replay_narrative_records import digest, unique
from replay_paper_inputs import read, records, require

ROOT = Path(__file__).resolve().parents[1]


def load_data(root):
    return json.loads(gzip.decompress((root / 'paper_results/data/method_records.json.gz').read_bytes()))


def verify(root):
    data = load_data(root)
    checks = []

    def check(identifier, actual, expected, location):
        require(actual == expected, 'Method record mismatch: ' + identifier)
        checks.append({'claim': identifier, 'computed': actual, 'paper_expected': expected,
                       'location': location, 'kind': 'record_or_source_verification'})

    for r in data['sources']:
        digest(r['sha256'])
    for scope in ('matched', 'small'):
        settings = data[scope]
        for key, value in [('topk', 5), ('max_new_tokens', 220), ('temperature', 0),
                           ('top_p', 1), ('router_threshold', .65), ('context_threshold', .25)]:
            check(scope + '.' + key, settings[key], value,
                  'sections/02_methods.tex:128; sections/implementation_details.tex:12,16; sections/new_question_diagnostic.tex:6')
        limits = settings['input_limits'] if scope == 'matched' else settings['input_budget_by_intended_task']
        check(scope + '.input_limits', limits, {'task2': 2048, 'task3': 1536},
              'sections/02_methods.tex:81; sections/implementation_details.tex:20; sections/new_question_diagnostic.tex:6')
    unique(data['adapters'], ('task',))
    require({r['task'] for r in data['adapters']} == {'task2', 'task3'}, 'Adapter coverage')
    for row in data['adapters']:
        digest(row['training_args_sha256'])
        for key, value in [('r', 16), ('lora_alpha', 32), ('lora_dropout', .05), ('seed', 42),
                           ('base_model_name_or_path', 'Qwen/Qwen2.5-3B-Instruct')]:
            check(row['task'] + '.adapter.' + key, row[key], value,
                  'sections/02_methods.tex:81; sections/implementation_details.tex:20')
    check('embedding.dimension', data['embedding']['hidden_size'], 768,
          'sections/02_methods.tex:128; sections/implementation_details.tex:10')
    for key, value in [('cosine', .90), ('token_jaccard', .65)]:
        check('overlap.threshold.' + key, data['overlap_thresholds'][key], value, 'sections/prospective_evaluation.tex:6')
    audit = data['synthetic_judge_audit']
    for key, count in [('invalid_quote_judgments', 3), ('evidence_label_disagreements', 5)]:
        unique(audit[key], ('case_id', 'arm'))
        check('synthetic.judge.' + key, len(audit[key]), count, 'sections/evidence_change_diagnostic.tex:10')
    require(audit['scores_replaced_or_corrected'] is False, 'Audit labels were not corrected into gold')
    requests = data['external_request_settings']
    keys = unique(requests, ('provider', 'packet_id'))
    primary = records(root / 'prospective_20261126/data/primary_scores.jsonl')
    providers = {'openai': 6144, 'anthropic': 1600, 'google': 3072, 'deepseek': 1600}
    external = [r for r in primary if r['arm'] in providers]
    require(keys == {(r['arm'], r['packet_id']) for r in external}, 'Request-to-score join')
    for r in requests:
        digest(r['request_sha256'])
        require(r['http_status'] == 200 and type(r['output_limit']) is int, 'Unsuccessful/malformed request')
    for provider, expected in providers.items():
        rows = [r for r in requests if r['provider'] == provider]
        check('external.' + provider + '.output_budget', sorted({r['output_limit'] for r in rows}), [expected],
              'sections/prospective_evaluation.tex:16')

    # Match the implemented expression, not an unrelated numeric constant.
    source = (root / 'code_inspection/evaluate_paper_style.py').read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    expressions = [ast.dump(n.value, include_attributes=False) for n in ast.walk(tree)
                   if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
    expected = ast.dump(ast.parse('scores.append(0.55 * unit_ratio + 0.45 * sim)').body[0].value,
                        include_attributes=False)
    check('evaluator.grounding_similarity_formula', expressions.count(expected), 1,
          'sections/02_methods.tex:193; sections/appendix.tex:54')
    for relative, tokens, name, location in [
        ('code_inspection/final_challenge/summarize_challenge.py',
         ['np.random.default_rng(20261120)', 'size=(2000, len(d))', '[.025, .975]'],
         'small.bootstrap', 'sections/new_question_diagnostic.tex:8'),
        ('prospective_20261126/src/retained_aggregation.py',
         ['size=(2000, len(keys))', '[.025, .975]'],
         'source_bound.bootstrap', 'sections/prospective_evaluation.tex:18')]:
        text = (root / relative).read_text(encoding='utf-8-sig')
        for i, token in enumerate(tokens):
            check(name + '.' + str(i), token in text, True, location)
    require(len({r['claim'] for r in checks}) == len(checks), 'Duplicate method assertions')
    return {'passed': True, 'count': len(checks), 'assertions': checks,
            'scope': 'Archived parameter records and source inspection, not a training or inference rerun.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(ROOT)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'RESULTS.json').write_text(json.dumps(result, indent=2) + chr(10),
                                        encoding='utf-8', newline=chr(10))
    print(json.dumps({'passed': True, 'method_record_assertions': result['count']}))


if __name__ == '__main__':
    main()
