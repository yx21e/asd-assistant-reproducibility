"""Verify the direct-answer diagnostic package and saved-prompt coverage."""
import ast
import hashlib
import json
from pathlib import Path

from replay_paper_inputs import read, require
from rescore_development_text import identity, load, sha
from rescore_external_direct import FIELDS, csv_rows, expected_rows, record_id, validate_bindings

ROOT = Path(__file__).resolve().parents[1]


def verify_requests(root, answers):
    folder = root / 'text_inputs/external_direct'
    retained = [r for r in csv_rows(root / 'evidence/external/per_query_scores.csv')
                if r['system'] != 'local_historical_final']
    index = {record_id(r): r for r in retained}
    availability = load(folder / 'request_availability.json.gz')
    requests = load(folder / 'original_requests.json.gz')
    present = {r['record_id']: r for r in requests}
    require(len(index) == len(availability) == 760, 'External request denominator changed')
    require(len(present) == len(requests) == 362, 'Saved prompt coverage changed')
    require({r['record_id'] for r in availability} == set(index), 'Request identities differ')
    answer_index = {r['example_id']: r for r in answers if r['configuration'] != 'local_historical_final'}
    for row in availability:
        key = row['record_id']
        original = index[key]
        require(all(row[k] == original[k] for k in FIELDS if k != 'query'), 'Request metadata differs')
        require(row['query_sha256'] == sha(original['query']), 'Request question differs')
        require(type(row['exact_prompt_present']) is bool and row['exact_prompt_present'] == (key in present), 'Wrong prompt availability')
        if key in answer_index:
            require(row['answer_sha256'] == answer_index[key]['answer_sha256'], 'Request answer binding differs')
        if key in present:
            prompt = present[key]
            require(prompt['query'] == original['query'], 'Saved prompt question differs')
            for name in ('system_prompt', 'user_prompt'):
                require(isinstance(prompt[name], str) and bool(prompt[name]), 'Empty saved prompt')
                require(sha(prompt[name]) == row[name + '_sha256'], 'Saved prompt hash differs')
        else:
            require(row['system_prompt_sha256'] is None and row['user_prompt_sha256'] is None, 'Missing prompt was filled')
    require(set(present) <= set(index), 'Unbound saved prompt')
    return {'saved_system_user_prompt_pairs': 362, 'missing_system_user_prompt_pairs': 398,
            'all_original_requests_available': False, 'complete_http_payloads_claimed': False}


def verify(root):
    folder = root / 'text_inputs/external_direct'
    answers = load(folder / 'answers.json.gz')
    provenance = read(folder / 'SOURCE_PROVENANCE.json')
    targets = expected_rows(root)
    require({identity(r) for r in targets} == {identity(r) for r in answers}, 'Response identities differ')
    validate_bindings(answers, provenance)
    queries = load(folder / 'queries.json.gz')
    require(len(queries) == 130 and not load(folder / 'query_recipes.json.gz'), 'Question coverage differs')
    require(all(sha(value) == key for key, value in queries.items()), 'Changed question text')
    expected = {r['example_id']: r['original'] for r in targets}
    index = load(folder / 'evidence_index.json.gz')
    available = {r['context_sha256'] for r in index}
    require(len(index) == len(available) == 474, 'Source-root count differs')
    contexts = load(folder / 'contexts.json.gz')
    inherited = {r['context_sha256']: r for r in load(root / 'text_inputs/matched/contexts.json.gz')}
    require(len(contexts) == len({r['context_sha256'] for r in contexts}) == 120, 'Distributed root count differs')
    for row in contexts:
        key = row['context_sha256']
        require(key in available and sha(row['text']) == key, 'Distributed source hash differs')
        require(inherited.get(key) == row, 'Distributed source was not inherited unchanged')
    recipes = load(folder / 'context_recipes.json.gz')
    require(not (set(recipes) & available), 'Ambiguous context recipe')
    pending = dict(recipes)
    while pending:
        ready = [key for key, parts in pending.items() if all(p['source'] in available for p in parts if 'source' in p)]
        require(ready, 'Missing or cyclic context recipe')
        available.update(ready)
        pending = {k: v for k, v in pending.items() if k not in ready}
    def parts_valid(parts):
        for part in parts:
            if 'literal' in part:
                require(set(part) == {'literal'} and isinstance(part['literal'], str), 'Invalid literal recipe')
            else:
                require(set(part) == {'source', 'start', 'end', 'transform'} and part['source'] in available, 'Invalid source recipe')
                require(type(part['start']) is int and type(part['end']) is int and 0 <= part['start'] < part['end'], 'Invalid source offsets')
                require(part['transform'] in ('identity', 'lower', 'upper', 'title'), 'Unknown transform')
    for parts in recipes.values():
        parts_valid(parts)
    for row in answers:
        require(row['query_id'] == sha(expected[row['example_id']]['query']) and row['query_id'] in queries, 'Wrong response question')
        require(row['context_ids'] and set(row['context_ids']) <= available, 'Missing selected evidence')
        require(('answer' in row) != ('answer_recipe' in row), 'Ambiguous answer representation')
        if 'answer' in row:
            require(sha(row['answer']) == row['answer_sha256'], 'Changed answer text')
        else:
            parts_valid(row['answer_recipe'])
    require(sum('answer_recipe' in r for r in answers) == 149, 'Answer recipe count differs')
    require(len({k for r in answers for k in r['context_ids']}) == 405, 'Selected evidence coverage differs')
    reviews = load(folder / 'answer_review.json.gz')
    require(len(reviews) == len({r['record_id'] for r in reviews}) == 650, 'Answer review coverage differs')
    reviewed = {r['record_id']: r for r in reviews}
    require(set(reviewed) == set(expected), 'Answer review identities differ')
    for row in answers:
        require(reviewed[row['example_id']]['direct_answer'] == ('answer' in row), 'Wrong answer review status')
    source = (root / 'code_inspection/external_direct_scoring.py').read_bytes()
    require(hashlib.sha256(source).hexdigest() == provenance['scorer_sha256'], 'Frozen scoring closure changed')
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.Assign))]
    definitions = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id: n for n in nodes}
    require(len(nodes) == len(definitions) == 19 and set(definitions) == set(provenance['scoring_function_asts']), 'Scoring AST coverage differs')
    for name, node in definitions.items():
        require(sha(ast.dump(node, include_attributes=False)) == provenance['scoring_function_asts'][name]['ast_sha256'], 'Scoring AST differs')
    require(provenance['retrospective_contexts_not_external_generation_inputs'], 'Incorrect evidence-access claim')
    require(provenance['original_requests_recovered_in_this_step'] == 0 and not provenance['all_requests_complete'], 'Incorrect request-recovery claim')
    score = read(folder / 'LOCAL_RESCORING.json')
    require(score['external_synthesis_text_replay_complete'] and not score['failures'], 'Incomplete text proof')
    for name, count in {'responses': 650, 'questions': 130, 'metric_comparisons': 2600,
                        'diagnostic_comparisons': 1300, 'table_rows': 10, 'printed_metric_cells_verified': 30,
                        'paired_contrasts': 32, 'bootstrap_intervals': 64, 'statistical_checks': 262}.items():
        require(score[name] == count, 'Incomplete verification: ' + name)
    require(all(v <= 1e-6 for v in score['max_abs_difference'].values()), 'Text metrics exceed tolerance')
    require(not score['structured_external_text_replay_complete'] and not score['full_paper_complete'], 'Incorrect text-replay scope')
    review = read(folder / 'RIGHTS_REVIEW.json')
    require(not review['new_source_prose_distributed'] and not review['new_numeric_sources_distributed'] and not review['missing_requests_filled'], 'Unreviewed distribution')
    acquisition = read(folder / 'ACQUISITION_VERIFICATION.json')
    require(acquisition['all_evidence_exact'] and not acquisition['missing_contexts'] and acquisition['context_count'] == 474, 'Incomplete acquisition proof')
    prompts = verify_requests(root, answers)
    return {'passed': True, 'responses': 650, 'questions': 130, 'table_rows': 10,
            'verified_metrics': 2600, 'verified_diagnostics': 1300, 'acquisition_roots': 474,
            'printed_metric_cells': 30, 'paired_intervals': 64, 'prompt_coverage': prompts,
            'live_text_scoring_performed': False, 'full_paper_complete': False}


if __name__ == '__main__':
    print(json.dumps(verify(ROOT), indent=2))
