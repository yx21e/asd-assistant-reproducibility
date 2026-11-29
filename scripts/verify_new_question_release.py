"""Check diagnostic release bindings without claiming live inference."""
import hashlib
import json
from pathlib import Path

from replay_paper_inputs import read, require
from rescore_development_text import identity, load, sha
from rescore_new_question_text import expected_rows, validate_bindings

ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    folder = root / 'text_inputs/new_question'
    answers = load(folder / 'answers.json.gz')
    provenance = read(folder / 'SOURCE_PROVENANCE.json')
    targets = expected_rows(root)
    require({identity(r) for r in targets} == {identity(r) for r in answers}, 'Diagnostic response scope differs')
    validate_bindings(answers, provenance)
    queries = load(folder / 'queries.json.gz')
    query_recipes = load(folder / 'query_recipes.json.gz')
    bank = {r['query_id']: r for r in read(root / 'evidence/new_question/bank.json')}
    for row in answers:
        require(row['query_id'] == sha(bank[row['example_id']]['query']), 'Question does not match retained bank')
    require(len(set(queries) | set(query_recipes)) == 32, 'Question count differs')
    for key, value in queries.items():
        require(sha(value) == key, 'Query hash mismatch')
    index = load(folder / 'evidence_index.json.gz')
    contexts = load(folder / 'contexts.json.gz')
    available = {r['context_sha256'] for r in index}
    require(len(index) == len(available) == 176, 'Acquisition root coverage differs')
    require(len(contexts) == len({r['context_sha256'] for r in contexts}) == 15, 'Reviewed context coverage differs')
    for row in contexts:
        require(sha(row['text']) == row['context_sha256'] and row['context_sha256'] in available, 'Reviewed source hash mismatch')
    recipes = load(folder / 'context_recipes.json.gz')
    pending = dict(recipes)
    while pending:
        ready = [k for k, parts in pending.items() if all(p['source'] in available for p in parts if 'source' in p)]
        require(ready, 'Missing or cyclic source recipe')
        available.update(ready)
        pending = {k: v for k, v in pending.items() if k not in ready}
    def check_parts(parts):
        for part in parts:
            if 'literal' in part:
                require(set(part) == {'literal'} and isinstance(part['literal'], str), 'Invalid literal recipe')
            else:
                require(set(part) == {'source', 'start', 'end', 'transform'} and part['source'] in available, 'Unknown recipe source')
                require(type(part['start']) is int and type(part['end']) is int and 0 <= part['start'] < part['end'], 'Invalid source offsets')
                require(part['transform'] in ('identity', 'lower', 'upper', 'title'), 'Unknown recipe transform')
    for parts in recipes.values():
        check_parts(parts)
    for key, recipe in query_recipes.items():
        require(recipe['sha256'] == key, 'Query recipe hash mismatch')
        check_parts(recipe['parts'])
    for row in answers:
        require(row['query_id'] in queries or row['query_id'] in query_recipes, 'Missing query')
        require(row['context_ids'] and set(row['context_ids']) <= available, 'Missing selected evidence')
        require(('answer' in row) != ('answer_recipe' in row), 'Ambiguous or missing answer representation')
        if 'answer' in row:
            require(sha(row['answer']) == row['answer_sha256'], 'Changed direct answer')
        else:
            check_parts(row['answer_recipe'])
    require(sum('answer_recipe' in r for r in answers) == 93, 'Answer recipe count differs')
    require(len({k for r in answers for k in r['context_ids']}) == 209, 'Selected evidence coverage differs')
    config = read(root / 'paper_results/new_question_scoring.json')
    require(config['records'] == 128 and config['questions'] == 32 and config['configurations'] == 8, 'Diagnostic size changed')
    require(config['score_task'] == 'intended_task_including_misroutes', 'Misroutes must remain in intended-task scoring')
    require(config['scorer_bindings'] == provenance['scorer_bindings'], 'Runtime source binding differs')
    for row in config['scorer_bindings']:
        path = (root / row['file']).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file(), 'Unsafe scorer path')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], 'Scoring source changed')
    score = read(folder / 'LOCAL_RESCORING.json')
    require(score['new_question_text_replay_complete'] and score['metric_comparisons'] == 768 and not score['failures'], 'Incomplete text-scoring proof')
    require(score['table_rows'] == 8 and score['printed_metric_cells_verified'] == 16 and score['paired_intervals'] == 24, 'Incomplete table/statistics verification')
    require(score['route_mismatch_records_retained'] == 48 and not score['full_paper_complete'], 'Incorrect diagnostic scope')
    require(all(v <= 1e-6 for v in score['max_abs_difference'].values()), 'Text metrics exceed tolerance')
    review = read(folder / 'RIGHTS_REVIEW.json')
    require(not review['article_prose_added'] and not review['full_articles_added'] and not review['omim_text_added'], 'Unreviewed source prose')
    acquisition = read(folder / 'ACQUISITION_VERIFICATION.json')
    require(acquisition['all_evidence_exact'] and not acquisition['missing_contexts'] and acquisition['context_count'] == 176, 'Incomplete acquisition proof')
    return {'passed': True, 'responses': 128, 'questions': 32, 'table_rows': 8, 'verified_metrics': 768,
            'selected_contexts': 209, 'acquisition_roots': 176, 'printed_metric_cells': 16,
            'paired_intervals': 24, 'live_text_scoring_performed': False, 'full_paper_complete': False}


if __name__ == '__main__':
    print(json.dumps(verify(ROOT), indent=2))
