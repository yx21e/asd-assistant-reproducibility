"""Check supplementary release identities without claiming a fresh scoring run."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from replay_paper_inputs import read, require
from rescore_development_text import expected_rows, identity, load, sha

ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    folder = root / 'text_inputs/additional_development'
    answers = load(folder / 'answers.json.gz')
    queries = load(folder / 'queries.json.gz')
    query_recipes = load(folder / 'query_recipes.json.gz')
    contexts = load(folder / 'contexts.json.gz')
    recipes = load(folder / 'context_recipes.json.gz')
    index = load(folder / 'evidence_index.json.gz')
    wanted = expected_rows('supplement', root)
    require(len(answers) == len(wanted) == 252 and len({identity(r) for r in answers}) == 252, 'Supplement response coverage changed')
    require({identity(r) for r in answers} == {identity(r) for r in wanted}, 'Supplement response identities differ')
    require(Counter(r['context_status'] for r in answers) == {'run_bound_reconstruction': 252}, 'Supplement context status changed')
    available = {r['context_sha256'] for r in index}
    require(len(available) == len(index) == 255, 'Duplicate or missing acquisition root')
    require(len(contexts) == 72 and len({r['context_sha256'] for r in contexts}) == 72, 'Reviewed context count changed')
    for row in contexts:
        require(sha(row['text']) == row['context_sha256'] and row['context_sha256'] in available, 'Distributed context hash mismatch')
    for key, value in queries.items():
        require(sha(value) == key, 'Query hash mismatch')
    require(len(set(queries) | set(query_recipes)) == 86, 'Supplement query coverage changed')
    pending = dict(recipes)
    while pending:
        ready = [k for k, parts in pending.items() if all(p['source'] in available for p in parts if 'source' in p)]
        require(ready, 'Missing or cyclic source recipe')
        available.update(ready)
        pending = {k: v for k, v in pending.items() if k not in ready}
    def references(parts):
        for part in parts:
            if 'literal' in part:
                require(set(part) == {'literal'} and isinstance(part['literal'], str), 'Invalid literal')
            else:
                require(set(part) == {'source', 'start', 'end', 'transform'} and part['source'] in available, 'Unknown recipe source')
                require(type(part['start']) is int and type(part['end']) is int and 0 <= part['start'] < part['end'], 'Invalid source offsets')
                require(part['transform'] in ('identity', 'lower', 'upper', 'title'), 'Unknown source transform')
    for parts in recipes.values():
        references(parts)
    for key, recipe in query_recipes.items():
        require(recipe['sha256'] == key, 'Query recipe identity differs')
        references(recipe['parts'])
    for row in answers:
        require(row['query_id'] in queries or row['query_id'] in query_recipes, 'Missing query')
        require('answer' not in row and 'answer_recipe' in row, 'Unreviewed literal answer')
        references(row['answer_recipe'])
        require(row['context_ids'] and set(row['context_ids']) <= available, 'Missing selected evidence')
    require(len({k for r in answers for k in r['context_ids']}) == 292, 'Selected-context coverage differs')
    config = read(root / 'paper_results/additional_development_scoring.json')
    require(config['records'] == 252 and len(config['configurations']) == 11, 'Scoring configuration count differs')
    target = {(r['task'], r['configuration']): r for r in read(root / 'evidence/historical/development_scores.json') if r['group'] == 'supplement'}
    require({(r['task'], r['configuration']) for r in config['configurations']} == set(target), 'Scoring scope differs')
    for row in config['configurations']:
        key = row['task'], row['configuration']
        require(row['prediction_sha256'] == target[key]['source_sha256'] and row['n'] == target[key]['n'], 'Prediction/configuration binding differs')
        path = (root / row['scorer_file']).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file(), 'Unsafe scoring path')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == row['scorer_sha256'], 'Scoring closure changed')
    report = read(folder / 'LOCAL_RESCORING.json')
    require(report['available_checks_passed'] and report['supplement_table10_text_replay_complete'], 'Supplement scoring proof incomplete')
    require(report['metric_comparisons'] == {'ar': 252, 'faithfulness': 252} and not report['mismatches'] and not report['deferred_faithfulness'], 'Missing metric verification')
    require(report['complete_table_rows'] == 11 and report['printed_metric_cells_verified'] == 22, 'Printed table verification incomplete')
    require(not report['full_paper_complete'], 'Supplement proof is not whole-paper completion')
    review = read(folder / 'RIGHTS_REVIEW.json')
    require(not review['article_prose_added'] and not review['full_articles_added'] and not review['omim_text_added'], 'Unreviewed source prose added')
    distribution = read(folder / 'DISTRIBUTION.json')
    require(distribution['direct_answers'] == 0 and distribution['source_offset_answers'] == 252, 'Answer distribution scope changed')
    return {'passed': True, 'responses': 252, 'configurations': 11, 'questions': 86,
            'selected_contexts': 292, 'acquisition_roots': 255, 'verified_metrics': 504,
            'printed_metric_cells': 22, 'live_text_scoring_performed': False, 'full_paper_complete': False}


if __name__ == '__main__':
    print(json.dumps(verify(ROOT), indent=2))
