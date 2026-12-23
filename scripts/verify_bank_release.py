"""Verify bank-release identities and saved validation proof, not live scores."""
import gzip
import json
from pathlib import Path

from replay_paper_inputs import read, require
from reproduce_paper import validate_inventory
from rescore_synthesis_banks import BANK_SIZES, file_sha, verify_links, sha


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def verify(root):
    links = verify_links(root)
    source_rows = {}
    for scope in ('matched', 'development'):
        folder = root / 'text_inputs' / scope
        rows = load(folder / 'answers.json.gz')
        queries = load(folder / 'queries.json.gz')
        recipes = load(folder / 'query_recipes.json.gz')
        for row in rows:
            if row['configuration'] not in ('task_conditioned', 'Primary outcome scoring'):
                continue
            qid = row['query_id']
            query_hash = sha(queries[qid]) if qid in queries else recipes[qid]['sha256']
            source_rows[scope, row['task'], row['example_id']] = dict(row, exact_query_sha256=query_hash)
    for row in links:
        source = source_rows[row['source_scope'], row['task'], row['example_id']]
        require(source['answer_sha256'] == row['answer_sha256'] and source['exact_query_sha256'] == row['query_sha256'], 'Published answer/query alias mismatch')
        require(source['context_ids'] == row['context_ids'], 'Published evidence alias mismatch')
    folder = root / 'text_inputs/banks'
    require(load(folder / 'contexts.json.gz') == [] and load(folder / 'context_recipes.json.gz') == {} and load(folder / 'evidence_index.json.gz') == [], 'Unexpected added evidence sources')
    biblio = load(folder / 'bibliography.json.gz')
    require(len(biblio['records']) == 103 and biblio['title_keys_hashed'], 'Curated bibliography coverage differs')
    for row in biblio['records'].values():
        require('title' not in row and 'search_text' not in row, 'Unreviewed citation source prose')
        for field in ('title_recipe', 'search_text_recipe'):
            require(field in row and any('source' in p for p in row[field]), 'Missing citation source recipe')
    proof = read(folder / 'LOCAL_RESCORING.json')
    require(proof['passed'] and proof['synthesis_bank_text_replay_complete'] and not proof['full_paper_complete'], 'Invalid scope of validation proof')
    require(proof['records'] == 246 and proof['banks'] == BANK_SIZES, 'Incomplete validation proof')
    require(proof['metric_and_count_comparisons'] == 1476 and proof['citation_unit_records_verified'] == 246, 'Incomplete metric checks')
    require(proof['rescorer_sha256'] == file_sha(root / 'scripts/rescore_synthesis_banks.py'), 'Scorer differs from validation run')
    require(proof['bank_links_sha256'] == file_sha(folder / 'BANK_LINKS.json'), 'Bank mapping differs from validation run')
    require(all(v <= 1e-6 for v in proof['max_abs_difference'].values()), 'Metric replay tolerance exceeded')
    review = read(folder / 'RIGHTS_REVIEW.json')
    require(not review['source_prose_distributed'] and review['additional_acquisition_roots'] == 0, 'Source distribution scope differs')
    coverage = read(root / 'paper_results/replay_coverage.json')
    inventory = validate_inventory(read(root / 'paper_results/inventory.json'))
    require(len(coverage['items']) == len(inventory) and {r['id'] for r in coverage['items']} == {r['id'] for r in inventory}, 'Per-item coverage map incomplete')
    require(not coverage['full_paper_complete'], 'Whole-paper gate must remain open')
    return {'passed': True, 'record_aliases_verified': 246, 'curated_bibliography_records': 103,
            'paper_items_mapped': len(inventory), 'live_text_rescoring_performed': False, 'full_paper_complete': False}


if __name__ == '__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), indent=2))
