"""Recount narrative claims from observed identifiers, hashes and decision flags.

Hash projections verify counts, overlap and identity, not the scientific support
of answer text. They do not substitute for raw-text rescoring or fresh inference.
"""
import argparse
from collections import Counter
import gzip
import json
import re
from pathlib import Path

from replay_paper_inputs import read, records, require

ROOT = Path(__file__).resolve().parents[1]
SHA = re.compile(r'[0-9a-f]{64}')


def digest(value):
    require(isinstance(value, str) and SHA.fullmatch(value) is not None,
            'Invalid SHA256 identity')


def unique(rows, fields):
    keys = [tuple(r[k] for k in fields) for r in rows]
    require(all(all(v is not None and v != '' for v in k) for k in keys),
            'Missing identity: ' + str(fields))
    require(len(set(keys)) == len(keys), 'Duplicate identity: ' + str(fields))
    return set(keys)


def load_data(root):
    directory = root / 'paper_results/data/narrative'
    sources = read(directory / 'sources.json')
    required = {'router', 'structured_sources', 'matched_identities', 'synthetic_flags',
                'question_histories', 'small_query_identities', 'source_screen',
                'corpora', 'citation_review', 'external_coverage'}
    require(set(sources['files']) == required, 'Narrative projection coverage')
    require(len(sources['sources']) == 28, 'Missing source provenance')
    for source in sources['sources']:
        digest(source['source_sha256'])
    return {name: json.loads(gzip.decompress((directory / (name + '.json.gz')).read_bytes()))
            for name in required}


def verify(root):
    data = load_data(root)
    checks = []

    def check(identifier, actual, expected, location):
        require(type(actual) is type(expected) and actual == expected,
                'Narrative mismatch ' + identifier + ': ' + repr(actual))
        checks.append({'claim': identifier, 'computed': actual,
                       'paper_expected': expected, 'location': location})

    router = data['router']
    unique(router, ('split', 'row'))
    labels = {'task1': 0, 'task2': 1, 'task3': 2, 'reject': 3}
    require(all(r['split'] in ('train', 'eval') and r['task'] in labels and
                r['label'] == labels[r['task']] for r in router), 'Router labels')
    for r in router:
        digest(r['query_hash'])
    loc = 'sections/02_methods.tex:111; sections/implementation_details.tex:6'
    for split, count in [('train', 2750), ('eval', 420)]:
        rows = [r for r in router if r['split'] == split]
        require(sorted(r['row'] for r in rows) == list(range(count)), 'Router row coverage')
        check('router.' + split + '.rows', len(rows), count, loc)
    train = {r['query_hash'] for r in router if r['split'] == 'train'}
    check('router.eval.overlap', sum(r['query_hash'] in train for r in router
                                   if r['split'] == 'eval'), 337, loc)
    for task, count, distinct in [('task3', 800, 4), ('reject', 350, 3)]:
        group = [r for r in router if r['split'] == 'train' and r['task'] == task]
        check('router.' + task + '.train_rows', len(group), count, loc)
        check('router.' + task + '.distinct_queries', len({r['query_hash'] for r in group}), distinct, loc)

    structured = data['structured_sources']
    unique(structured, ('example_id',))
    loc = 'sections/02_methods.tex:174'
    check('structured.rows', len(structured), 1200, loc)
    ids = {r['source_id'] for r in structured}
    check('structured.distinct_sources', len(ids), 200, loc)
    modes = {source: Counter(r['mode'] for r in structured if r['source_id'] == source) for source in ids}
    require(all(m == {'coordinates': 1, 'function': 2, 'qtl': 3} for m in modes.values()),
            'Structured format coverage per source')
    check('structured.requests_per_source', sorted(set(sum(m.values()) for m in modes.values())), [6], loc)

    matched = data['matched_identities']
    keys = unique(matched, ('task', 'example_id', 'configuration'))
    scored = records(root / 'evidence/matched/outputs.jsonl')
    require(keys == unique(scored, ('task', 'example_id', 'configuration')), 'Matched identity-to-score join')
    require(all(type(r['fallback_used']) is bool for r in matched), 'Invalid fallback flags')
    for r in matched:
        digest(r['answer_sha256'])
    check('matched.outcomes', len(matched), 594, 'sections/appendix.tex:36')
    for task, n, fallback in [('task2', 100, 100), ('task3', 98, 95)]:
        group = [r for r in matched if r['task'] == task and r['configuration'] == 'task_conditioned']
        check('matched.' + task + '.n', len(group), n, 'sections/appendix.tex:38')
        check('matched.' + task + '.fallback', sum(r['fallback_used'] for r in group), fallback,
              'sections/appendix.tex:38')
    lookup = {(r['task'], r['example_id'], r['configuration']): r for r in matched}
    pairs = [(r, lookup[('task2', r['example_id'], 'shared_pool_retained_selection')])
             for r in matched if r['task'] == 'task2' and r['configuration'] == 'task_conditioned']
    check('matched.task2.retained_selection_identical',
          sum(a['answer_sha256'] == b['answer_sha256'] for a, b in pairs), 100, 'sections/03_results.tex:46')

    synthetic = data['synthetic_flags']
    keys = unique(synthetic, ('case_id', 'arm'))
    hashes = read(root / 'evidence/historical/evidence_change_hashes.json')
    require(keys == unique(hashes, ('case_id', 'arm')), 'Synthetic identity-to-score join')
    by_key = {(r['case_id'], r['arm']): r for r in hashes}
    for r in synthetic:
        require(type(r['fallback_used']) is bool, 'Invalid synthetic fallback flag')
        h = by_key[(r['case_id'], r['arm'])]
        require(all(r[k] == h[k] for k in ('task', 'family_id', 'category')), 'Synthetic category join')
        digest(h['raw_answer_sha256'])
        digest(h['final_answer_sha256'])
    for task, family, arm in {(r['task'], r['family_id'], r['arm']) for r in synthetic}:
        group = [r for r in synthetic if (r['task'], r['family_id'], r['arm']) == (task, family, arm)]
        require(Counter(r['category'] for r in group) ==
                {'consistent': 1, 'conflict': 1, 'population_difference': 1, 'insufficient': 1},
                'Synthetic family condition coverage')
        require(len({by_key[(r['case_id'], r['arm'])]['final_answer_sha256'] for r in group}) > 1,
                'Four-condition output invariance differs from the report')
    loc = 'sections/evidence_change_diagnostic.tex:6'
    for task, fallback in [('task2', 24), ('task3', 3)]:
        group = [r for r in synthetic if r['task'] == task and r['arm'] == 'retained_answering']
        check('synthetic.' + task + '.fallback', sum(r['fallback_used'] for r in group), fallback, loc)
        for stage in ('raw', 'final'):
            families = {r['family_id'] for r in group}
            # The paper's invariance contrast uses three sufficient-evidence
            # conditions, not the fourth insufficient-evidence condition.
            invariant = sum(len({by_key[(r['case_id'], r['arm'])][stage + '_answer_sha256']
                                 for r in group if r['family_id'] == family and
                                 r['category'] in ('consistent', 'conflict', 'population_difference')}) == 1
                            for family in families)
            expected = 6 if stage == 'final' and task == 'task2' else 1 if stage == 'raw' and task == 'task2' else None
            if expected is not None:
                check('synthetic.' + task + '.' + stage + '_invariant_families', invariant, expected, loc)

    histories = data['question_histories']
    require(set(histories) == {'small', 'source_bound'}, 'History scope coverage')
    for scope, count, location in [('small', 3925, 'sections/new_question_diagnostic.tex:4'),
                                   ('source_bound', 5363, 'sections/prospective_evaluation.tex:6')]:
        for value in histories[scope]:
            digest(value)
        check(scope + '.history_rows', len(histories[scope]), count, location)
    queries = data['small_query_identities']
    unique(queries, ('query_id',))
    require({r['query_id'] for r in queries} == {r['query_id'] for r in read(root / 'evidence/new_question/bank.json')},
            'Small query bank join')
    for q in queries:
        digest(q['query_hash'])
    check('small.exact_history_matches', sum(q['query_hash'] in set(histories['small']) for q in queries),
          0, 'sections/new_question_diagnostic.tex:4')

    screen = data['source_screen']
    unique(screen, ('pmid',))
    require(all(type(r['eligible']) is bool and r['pmid'].isdigit() for r in screen), 'Source screen types')
    check('source_bound.eligible_sources', sum(r['eligible'] for r in screen), 362,
          'sections/prospective_evaluation.tex:8')
    corpora = data['corpora']
    unique(corpora, ('scope', 'task'))
    require(len(corpora) == 9, 'Missing corpus scope')
    by_corpus = {(r['scope'], r['task']): r for r in corpora}
    for r in corpora:
        digest(r['file_sha256'])
        require(len(r['document_ids']) == len(r['row_hashes']), 'Corpus projection lengths')
        for value in r['document_ids'] + r['row_hashes']:
            digest(value)
    for scope, counts, location in [
            ('small', [179, 411, 437], 'sections/new_question_diagnostic.tex:6'),
            ('source_bound', [179, 1287, 59825], 'sections/prospective_evaluation.tex:8')]:
        for task, count in zip(('task1', 'task2', 'task3'), counts):
            check(scope + '.' + task + '.corpus_rows', len(by_corpus[(scope, task)]['row_hashes']), count, location)
    before = set(by_corpus[('small_before_extension', 'task2')]['document_ids'])
    after = set(by_corpus[('small', 'task2')]['document_ids'])
    require(before <= after, 'Extension unexpectedly removed source IDs')
    check('small.task2.added_sources', len(after - before), 76, 'sections/new_question_diagnostic.tex:6')

    citations = data['citation_review']
    unique(citations, ('answer_id',))
    unique(citations, ('question_id', 'system'))
    require(all(r['scientific_support_status'] == 'not_assessed' for r in citations),
            'Do not interpret citation audit as scientific ground truth')
    for r in citations:
        digest(r['raw_answer_sha256'])
    loc = 'sections/implementation_details.tex:100'
    check('citation_review.answers', len(citations), 650, loc)
    check('citation_review.questions', len({r['question_id'] for r in citations}), 130, loc)
    check('citation_review.systems_per_question', sorted(set(Counter(r['question_id'] for r in citations).values())), [5], loc)
    require(Counter(r['task'] for r in citations) == {'task2': 300, 'task3': 350}, 'Citation review task denominators')

    external = data['external_coverage']
    unique(external, ('system', 'task', 'question_hash'))
    providers = ('openai', 'anthropic', 'google', 'deepseek')
    foreign = [r for r in external if r['system'] in providers]
    local = [r for r in external if r['system'] not in providers]
    for r in external:
        digest(r['question_hash'])
        digest(r['answer_sha256'])
        for name in ('system_prompt_hash', 'user_prompt_hash'):
            if r[name] is not None:
                digest(r[name])
        require(type(r['exact_prompt_present']) is bool and r['exact_prompt_present'] ==
                (r['system_prompt_hash'] is not None and r['user_prompt_hash'] is not None), 'Prompt-presence flags')
    loc = 'sections/implementation_details.tex:102; sections/02_methods.tex:178'
    check('external_comparison.external_answers', len(foreign), 760, loc)
    check('external_comparison.local_synthesis_answers', len(local), 130, loc)
    for provider in providers:
        for task, count in [('task1', 60), ('task2', 60), ('task3', 70)]:
            check('external_comparison.' + provider + '.' + task + '.n',
                  sum(r['system'] == provider and r['task'] == task for r in foreign), count, loc)
    check('external_comparison.exact_prompts', sum(r['exact_prompt_present'] for r in foreign), 362, loc)
    check('external_comparison.missing_prompts', sum(not r['exact_prompt_present'] for r in foreign), 398, loc)
    require(len({r['claim'] for r in checks}) == len(checks), 'Duplicate narrative assertions')
    return {'passed': True, 'count': len(checks), 'assertions': checks,
            'scope': 'Record counts, identity joins and configuration flags; not raw-text metric evaluation.',
            'raw_text_rescoring': False, 'fresh_model_execution': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(ROOT)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'RESULTS.json').write_text(json.dumps(result, indent=2) + chr(10),
                                        encoding='utf-8', newline=chr(10))
    print(json.dumps({'passed': True, 'narrative_assertions': result['count']}))


if __name__ == '__main__':
    main()
