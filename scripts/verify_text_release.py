"""Check public text integrity and declared availability without embedding calls."""
import gzip
import json
from pathlib import Path
import re

from replay_paper_inputs import read, records, require
from replay_narrative_records import unique
from rescore_primary_text import load_bundle

ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    directory = root / 'text_inputs/primary'
    expected = records(root / 'prospective_20261126/data/primary_scores.jsonl')
    usable, queries, contexts, missing = load_bundle(directory, expected)
    distribution = read(directory / 'DISTRIBUTION.json')
    def load(name):
        return json.loads(gzip.decompress((directory / (name + '.json.gz')).read_bytes()))
    answers, evidence = load('answers'), load('evidence_index')
    unique(evidence, ('context_sha256',))
    require({r['context_sha256'] for r in evidence} >= set(contexts), 'Undeclared public evidence')
    require(len(answers) == len(expected) == distribution['records'] == 1416, 'Public identity coverage')
    require(len(contexts) == distribution['published_contexts'], 'Public context count')
    require(len(evidence) == distribution['total_contexts'] == 651, 'Required context count')
    require(len(queries) == distribution['published_queries'], 'Public query count')
    require(len(usable) == distribution['complete_two_stage_records_without_acquisition'], 'Public availability count')
    for stage in ('raw', 'final'):
        require(sum(stage + '_answer' in r for r in answers) == distribution['published_' + stage + '_answers'],
                'Published answer-field count')
    for r in load('contexts'):
        if r.get('source_kind') in ('association_numeric_template', 'gene_numeric_template'):
            review = read(directory / 'INPUT_REVIEW_EXTENSION.json')
            approved = {item['context_sha256']: item for item in review['project_template_contexts']}
            require(r['context_sha256'] in approved and approved[r['context_sha256']]['source_kind'] == r['source_kind'],
                    'Unreviewed project template')
            require(r.get('third_party_prose_included') is False and r.get('omim_text_included') is False,
                    'Unreviewed source prose in project template')
            require(r['text'].endswith(('OMIM note: N/A.', 'OMIM function: N/A.')) and r.get('provenance'),
                    'Missing template provenance or nonempty OMIM field')
            continue
        require(bool(re.fullmatch(r'https?://creativecommons\.org/(?:licenses/by/(?:2\.0|2\.5|3\.0|4\.0)|publicdomain/zero/1\.0)/?', r['license_url'])),
                'Unapproved excerpt license')
        require(all(r.get(k) for k in ('title', 'article_url', 'source_xml_sha256', 'license_checked_utc')), 'Missing attribution')
    proof = read(directory / 'LOCAL_RESCORING.json')
    require(proof['primary_text_rescoring_complete'] and proof['rescored_records'] == 1416 and
            proof['metric_comparisons'] == 11328 and not proof['mismatches'], 'Invalid local text replay proof')
    require(max(proof['max_abs_difference'].values()) <= proof['tolerance'] == 1e-6, 'Text replay tolerance')
    return {'passed': True, 'public_ready_records': len(usable), 'public_incomplete_records': len(missing),
            'public_contexts': len(contexts), 'required_contexts': len(evidence),
            'text_rescoring_executed_here': False, 'local_complete_replay_evidence_verified': True}


if __name__ == '__main__':
    print(json.dumps(verify(ROOT), indent=2))
