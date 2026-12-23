"""Validate paper-location links against executed assertions; never infer completeness."""
import argparse
import json
from pathlib import Path

from replay_narrative_records import digest, unique
from replay_paper_inputs import read, require

ROOT = Path(__file__).resolve().parents[1]


def verify(ledger, reports):
    components = {item['component'] for item in ledger['assertion_registry'].values()}
    require(set(reports) == components and {'results', 'records', 'methods'} <= components, 'Missing assertion report')
    executed = {}
    for component, report in reports.items():
        require(report['passed'] is True and report['count'] == len(report['assertions']), 'Invalid assertion report')
        for check in report['assertions']:
            key = component + '/' + check['claim']
            require(key not in executed, 'Duplicate executed assertion')
            executed[key] = check
    require(set(executed) == set(ledger['assertion_registry']), 'Assertion ledger coverage differs from execution')
    for key, record in ledger['assertion_registry'].items():
        require(key == record['component'] + '/' + record['claim'], 'Malformed registry key')
    unique(ledger['paragraphs'], ('source', 'line'))
    for paragraph in ledger['paragraphs']:
        digest(paragraph['source_sha256'])
        digest(paragraph['paragraph_sha256'])
        require(paragraph['source'].startswith(('sections/', 'tables/')) and '..' not in Path(paragraph['source']).parts,
                'Invalid paper source path')
        require(type(paragraph['line']) is int and paragraph['line'] > 0, 'Invalid source line')
        require(len(set(paragraph['assertions'])) == len(paragraph['assertions']), 'Duplicate paragraph links')
        require(set(paragraph['assertions']) <= set(executed), 'Unexecuted paragraph assertion')
        require(paragraph['mapping_status'] == ('linked_assertions' if paragraph['assertions'] else 'unmapped_candidate'),
                'Invalid paragraph status')
        require(paragraph['exhaustive_statement_verification'] is False, 'Candidate linking is not exhaustive review')
    require(ledger['all_paper_numerical_prose_verified'] is False, 'Incomplete ledger cannot open full-prose gate')
    return {'passed': True, 'executed_assertions': len(executed),
            'candidate_paragraphs': len(ledger['paragraphs']),
            'linked_paragraphs': sum(bool(r['assertions']) for r in ledger['paragraphs']),
            'unmapped_candidates': [{'source': r['source'], 'line': r['line']} for r in ledger['paragraphs'] if not r['assertions']],
            'all_paper_numerical_prose_verified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('results', 'records', 'methods', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--experts', type=Path)
    args = parser.parse_args()
    reports = {name: read(getattr(args, name) / 'RESULTS.json') for name in ('results', 'records', 'methods')}
    if args.experts is not None:
        reports['experts'] = read(args.experts / 'RESULTS.json')
    result = verify(read(ROOT / 'paper_results/prose_coverage.json'), reports)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'RESULTS.json').write_text(json.dumps(result, indent=2) + chr(10), encoding='utf-8', newline=chr(10))
    print(json.dumps({k: v for k, v in result.items() if k != 'unmapped_candidates'}))


if __name__ == '__main__':
    main()
