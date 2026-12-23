"""Check current source bindings; optionally validate a local manuscript tree."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from replay_paper_inputs import read, require

ROOT = Path(__file__).resolve().parents[1]

def verify(binding, inventory, ledger, paper_root=None):
    require(binding['manuscript_round'] == inventory['manuscript_revision'], 'Manuscript revision mismatch')
    require(ledger['manuscript_revision'] == binding['manuscript_round'], 'Stale prose revision')
    expected_locations = set()
    for relative, source in binding['sources'].items():
        path = PurePosixPath(relative)
        require(not path.is_absolute() and '..' not in path.parts and '\\' not in relative
                and ':' not in relative and path.suffix == '.tex', 'Unsafe source path')
        require(re.fullmatch(r'[0-9a-f]{64}', source['sha256']) is not None, 'Invalid source hash')
        require(type(source['line_count']) is int and source['line_count'] >= 0, 'Invalid line count')
        for number, phash in source['candidate_lines'].items():
            require(number.isdecimal() and 0 < int(number) <= source['line_count'], 'Invalid candidate line')
            require(re.fullmatch(r'[0-9a-f]{64}', phash) is not None, 'Invalid paragraph hash')
            expected_locations.add((relative, int(number)))
    for item in inventory['items']:
        require(item['source'] in binding['sources'], 'Missing table/figure source binding')
        require(item['source_sha256'] == binding['sources'][item['source']]['sha256'], 'Stale table/figure source binding')
    locations = [(row['source'], row['line']) for row in ledger['paragraphs']]
    require(len(set(locations)) == len(locations), 'Duplicate paragraph location')
    require(set(locations) == expected_locations, 'Missing or extra paragraph location')
    for paragraph in ledger['paragraphs']:
        source = binding['sources'][paragraph['source']]
        require(paragraph['source_sha256'] == source['sha256'], 'Stale paragraph source binding')
        require(0 < paragraph['line'] <= source['line_count'], 'Stale paragraph line number')
        require(paragraph['paragraph_sha256'] == source['candidate_lines'][str(paragraph['line'])], 'Stale paragraph hash')
    checked = 0
    if paper_root is not None:
        for relative, item in binding['sources'].items():
            path = (paper_root / relative).resolve()
            require(path.is_relative_to(paper_root.resolve()) and path.is_file(), 'Missing or unsafe manuscript source')
            require(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], 'Manuscript source differs: ' + relative)
            lines = path.read_text(encoding='utf-8-sig').splitlines()
            require(len(lines) == item['line_count'], 'Local source line count differs')
            for number, phash in item['candidate_lines'].items():
                require(hashlib.sha256(lines[int(number)-1].encode('utf-8')).hexdigest() == phash, 'Local paragraph differs')
            checked += 1
    return {'passed': True, 'indexed_items': len(inventory['items']),
        'source_bindings': len(binding['sources']), 'paragraph_bindings': len(ledger['paragraphs']),
        'local_source_files_checked': checked, 'local_manuscript_checked': paper_root is not None,
        'scope': 'Identity and location checks; not a proof of all scientific claims.'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'Choose a new output directory')
    result = verify(read(ROOT / 'paper_results/source_bindings.json'),
        read(ROOT / 'paper_results/inventory.json'), read(ROOT / 'paper_results/prose_coverage.json'), args.paper_root)
    args.out.mkdir(parents=True)
    (args.out / 'RESULTS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
