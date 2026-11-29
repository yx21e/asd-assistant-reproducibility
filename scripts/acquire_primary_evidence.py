"""Acquire abstracts locally and accept only exact retained context hashes.

No article full text is downloaded. Retrieved abstracts are never committed by
this tool. Source terms remain applicable; retrieval is not redistribution
permission. Missing and changed sources remain missing, never substituted.
"""
import argparse
import gzip
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from replay_paper_inputs import require


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def hash_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def candidates(article):
    title = article.find('./MedlineCitation/Article/ArticleTitle')
    abstracts = article.findall('./MedlineCitation/Article/Abstract/AbstractText')
    if title is None or not abstracts:
        return set()
    def norm(text):
        return re.sub(r'\s+', ' ', text).strip()
    titles = {norm(separator.join(title.itertext())) for separator in ('', ' ')}
    bodies = set()
    for separator in ('', ' '):
        pieces = [norm(separator.join(part.itertext())) for part in abstracts]
        for delimiter in (' ', '\n'):
            bodies.add(norm(delimiter.join(pieces)))
            bodies.add(norm(delimiter.join((part.get('Label') + ': ' if part.get('Label') else '') + text
                                          for part, text in zip(abstracts, pieces))))
    author_keywords = [norm(''.join(n.itertext())) for n in article.findall('./MedlineCitation/KeywordList/Keyword')]
    mesh = [norm(''.join(n.itertext())) for n in article.findall('./MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName')]
    publication_types = [norm(''.join(n.itertext())) for n in article.findall('./MedlineCitation/Article/PublicationTypeList/PublicationType')]
    keyword_variants = {'; '.join(author_keywords + mesh), '; '.join(author_keywords), '; '.join(mesh),
                        ', '.join((author_keywords + mesh)[:20]), ''}
    suffixes = set()
    for title_text in titles:
        for abstract in bodies:
            base = title_text + '. Abstract: ' + abstract
            suffixes.add(base)
            for keywords in keyword_variants:
                annotated = base + '. Keywords: ' + keywords + '.'
                for include_author in (False, True):
                    for include_mesh in (False, True):
                        extended = annotated
                        if include_author and author_keywords:
                            extended += ' Author keywords: ' + '; '.join(author_keywords) + '.'
                        if include_mesh and mesh:
                            extended += ' MeSH terms: ' + '; '.join(mesh) + '.'
                        suffixes.add(extended)
                        if publication_types:
                            suffixes.add(extended + ' Publication types: ' + '; '.join(publication_types) + '.')
    return suffixes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-network', action='store_true')
    parser.add_argument('--additional-contexts', type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), 'Use a new output directory')
    index = load(args.inputs / 'evidence_index.json.gz')
    expected = {r['context_sha256']: r for r in index}
    contexts = {r['context_sha256']: r for r in load(args.inputs / 'contexts.json.gz')}
    if args.additional_contexts:
        for r in load(args.additional_contexts):
            require(hash_text(r['text']) == r['context_sha256'], 'Invalid supplied context hash')
            require(r['context_sha256'] in expected, 'Unexpected supplied context')
            contexts[r['context_sha256']] = r
    for r in contexts.values():
        require(hash_text(r['text']) == r['context_sha256'], 'Context integrity failure')
    args.out.mkdir(parents=True)
    cache = args.out / 'download_cache'
    cache.mkdir()
    missing = [r for key, r in expected.items() if key not in contexts and r['acquisition_recipe'] == 'pubmed_title_abstract']
    pmids = sorted({r['primary_pmid'] for r in missing})
    requests = []
    if args.allow_network:
        for offset in range(0, len(pmids), 100):
            batch = pmids[offset:offset+100]
            url = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?' + urllib.parse.urlencode(
                {'db': 'pubmed', 'id': ','.join(batch), 'retmode': 'xml', 'tool': 'ASDAssistantEvidenceReplay'})
            request = urllib.request.Request(url, headers={'User-Agent': 'ASD-Assistant-evidence-replay/1.0'})
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = response.read()
            (cache / (str(offset) + '.xml')).write_bytes(raw)
            requests.append({'url': url, 'sha256': hashlib.sha256(raw).hexdigest()})
            for article in ET.fromstring(raw).findall('PubmedArticle'):
                pmid = article.findtext('./MedlineCitation/PMID')
                for suffix in candidates(article):
                    text = '{PMID: ' + pmid + '} Title: ' + suffix
                    identifier = hash_text(text)
                    if identifier in expected and expected[identifier].get('primary_pmid') == pmid:
                        contexts[identifier] = {'context_sha256': identifier, 'text': text,
                                                'local_acquisition_only': True, 'pmid': pmid}
            time.sleep(.4)
    for name in ('answers.json.gz', 'queries.json.gz'):
        (args.out / name).write_bytes((args.inputs / name).read_bytes())
    if (args.inputs / 'query_recipes.json.gz').exists():
        (args.out / 'query_recipes.json.gz').write_bytes((args.inputs / 'query_recipes.json.gz').read_bytes())
    (args.out / 'contexts.json.gz').write_bytes(gzip.compress(json.dumps(list(contexts.values()),
        ensure_ascii=False, separators=(',', ':')).encode('utf-8'), mtime=0))
    report = {'context_count': len(contexts), 'expected_contexts': len(expected),
              'missing_contexts': [r for key, r in expected.items() if key not in contexts],
              'all_evidence_exact': set(contexts) == set(expected), 'requests': requests,
              'evidence_missing_or_changed_is_not_replaced': True,
              'answer_availability': 'Held quoted spans use source-offset recipes and are reconstructed by the scorer only when exact contexts are available.'}
    (args.out / 'ACQUISITION.json').write_text(json.dumps(report, indent=2) + chr(10), encoding='utf-8', newline=chr(10))
    print(json.dumps({'exact_contexts': len(contexts), 'expected': len(expected), 'complete': report['all_evidence_exact']}))


if __name__ == '__main__':
    main()
