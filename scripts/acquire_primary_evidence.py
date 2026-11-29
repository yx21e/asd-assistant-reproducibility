"""Acquire evidence locally and accept only exact retained context hashes.

PubMed records and, for an explicitly identified context, PMC article XML are
downloaded locally. Downloaded source files are not distributed by this tool.
Source terms remain applicable; retrieval is not redistribution permission.
Missing and changed sources remain missing, never substituted.
"""
import argparse
import gzip
import hashlib
import itertools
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


def pmc_abstracts(raw, pmid):
    root = ET.fromstring(raw)
    article = root if root.tag == 'article' else root.find('article')
    if article is None:
        return set()
    identifiers = [n.text for n in article.findall('./front/article-meta/article-id')
                   if n.get('pub-id-type') == 'pmid']
    require(pmid in identifiers, 'PMC article PMID mismatch')
    result = set()
    for abstract in article.findall('./front/article-meta/abstract'):
        for separator in ('', ' '):
            parts = [separator.join(n.itertext()) for n in abstract.findall('.//p')]
            result.add(re.sub(r'\s+', ' ', ' '.join(parts)).strip())
    return result - {''}


def candidates(article):
    title = article.find('./MedlineCitation/Article/ArticleTitle')
    abstracts = article.findall('./MedlineCitation/Article/Abstract/AbstractText')
    if title is None:
        return set()
    def norm(text):
        return re.sub(r'\s+', ' ', text).strip()
    titles = {norm(separator.join(title.itertext())) for separator in ('', ' ')}
    # Exact replay also supports direct-node text used by source renderers.
    # The expected SHA256, not semantic similarity, determines acceptance.
    titles.add(norm(title.text or ''))
    bodies = set()
    for parts in (abstracts, article.findall('.//AbstractText')):
        for separator in ('', ' '):
            pieces = [norm(separator.join(part.itertext())) for part in parts]
            for delimiter in (' ', '\n'):
                bodies.add(norm(delimiter.join(pieces)))
                bodies.add(norm(delimiter.join((part.get('Label') + ': ' if part.get('Label') else '') + text
                                              for part, text in zip(parts, pieces))))
    author_keywords = [norm(''.join(n.itertext())) for n in article.findall('./MedlineCitation/KeywordList/Keyword')]
    mesh = [norm(''.join(n.itertext())) for n in article.findall('./MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName')]
    publication_types = [norm(''.join(n.itertext())) for n in article.findall('./MedlineCitation/Article/PublicationTypeList/PublicationType')]
    # PubMed may append indexing classifications after the evidence collection.
    # Only a byte-identical retained context can select a classification subset.
    type_variants = {'; '.join(publication_types)}
    if len(publication_types) <= 8:
        type_variants.update('; '.join(items) for size in range(1, len(publication_types) + 1)
                             for items in itertools.combinations(publication_types, size))
    keyword_variants = {'; '.join(author_keywords + mesh), '; '.join(author_keywords), '; '.join(mesh),
                        ', '.join((author_keywords + mesh)[:20]), ''}
    for words in (author_keywords + mesh, author_keywords, mesh):
        keyword_variants.add('; '.join(dict.fromkeys(words)))
        seen, deduplicated = set(), []
        for word in words:
            if word.casefold() not in seen:
                seen.add(word.casefold())
                deduplicated.append(word)
        keyword_variants.add('; '.join(deduplicated))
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
                        for types in type_variants:
                            if types:
                                suffixes.add(extended + ' Publication types: ' + types + '.')
    return suffixes


def preprint_with_pmc_keywords(record, versions_raw, pmc_raw):
    """Render an explicitly versioned preprint with its linked keyword metadata."""
    data = json.loads(versions_raw)
    matches = [r for r in data.get('collection', [])
               if r.get('doi') == record['source_doi'] and str(r.get('version')) == str(record['source_version'])]
    require(len(matches) == 1, 'Missing or ambiguous preprint version')
    root = ET.fromstring(pmc_raw)
    article = root if root.tag == 'article' else root.find('article')
    require(article is not None, 'Missing linked PMC article')
    identifiers = article.findall('./front/article-meta/article-id')
    require(record['primary_pmid'] in [n.text for n in identifiers if n.get('pub-id-type') == 'pmid'],
            'Preprint PMID linkage mismatch')
    require(record['source_doi'] in [n.text for n in identifiers if n.get('pub-id-type') == 'doi'],
            'Preprint DOI linkage mismatch')
    keywords = [''.join(n.itertext()) for n in article.findall('./front/article-meta/kwd-group/kwd')]
    require(keywords and all(isinstance(matches[0].get(k), str) for k in ('title', 'abstract')),
            'Missing preprint text or keyword metadata')
    return ('{PMID: ' + record['primary_pmid'] + '} Title: ' + matches[0]['title'] +
            '. Abstract: ' + matches[0]['abstract'] + ' Keywords: ' + ', '.join(keywords) + '.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-network', action='store_true')
    parser.add_argument('--additional-contexts', type=Path)
    parser.add_argument('--xml-cache', type=Path, help='Reuse locally acquired PubMed XML; exact hashes are still required')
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
    prefixes = {}
    articles = {}
    for row in expected.values():
        if row.get('primary_pmid'):
            pmid = row['primary_pmid']
            prefix = row.get('context_prefix', '{PMID: ' + pmid + '} ')
            require(prefix.startswith('{PMID: ' + pmid + '}'), 'Context prefix PMID mismatch')
            prefixes.setdefault(pmid, set()).add(prefix)

    def consume(raw):
        for article in ET.fromstring(raw).findall('PubmedArticle'):
            pmid = article.findtext('./MedlineCitation/PMID')
            if pmid not in prefixes:
                continue
            articles[pmid] = article
            suffixes = candidates(article)
            for row in expected.values():
                if row.get('primary_pmid') == pmid and row.get('metadata_suffix'):
                    metadata = row['metadata_suffix']
                    require(metadata.startswith('. Keywords: ') and 'Abstract:' not in metadata,
                            'Invalid frozen indexing metadata')
                    suffixes.update(s.split('. Keywords: ', 1)[0] + metadata
                                    for s in tuple(suffixes) if '. Keywords: ' in s)
            for suffix in suffixes:
                for prefix in prefixes[pmid]:
                    text = prefix + 'Title: ' + suffix
                    identifier = hash_text(text)
                    if identifier in expected and expected[identifier].get('primary_pmid') == pmid:
                        contexts[identifier] = {'context_sha256': identifier, 'text': text,
                                                'local_acquisition_only': True, 'pmid': pmid}

    if args.xml_cache:
        for path in sorted(args.xml_cache.glob('*.xml')):
            raw = path.read_bytes()
            consume(raw)
            requests.append({'cached_file': path.name, 'sha256': hashlib.sha256(raw).hexdigest()})
    missing = [r for key, r in expected.items() if key not in contexts and r['acquisition_recipe'] == 'pubmed_title_abstract']
    pmids = sorted({r['primary_pmid'] for r in missing})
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
            consume(raw)
            time.sleep(.4)
    for identifier, row in expected.items():
        if identifier in contexts or not row.get('pmc_abstract_id'):
            continue
        pmcid, pmid = row['pmc_abstract_id'], row['primary_pmid']
        require(re.fullmatch(r'PMC\d+', pmcid) is not None, 'Invalid PMC identifier')
        raw = None
        cached = args.xml_cache / (pmcid + '.xml') if args.xml_cache else None
        if cached and cached.exists():
            raw = cached.read_bytes()
            requests.append({'cached_file': cached.name, 'sha256': hashlib.sha256(raw).hexdigest()})
        elif args.allow_network:
            url = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=' + pmcid[3:]
            request = urllib.request.Request(url, headers={'User-Agent': 'ASD-Assistant-evidence-replay/1.0'})
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = response.read()
            (cache / (pmcid + '.xml')).write_bytes(raw)
            requests.append({'url': url, 'sha256': hashlib.sha256(raw).hexdigest()})
            time.sleep(.4)
        if raw is None or pmid not in articles:
            continue
        title_node = articles[pmid].find('./MedlineCitation/Article/ArticleTitle')
        require(title_node is not None, 'Missing source title')
        titles = {re.sub(r'\s+', ' ', ''.join(title_node.itertext())).strip(),
                  re.sub(r'\s+', ' ', title_node.text or '').strip()}
        for body in pmc_abstracts(raw, pmid):
            for title in titles:
                text = (row.get('context_prefix', '{PMID: ' + pmid + '} ') + 'Title: ' + title +
                        '. Abstract: ' + body + row['metadata_suffix'])
                if hash_text(text) == identifier:
                    contexts[identifier] = {'context_sha256': identifier, 'text': text,
                                            'local_acquisition_only': True, 'pmid': pmid, 'pmcid': pmcid}
    for identifier, row in expected.items():
        if identifier in contexts or row['acquisition_recipe'] != 'medrxiv_pmc_title_abstract':
            continue
        doi, pmcid = row['source_doi'], row['pmcid']
        require(re.fullmatch(r'10\.[0-9]{4,9}/[A-Za-z0-9._/-]+', doi) is not None, 'Invalid source DOI')
        require(re.fullmatch(r'PMC[0-9]+', pmcid) is not None, 'Invalid linked PMC identifier')
        downloads = [
            ('medrxiv_' + hashlib.sha256(doi.encode()).hexdigest()[:16] + '.json',
             'https://api.medrxiv.org/details/medrxiv/' + urllib.parse.quote(doi, safe='/')),
            (pmcid + '.xml', 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=' + pmcid[3:])]
        payloads = []
        for filename, url in downloads:
            cached = args.xml_cache / filename if args.xml_cache else None
            if cached and cached.is_file():
                raw = cached.read_bytes()
                requests.append({'cached_file': filename, 'sha256': hashlib.sha256(raw).hexdigest()})
            elif args.allow_network:
                request = urllib.request.Request(url, headers={'User-Agent': 'ASD-Assistant-evidence-replay/1.0'})
                with urllib.request.urlopen(request, timeout=90) as response:
                    raw = response.read()
                (cache / filename).write_bytes(raw)
                requests.append({'url': url, 'sha256': hashlib.sha256(raw).hexdigest()})
                time.sleep(.4)
            else:
                payloads = []
                break
            payloads.append(raw)
        if len(payloads) == 2:
            text = preprint_with_pmc_keywords(row, *payloads)
            if hash_text(text) == identifier:
                contexts[identifier] = {'context_sha256': identifier, 'text': text,
                                        'local_acquisition_only': True, 'pmid': row['primary_pmid'],
                                        'source_doi': doi, 'source_version': row['source_version']}
    for name in ('answers.json.gz', 'queries.json.gz'):
        (args.out / name).write_bytes((args.inputs / name).read_bytes())
    for optional in ('query_recipes.json.gz', 'context_recipes.json.gz', 'bibliography.json.gz'):
        if (args.inputs / optional).exists():
            (args.out / optional).write_bytes((args.inputs / optional).read_bytes())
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
