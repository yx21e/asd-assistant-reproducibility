"""Artificial source fixtures test exact reconstruction, never study outcomes."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from acquire_primary_evidence import candidates, hash_text, pmc_abstracts

XML = b'''<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
<Article><ArticleTitle>Test <i>gene</i> study.</ArticleTitle><Abstract>
<AbstractText>First evidence.</AbstractText></Abstract><PublicationTypeList>
<PublicationType>Journal Article</PublicationType><PublicationType>Research Support</PublicationType>
</PublicationTypeList></Article><KeywordList><Keyword>Evidence</Keyword></KeywordList>
<MeshHeadingList><MeshHeading><DescriptorName>Evidence</DescriptorName></MeshHeading></MeshHeadingList>
<OtherAbstract><AbstractText>Second evidence.</AbstractText></OtherAbstract>
</MedlineCitation></PubmedArticle></PubmedArticleSet>'''

PMC = b'''<pmc-articleset><article><front><article-meta><article-id pub-id-type="pmid">123</article-id>
<abstract><sec><title>Background</title><p>First evidence.</p></sec>
<sec><title>Results</title><p>Second evidence.</p></sec></abstract>
</article-meta></front></article></pmc-articleset>'''


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.rendered = candidates(ET.fromstring(XML).find('PubmedArticle'))

    def test_inline_title_preserved(self):
        self.assertTrue(any(s.startswith('Test gene study.. Abstract:') for s in self.rendered))

    def test_direct_node_title_supported(self):
        self.assertTrue(any(s.startswith('Test. Abstract:') for s in self.rendered))

    def test_observed_absent_abstract_preserves_empty_body(self):
        article = ET.fromstring(XML).find('PubmedArticle')
        parent = article.find('./MedlineCitation/Article')
        parent.remove(parent.find('Abstract'))
        citation = article.find('MedlineCitation')
        citation.remove(citation.find('OtherAbstract'))
        rendered = candidates(article)
        self.assertIn('Test gene study.. Abstract: ',rendered)
        self.assertNotIn('Test gene study.. Abstract: Invented evidence.',rendered)

    def test_other_abstract_supported(self):
        self.assertTrue(any('Abstract: First evidence. Second evidence.' in s for s in self.rendered))

    def test_duplicate_keywords_supported(self):
        self.assertTrue(any('. Keywords: Evidence.' in s for s in self.rendered))

    def test_retained_type_subset_supported(self):
        self.assertTrue(any(s.endswith(' Publication types: Journal Article.') for s in self.rendered))

    def test_full_type_list_supported(self):
        self.assertTrue(any(s.endswith(' Publication types: Journal Article; Research Support.') for s in self.rendered))

    def test_pmc_paragraphs_exclude_section_headings(self):
        self.assertEqual(pmc_abstracts(PMC, '123'), {'First evidence. Second evidence.'})

    def test_pmc_identity_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            pmc_abstracts(PMC, '456')

    def run_fixture(self, text, prefix='{PMID: 123} ', metadata=None):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as temporary:
            folder = Path(temporary)
            inputs, cache, output = folder/'inputs', folder/'cache', folder/'output'
            inputs.mkdir(); cache.mkdir()
            (cache/'source.xml').write_bytes(XML)
            index = {'context_sha256': hash_text(text), 'primary_pmid': '123',
                     'acquisition_recipe': 'pubmed_title_abstract', 'context_prefix': prefix}
            if metadata:
                index['metadata_suffix'] = metadata
            for name, value in [('evidence_index',[index]),('contexts',[]),('answers',[]),('queries',{})]:
                (inputs/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(value).encode()))
            result = subprocess.run([sys.executable,'-B',str(ROOT/'scripts/acquire_primary_evidence.py'),
                '--inputs',str(inputs),'--out',str(output),'--xml-cache',str(cache)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads((output/'ACQUISITION.json').read_text())

    def test_generated_prefix_reconstructs_exactly(self):
        prefix = '{PMID: 123}{SupportRank: 4} '
        suffix = next(iter(self.rendered))
        self.assertTrue(self.run_fixture(prefix+'Title: '+suffix,prefix)['all_evidence_exact'])

    def test_similar_but_not_exact_source_stays_missing(self):
        report = self.run_fixture('{PMID: 123} Title: Invented study. Abstract: Wrong text.')
        self.assertFalse(report['all_evidence_exact'])
        self.assertEqual(report['context_count'], 0)

    def test_frozen_indexing_categories_are_not_source_prose(self):
        suffix = '. Keywords: Archived category. Publication types: Journal Article.'
        text = '{PMID: 123} Title: Test. Abstract: First evidence.' + suffix
        self.assertTrue(self.run_fixture(text,metadata=suffix)['all_evidence_exact'])


if __name__ == '__main__':
    unittest.main()
