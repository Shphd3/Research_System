"""Deterministic document-domain and prefix-register labels for the frozen panel."""

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import zstandard

from cluster_config import N_POS, PANEL


HOST_SUFFIXES = (
    ('Reference', ('wikipedia.org', 'wiktionary.org', 'britannica.com', 'encyclopedia.com', 'merriam-webster.com')),
    ('Community / Q&A', ('reddit.com', 'stackoverflow.com', 'stackexchange.com', 'superuser.com', 'quora.com')),
    ('Science / education', ('arxiv.org', 'nature.com', 'sciencedirect.com', 'springer.com', 'jstor.org', 'wiley.com')),
    ('Health', ('nih.gov', 'cdc.gov', 'who.int', 'mayoclinic.org', 'webmd.com', 'medlineplus.gov', 'healthline.com')),
    ('Software / technology', ('github.com', 'gitlab.com', 'readthedocs.io', 'developer.mozilla.org',
                               'docs.python.org', 'pypi.org', 'npmjs.com', 'developer.apple.com', 'learn.microsoft.com')),
    ('News / media', ('reuters.com', 'apnews.com', 'bbc.com', 'bbc.co.uk', 'nytimes.com', 'cnn.com',
                      'theguardian.com', 'washingtonpost.com', 'npr.org', 'forbes.com')),
    ('Shopping / products', ('amazon.com', 'ebay.com', 'etsy.com', 'walmart.com', 'target.com', 'shopify.com')),
    ('Sports', ('espn.com', 'nfl.com', 'nba.com', 'mlb.com', 'fifa.com', 'bleacherreport.com', 'nhl.com')),
)

PATH_RULES = (
    ('Community / Q&A', re.compile(r'/\b(?:forum|forums|threads|questions|discussion|discussions|showthread\.php)\b', re.I)),
    ('Shopping / products', re.compile(r'/\b(?:product|products|shop|catalog|checkout|shopping-cart)\b', re.I)),
    ('Science / education', re.compile(r'/\b(?:publications|academic-catalog|journal-articles|research-papers|syllabus)\b', re.I)),
    ('Software / technology', re.compile(r'/\b(?:api-reference|developer-guide|sdk|documentation|changelog|release-notes)\b', re.I)),
    ('News / media', re.compile(r'/\b(?:news|press-releases|breaking-news)\b', re.I)),
    ('Sports', re.compile(r'/\b(?:sports|football|basketball|baseball|hockey|soccer)\b', re.I)),
    ('Health', re.compile(r'/\b(?:medical-conditions|drug-information|patient-care|health-topics|symptoms)\b', re.I)),
)

TEXT_RULES = (
    ('Shopping / products', r'add to (?:cart|basket)|in stock|out of stock|free shipping|product description|customer reviews|sale price|shopping cart|\bsku\b'),
    ('Software / technology', r'api reference|source code|github|command line|installation instructions|release notes|(?:npm|pip) install|software developer|stack trace'),
    ('Science / education', r'\babstract\b|\bdoi\b|\bsyllabus\b|peer.reviewed|\blearning objectives\b|research article|credit hours|scientific journal|\bjournal of\b'),
    ('Health', r'clinical trial|side effects|health care provider|diagnosis|medical advice|patient care|treatment options|prescription medication|\bsymptoms\b'),
    ('Sports', r'playoffs|regular season|world cup|final score|game recap|season opener|head coach|starting lineup|touchdown|foul shots'),
    ('News / media', r'press release|associated press|staff writer|breaking news|news release|\breuters\b|according to officials'),
    ('Community / Q&A', r'reply to this thread|view topic|originally posted|last edited by|join date|forum posts|questions and answers|post a reply'),
)
TEXT_RULES = tuple((name, re.compile(pattern, re.I)) for name, pattern in TEXT_RULES)
CODE = re.compile(r'```|</?[A-Za-z]+[\w-]*(?:\s[^>]*|/?)>|^\s*(?:def|class|function|const|import)\s+\w+|=>|==|\*/', re.M)
LIST = re.compile(r'^\s*(?:[•*–-]|\d+[.)])\s+|[^\n]*\|[^\n]*\|', re.M)
NAV = re.compile(r'skip to (?:main )?content|sign in|log in|privacy policy|home page|site map|all rights reserved|shopping cart|main menu', re.I)
NUMERIC = re.compile(r'\b\d+(?:[.,:/-]\d+)*\b')


def document_domain(url, text):
    """Use recognized site, then unambiguous URL path, then repeated textual cues."""
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or '').rstrip('.').lower()
        path = unquote(parsed.path)
    except ValueError:
        host, path = '', ''
    for label, suffixes in HOST_SUFFIXES:
        if any(host == suffix or host.endswith('.' + suffix) for suffix in suffixes):
            return label, 'recognized_site', host
    if re.search(r'(?:\.gov|\.gov\.[a-z]{2})$', host):
        return 'Government / law', 'government_suffix', host
    if re.search(r'(?:\.edu|\.edu\.[a-z]{2}|\.ac\.[a-z]{2})$', host):
        return 'Science / education', 'academic_suffix', host
    by_path = [label for label, rule in PATH_RULES if rule.search(path)]
    if len(by_path) == 1:
        return by_path[0], 'url_path', host
    cues = [(len({cue.lower() for cue in rule.findall(text[:2500])}), label) for label, rule in TEXT_RULES]
    cues.sort(reverse=True)
    if cues[0][0] >= 2 and cues[0][0] > cues[1][0]:
        return cues[0][1], 'multiple_text_cues', host
    return 'General / unassigned', 'no_clear_signal', host


def prefix_register(prefix):
    """Coarse format of precisely the text prefix used for the measurement."""
    if CODE.search(prefix):
        return 'Code / markup'
    if len(NAV.findall(prefix)) >= 2:
        return 'Web navigation'
    if len(LIST.findall(prefix)) >= 2:
        return 'List / table'
    if len(NUMERIC.findall(prefix)) >= 4:
        return 'Number-rich'
    if prefix.count('\n') >= 5:
        return 'Line-structured'
    return 'General prose / other'


def load_metadata(split, docs, token_ids, tokenizer):
    """Load verified labels in the supplied order of official cache document IDs."""
    token_ids = np.asarray(token_ids)
    if token_ids.shape != (len(docs), N_POS + 1):
        raise ValueError(f'Expected token_ids shape {(len(docs), N_POS + 1)}, got {token_ids.shape}')
    with (PANEL / 'documents.csv').open(newline='') as stream:
        index = {int(row['doc']): row for row in csv.DictReader(stream) if row['split'] == split}
    sources = json.loads((PANEL / 'panel.json').read_text())['sources']
    by_source = [{} for _ in sources]
    for position, doc in enumerate(docs):
        row = index[int(doc)]
        by_source[int(row['source'])][int(row['raw_line'])] = position, row
    results = [None] * len(docs)
    old_truncation = tokenizer.truncation
    tokenizer.enable_truncation(max_length=N_POS + 1)
    try:
        for source, wanted in zip(sources, by_source):
            if not wanted:
                continue
            limit = max(wanted)
            batch = []

            def flush():
                texts = [record['text'] for _, _, record in batch]
                encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
                for (position, row, record), encoding in zip(batch, encoded):
                    text = record['text']
                    found_sha = hashlib.sha256(text.encode()).hexdigest()
                    prefix_sha = hashlib.sha256(np.asarray(encoding.ids[:N_POS], dtype='<i4').tobytes()).hexdigest()
                    if (found_sha != row['text_sha256'] or prefix_sha != row['qwen35_sha256']
                            or not np.array_equal(encoding.ids, token_ids[position])):
                        raise ValueError(f'Original text or tokenizer mismatch at doc {row["doc"]}')
                    prefix = text[:encoding.offsets[N_POS - 1][1]]
                    url = record.get('url') or (record.get('metadata') or {}).get('WARC-Target-URI') or ''
                    domain, evidence, site = document_domain(url, text)
                    results[position] = dict(doc=int(row['doc']), source=int(row['source']),
                                             raw_line=int(row['raw_line']), site=site, domain=domain,
                                             domain_evidence=evidence, register=prefix_register(prefix))
                batch.clear()

            with Path(source).open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw) as decoded:
                for line, payload in enumerate(io.BufferedReader(decoded)):
                    if line in wanted:
                        position, row = wanted[line]
                        batch.append((position, row, json.loads(payload)))
                        if len(batch) == 256:
                            flush()
                    if line == limit:
                        break
                flush()
    finally:
        if old_truncation is None:
            tokenizer.no_truncation()
        else:
            tokenizer.enable_truncation(**old_truncation)
    if any(row is None for row in results):
        raise ValueError('Original document scan did not resolve all requested rows')
    return results
