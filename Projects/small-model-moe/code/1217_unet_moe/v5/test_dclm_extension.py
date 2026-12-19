import importlib.util
import json
from pathlib import Path
import sys

import pytest

from test_dclm_extra import block, extra


@pytest.fixture
def extension(extra, monkeypatch):
    monkeypatch.setitem(sys.modules, 'dclm_extra', extra)
    script = Path(__file__).with_name('dclm_extension.py')
    spec = importlib.util.spec_from_file_location('dclm_extension', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ranges_preserve_previous_and_hold_out_two_blocks(extension):
    ranges = dict(previous=dict(start=0, stop=303_970), e2e_train=dict(start=303_970, stop=566_114),
                  e2e_dev=dict(start=566_114, stop=582_498), e2e_test=dict(start=582_498, stop=648_034))
    extension.verify_ranges(ranges)
    with pytest.raises(AssertionError, match='e2e_dev'):
        extension.verify_ranges(dict(ranges, e2e_dev=dict(start=566_113, stop=582_498)))
    with pytest.raises(AssertionError):
        extension.verify_ranges({key: ranges[key] for key in reversed(ranges)})
    assert [n for _, numbers, _, _ in extension.BLOCKS for n in numbers] == list(range(6, 16))


def test_exclusions_record_text_and_url_independently(extension, monkeypatch):
    old, held, unused, fresh = map(Path, ('train-0', 'val-0', 'train-5', 'train-6'))
    first, second, third = 'a' * 650, 'b' * 650, 'c' * 650
    raw = {
        old: [dict(text=first, url='first'), dict(text=second, url='first')],
        held: [dict(text=first, url='held')],
        unused: [],
        fresh: [dict(text=third, url='held')],
    }

    def lines(path):
        yield from (json.dumps(row).encode() for row in raw[path])

    text = extension.data_text
    monkeypatch.setattr(text, 'lines', lines, raising=False)
    seen, urls = set(), set()
    extension.scan_old_exclusions((old, held, unused), seen, urls)
    assert seen == {text.digest(first.encode()), text.digest(second.encode())}
    assert urls == {text.digest(b'first'), text.digest(b'held')}

    old_rows, old_index = block(extension.extra, [1], [0], [0])
    held_rows, held_index = block(extension.extra, [2], [0], [0])
    new_rows, new_index = block(extension.extra, [1], [6], [0])
    texts, tokens, identities = set(), set(), set()
    extension.extra.verify_rows(old_rows, old_index, {0: old}, texts, tokens, identities)
    extension.extra.verify_rows(held_rows, held_index, {0: held}, texts, tokens, identities)
    assert identities == {(old, 0), (held, 0)}
    new_index['text'] = text.digest(third.encode())
    with pytest.raises(AssertionError, match='duplicate tokens'):
        extension.extra.verify_rows(new_rows, new_index, {6: fresh}, texts, tokens, identities)
    with pytest.raises(AssertionError, match='duplicate URL'):
        extension.extra.verify_urls(new_index, {6: fresh}, urls)


def test_previous_asset_requires_pinned_digest_path_and_metadata(extension, monkeypatch, tmp_path):
    monkeypatch.setattr(extension.u, 'ROOT', tmp_path, raising=False)
    path = tmp_path / 'inputs/dclm_extra/manifest.json'
    asset = dict(id=extension.PREVIOUS_ID, identity=dict(manifest=str(path), sha256=extension.PREVIOUS_SHA))
    manifest = dict(id=extension.PREVIOUS_ID, kind='natural', train=303_970, vocab=8192, span=256)
    calls = []

    def read_sealed(record):
        calls.append(record)
        return path, manifest

    monkeypatch.setattr(extension.extra, 'read_sealed', read_sealed)
    with pytest.raises(AssertionError, match='manifest digest'):
        extension.read_previous(dict(asset, identity=dict(asset['identity'], sha256='0' * 64)))
    with pytest.raises(AssertionError, match='manifest path'):
        extension.read_previous(dict(asset, identity=dict(asset['identity'], manifest=str(tmp_path / 'manifest.json'))))
    assert not calls
    assert extension.read_previous(asset) == (path, manifest)
    manifest['train'] -= 1
    with pytest.raises(AssertionError):
        extension.read_previous(asset)


def test_catalog_comparison_ignores_unreferenced_changes(extension):
    old = dict(id=extension.PREVIOUS_ID, identity=dict(sha256=extension.PREVIOUS_SHA))
    raw = dict(id=extension.extra.RAW_ID, locations=[])
    before = extension.referenced_assets([old, raw, dict(id='unrelated', version=1)])
    assert extension.referenced_assets([dict(id='unrelated', version=2), raw, old]) == before
    assert extension.referenced_assets([dict(old, identity=dict(sha256='changed')), raw]) != before


@pytest.mark.parametrize('argv', [[], ['dclm_extra'], ['dclm_e2e', 'extra']])
def test_cli_accepts_only_extension_name(extension, monkeypatch, argv):
    monkeypatch.setattr(extension, 'prepare', lambda: pytest.fail('invalid CLI started preparation'))
    with pytest.raises(SystemExit) as error:
        extension.main(argv)
    assert error.value.code == 2
