from base64 import b64decode
from html.parser import HTMLParser
import json

import pytest

import meeting_deck as deck


SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0L10 10"/></svg>'
SLIDE = dict(tag='结果', title='真实模型 <第一张>', lead='输入 & 输出', image='04_architecture',
             alt='图表 "原图"', focus='保留默认', lines=['第一段 <em>文字</em>', '第二段'], foot='来源 <报告>')


class Markup(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.nodes = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.nodes.append((tag, dict(attrs)))


def prepare(root, slides):
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    (figures / '04_architecture.svg').write_bytes(SVG)
    (root / 'slides.json').write_text(json.dumps(slides, ensure_ascii=False), encoding='utf-8')


def test_offline_render_escapes_content_and_prints_every_section(tmp_path):
    prepare(tmp_path, [SLIDE, dict(SLIDE, title='第二张')])
    html = deck.render(tmp_path)
    nodes = Markup(html).nodes
    sections = [attrs for tag, attrs in nodes if tag == 'section']
    assert [attrs['id'] for attrs in sections] == ['1', '2']
    assert all(attrs['class'] == 'slide' and 'hidden' not in attrs for attrs in sections)
    assert [attrs['id'] for tag, attrs in nodes if tag == 'h1'] == ['title-1', 'title-2']
    images = [attrs for tag, attrs in nodes if tag == 'img' and 'src' in attrs]
    assert len(images) == 2 and images[0]['alt'] == SLIDE['alt']
    for attrs in images:
        prefix, data = attrs['src'].split(',', 1)
        assert prefix == 'data:image/svg+xml;base64'
        assert b64decode(data, validate=True) == SVG
    assert all('href' not in attrs and 'src' not in attrs for tag, attrs in nodes if tag != 'img')
    assert '真实模型 &lt;第一张&gt;' in html and '输入 &amp; 输出' in html
    assert '图表 &quot;原图&quot;' in html and '第一段 &lt;em&gt;文字&lt;/em&gt;' in html
    assert '来源 &lt;报告&gt;' in html
    assert '@page { size: 1600px 900px; margin:0 }' in html
    assert '.slide:last-child { break-after: auto; }' in html


@pytest.mark.parametrize('name', ['../04_architecture', '/tmp/04_architecture', 'https://example.org/a',
                                  '04_architecture.svg', 'sub\\figure', ''])
def test_rejects_non_basename_images(tmp_path, name):
    prepare(tmp_path, [dict(SLIDE, image=name)])
    with pytest.raises(ValueError, match='basename'):
        deck.render(tmp_path)


def test_schema_and_owned_output(tmp_path):
    out = tmp_path / 'meeting_slides.html'
    prepare(tmp_path, [dict(SLIDE, extra='unexpected')])
    with pytest.raises(ValueError, match='exactly'):
        deck.write_deck(tmp_path, out)
    assert not out.exists()
    prepare(tmp_path, [SLIDE])
    out.write_text('手写内容', encoding='utf-8')
    with pytest.raises(FileExistsError):
        deck.write_deck(tmp_path, out)
    assert out.read_text(encoding='utf-8') == '手写内容'
    out.unlink()
    deck.main(['--root', str(tmp_path), '--out', str(out)])
    first = out.read_bytes()
    deck.write_deck(tmp_path, out)
    assert out.read_bytes() == first
    prepare(tmp_path, [dict(SLIDE, title='修订')])
    deck.write_deck(tmp_path, out)
    assert '修订' in out.read_text(encoding='utf-8')
