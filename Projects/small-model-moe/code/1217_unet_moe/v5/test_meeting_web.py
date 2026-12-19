from base64 import b64decode
from urllib.parse import unquote

from bs4 import BeautifulSoup
import pytest

import meeting_web


@pytest.fixture
def report(tmp_path):
    root = tmp_path / 'report'
    figures = root / 'figures'
    figures.mkdir(parents=True)
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>尾部知识</text></svg>'
    png = b'\x89PNG\r\n\x1a\nfixture'
    (figures / '路由.svg').write_text(svg, encoding='utf-8')
    (figures / 'raster.png').write_bytes(png)
    evidence = tmp_path / 'audit space' / '结果.csv'
    evidence.parent.mkdir()
    evidence.write_text('row\n1\n', encoding='utf-8')
    (root / 'talk.md').write_text(
        '# 组会口述\n\n'
        '规则：a \\< b，c \\> d，`x | y`；$p(x)$。\n\n'
        '```text\n证据\t原值\n```\n\n'
        '[全文](./README.md) [全文结果](README.md#结果) [口述](talk.md) [早期](brief.md)\n\n'
        '[证据](../audit%20space/结果.csv#row) '
        f'[绝对证据]({evidence.as_uri()}) '
        '[论文](https://example.org/paper) [禁止](javascript:alert%281%29)\n\n'
        '![路由图](figures/路由.svg)\n\n'
        '[![有链接的图](figures/raster.png)](https://example.org/figure)\n\n'
        '<script src="https://example.org/unsafe.js"></script>\n', encoding='utf-8')
    (root / 'README.md').write_text(
        '# 研究报告\n\n## 结果\n\n[再次结果](#结果-2)\n\n'
        '| 指标 | 条件 |\n| --- | --- |\n| NLL | $x < y$ |\n\n## 结果\n', encoding='utf-8')
    (root / 'brief.md').write_text('# 早期记录\n\n历史证据。\n', encoding='utf-8')
    return root, svg.encode(), png, evidence


def test_render_preserves_text_tables_and_unique_anchors(report):
    root, _, _, _ = report
    html = meeting_web.render(root)
    assert html == meeting_web.render(root)
    soup = BeautifulSoup(html, 'html.parser')
    assert soup.html['lang'] == 'zh-CN' and html.lower().startswith('<!doctype html>')
    assert [panel['id'] for panel in soup.select('[role="tabpanel"]')] == ['talk', 'full', 'brief']
    assert [tab.get_text() for tab in soup.select('[role="tab"]')] == ['组会口述', '研究报告', '早期记录']
    assert [tab['aria-controls'] for tab in soup.select('[aria-selected="true"]')] == ['talk']
    assert not soup.select_one('#talk').has_attr('hidden') and soup.select_one('#full').has_attr('hidden')
    talk = soup.select_one('#talk .article')
    assert '规则：a < b，c > d，x | y；$p(x)$。' in talk.get_text()
    assert talk.code.find_next('pre').code.get_text() == '证据\t原值\n'
    assert '历史证据。' in soup.select_one('#brief .article').get_text()
    table = soup.select_one('#full .table-scroll table')
    assert [th.get_text() for th in table.select('thead th[scope="col"]')] == ['指标', '条件']
    assert table.select('tbody td')[1].get_text() == '$x < y$'
    assert [h['id'] for h in soup.select('#full h2')] == ['full--结果', 'full--结果-2']
    for link in soup.select('a[href^="#"]'):
        assert soup.find(id=unquote(link['href'][1:])) is not None, link
    ids = [node['id'] for node in soup.find_all(id=True)]
    assert len(ids) == len(set(ids))
    assert soup.select_one('#full input[type="search"]') is not None


def test_render_embeds_images_and_keeps_audit_links_copyable(report):
    root, svg, png, evidence = report
    soup = BeautifulSoup(meeting_web.render(root), 'html.parser')
    images = soup.select('article img')
    assert [img['alt'] for img in images] == ['路由图', '有链接的图']
    for img, mime, raw in zip(images, ('image/svg+xml', 'image/png'), (svg, png), strict=True):
        prefix, content = img['src'].split(',', 1)
        assert prefix == f'data:{mime};base64' and b64decode(content) == raw
        assert soup.select_one(f'button[data-zoom="{img["id"]}"][aria-haspopup="dialog"]') is not None
    assert images[1].find_parent('a')['href'] == 'https://example.org/figure'
    links = {link.get_text(): link['href'] for link in soup.select('article a[href]')}
    assert links['全文'] == '#full' and links['口述'] == '#talk' and links['早期'] == '#brief'
    assert unquote(links['全文结果']) == '#full--结果'
    assert links['证据'] == evidence.as_uri() + '#row' and links['绝对证据'] == evidence.as_uri()
    assert links['论文'] == 'https://example.org/paper'
    assert '工作区访问权限' in soup.select_one('.evidence-note').get_text()
    assert not soup.select('[src^="http"], link[rel="stylesheet"], a[href^="javascript:"]')
    assert len(soup.find_all('script')) == 1 and soup.select_one('dialog form[method="dialog"]') is not None


@pytest.mark.parametrize('url', ['file://server/share/report.csv', 'file:////server/share/report.csv',
                                 'file:///%5Cserver/share/report.csv', 'file:relative.csv'])
def test_file_links_reject_remote_and_relative_paths(report, url):
    root, _, _, _ = report
    (root / 'brief.md').write_text(f'# 早期记录\n\n[证据]({url})\n', encoding='utf-8')
    soup = BeautifulSoup(meeting_web.render(root), 'html.parser')
    assert not soup.select('#brief article a[href]')


def test_cli_refuses_input_folder_and_missing_image(report, tmp_path):
    root, _, _, _ = report
    with pytest.raises(SystemExit):
        meeting_web.main(['--root', str(root), '--out', str(root / 'meeting.html')])
    out = tmp_path / 'meeting.html'
    meeting_web.main(['--root', str(root), '--out', str(out)])
    assert out.read_text(encoding='utf-8') == meeting_web.render(root)
    missing = root / 'figures' / '路由.svg'
    missing.unlink()
    with pytest.raises(FileNotFoundError, match='路由.svg'):
        meeting_web.main(['--root', str(root), '--out', str(out)])
    assert out.exists()


def test_remote_images_cannot_become_network_assets(report):
    root, _, _, _ = report
    (root / 'brief.md').write_text('# 早期记录\n\n![图](https://example.org/remote.png)\n', encoding='utf-8')
    with pytest.raises(ValueError, match='expected a local image'):
        meeting_web.render(root)
