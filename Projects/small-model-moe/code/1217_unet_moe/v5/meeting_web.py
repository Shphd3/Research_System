"""Build a single offline meeting companion from three UTF-8 Markdown files."""
import argparse
from base64 import b64encode
from mimetypes import guess_type
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt


PAGES = (
    ('talk', 'talk.md', '组会口述'),
    ('full', 'README.md', '研究报告'),
    ('brief', 'brief.md', '早期记录'),
)
HEADINGS = ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')

STYLE = '''
:root { color-scheme: light; --navy: #14283f; --teal: #006b63; --rule: #dbe5e8;
  --muted: #455b69; --wash: #f2f7f7; --header: 3.75rem; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--navy); background: #fff;
  font: 1rem/1.8 system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
[hidden] { display: none !important; }
a { color: var(--teal); text-underline-offset: .18em; overflow-wrap: anywhere; }
:focus-visible { outline: 2px solid var(--teal); outline-offset: 3px; }
header { position: sticky; top: 0; z-index: 1; background: #fff; border-bottom: 1px solid var(--rule); }
.tabs { display: flex; min-height: var(--header); max-width: 76rem; margin: auto;
  align-items: stretch; padding-inline: clamp(.55rem, 3vw, 2rem); gap: clamp(.3rem, 2.5vw, 1.7rem); }
.tabs a { display: flex; align-items: center; padding: .55rem .6rem; color: var(--muted);
  text-decoration: none; border-bottom: 3px solid transparent; white-space: nowrap; }
.tabs a[aria-selected="true"] { color: var(--teal); border-color: var(--teal); font-weight: 700; }
.layout { max-width: 76rem; margin: auto; padding: 2.4rem clamp(1rem, 4vw, 3rem) 3rem;
  display: grid; grid-template-columns: minmax(10rem, 15rem) minmax(0, 49rem); gap: clamp(2rem, 5vw, 5rem); }
.panel, .article :is(h1,h2,h3,h4,h5,h6) { scroll-margin-top: calc(var(--header) + 1.2rem); }
.article { min-width: 0; }
.article > :first-child { margin-top: 0; }
.article :is(h1,h2,h3,h4,h5,h6) { line-height: 1.4; margin: 1.65em 0 .55em; overflow-wrap: anywhere; }
.article h1 { font-size: clamp(1.65rem, 3vw, 2.25rem); letter-spacing: -.025em; }
.article h2 { font-size: 1.42rem; padding-bottom: .35em; border-bottom: 1px solid var(--rule); }
.article h3 { font-size: 1.15rem; }
p, ul, ol, pre, blockquote { margin-top: .7em; margin-bottom: 1em; }
blockquote { margin-inline: 0; padding: .15em 1em; color: var(--muted); border-inline-start: 3px solid var(--rule); }
hr { border: 0; border-top: 1px solid var(--rule); }
code, pre { font-family: ui-monospace, Consolas, monospace; tab-size: 4; }
pre { padding: .75em 1em; overflow-x: auto; background: var(--wash); }
pre code { white-space: pre; }
.sidebar { position: sticky; top: calc(var(--header) + 1.25rem); align-self: start;
  max-height: calc(100dvh - var(--header) - 2.5rem); overflow: auto; padding: .15rem .25rem .5rem .15rem; }
.sidebar summary { font-weight: 700; cursor: pointer; }
.sidebar input { display: block; width: 100%; padding: .45em .55em; margin: .55rem 0;
  border: 1px solid var(--rule); border-radius: .25rem; color: var(--navy); font: inherit; }
.sidebar ul { list-style: none; padding: 0; }
.sidebar li { padding-inline-start: calc(var(--depth) * .65rem); }
.sidebar a { display: block; font-size: .9rem; line-height: 1.5; padding: .25rem .1rem; }
.table-scroll { overflow-x: auto; margin: 1em 0 1.35em; }
table { width: 100%; border-collapse: collapse; font-size: .93rem; }
th, td { padding: .45em .7em; border-bottom: 1px solid var(--rule); text-align: start; vertical-align: top; }
thead { background: var(--wash); }
img { max-width: 100%; height: auto; vertical-align: middle; }
.zoom { border: 0; background: transparent; padding: 0; max-width: 100%; cursor: zoom-in; color: var(--teal); }
.zoom-label { display: inline-block; margin-inline-start: .5em; text-decoration: underline; font: inherit; }
dialog { border: 1px solid var(--rule); padding: .8rem; border-radius: .45rem;
  max-width: calc(100vw - 1.8rem); max-height: calc(100dvh - 1.8rem); color: var(--navy); }
dialog::backdrop { background: #14283fbb; }
.dialog-bar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin-bottom: .5rem; }
.dialog-bar button { font: inherit; color: var(--teal); background: #fff; border: 1px solid var(--rule); cursor: pointer; }
dialog img { display: block; margin: auto; max-height: calc(100dvh - 6rem); object-fit: contain; }
.evidence-note { margin-top: 2.5rem; border-top: 1px solid var(--rule); padding-top: .75rem;
  color: var(--muted); font-size: .88rem; }
@media (max-width: 849px) {
  .layout { display: block; padding-top: 1.1rem; }
  .sidebar { position: static; max-height: none; margin-bottom: 1.2rem; border-bottom: 1px solid var(--rule); }
  .sidebar input { max-width: 26rem; }
}
@page { size: A4; margin: 14mm; }
@media print {
  header, .sidebar, dialog, .zoom-label { display: none !important; }
  .layout { display: block; padding: 0; max-width: none; }
  body { font-size: 10pt; }
  .article :is(h1,h2,h3,h4,h5,h6) { break-after: avoid; }
  .table-scroll, pre { overflow: visible; }
  table { table-layout: fixed; overflow-wrap: anywhere; }
  th, td { padding: .3em; }
  thead { display: table-header-group; }
  tr { break-inside: avoid; }
  img { max-width: 100%; max-height: 240mm; object-fit: contain; break-inside: avoid; }
  .zoom { break-inside: avoid; }
  pre code { white-space: pre-wrap; overflow-wrap: anywhere; }
}
'''

SCRIPT = '''
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
const mobile = window.matchMedia('(max-width: 849px)');
const dialog = document.getElementById('figure-dialog');
const largeImage = dialog.querySelector('img');

function showLocation() {
  const targetId = decodeURIComponent(window.location.hash.slice(1));
  const target = document.getElementById(targetId);
  const owner = target && target.closest('[role="tabpanel"]');
  const active = owner ? owner.id : 'talk';
  for (const panel of panels) panel.hidden = panel.id !== active;
  for (const tab of tabs) {
    const selected = tab.getAttribute('aria-controls') === active;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  if (target && owner && target !== owner) {
    target.scrollIntoView();
  } else {
    window.scrollTo(0, 0);
  }
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('keydown', event => {
    const next = {ArrowRight: (index + 1) % tabs.length,
                  ArrowLeft: (index + tabs.length - 1) % tabs.length,
                  Home: 0, End: tabs.length - 1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    tabs[next].focus();
    tabs[next].click();
  });
}

function setNavMode() {
  for (const details of document.querySelectorAll('.sidebar details')) details.open = !mobile.matches;
}
for (const nav of document.querySelectorAll('.sidebar')) {
  const search = nav.querySelector('input');
  search.addEventListener('input', () => {
    const query = search.value.trim().toLocaleLowerCase('zh-CN');
    for (const row of nav.querySelectorAll('li')) {
      row.hidden = !row.textContent.toLocaleLowerCase('zh-CN').includes(query);
    }
  });
}

for (const button of document.querySelectorAll('[data-zoom]')) {
  button.addEventListener('click', () => {
    const image = document.getElementById(button.dataset.zoom);
    largeImage.src = image.src;
    largeImage.alt = image.alt;
    dialog.showModal();
  });
}
dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close();
});
window.addEventListener('hashchange', showLocation);
window.addEventListener('beforeprint', showLocation);
mobile.addEventListener('change', setNavMode);
setNavMode();
showLocation();
'''


def slug(text):
    normalized = unicodedata.normalize('NFC', text).casefold()
    return re.sub(r'[^\w]+', '-', normalized).strip('-') or 'section'


def headings(tab, body):
    used = set()
    index = []
    for heading in body.find_all(HEADINGS):
        text = heading.get_text()
        stem = slug(text)
        anchor = f'{tab}--{stem}'
        serial = 2
        while anchor in used:
            anchor = f'{tab}--{stem}-{serial}'
            serial += 1
        used.add(anchor)
        heading['id'] = anchor
        index.append((anchor, text, int(heading.name[1])))
    return index


def local_path(url, folder):
    path = Path(unquote(url.path))
    return (folder / path).resolve()


def rewrite_links(body, path, documents, anchors):
    for link in body.find_all('a', href=True):
        url = urlsplit(link['href'])
        scheme = url.scheme.lower()
        if scheme in ('http', 'https'):
            continue
        if scheme not in ('', 'file') or url.netloc:
            del link['href']
            continue
        target = local_path(url, path.parent) if url.path else path
        if target in documents:
            tab = documents[target]
            if url.fragment:
                fragment = unquote(url.fragment)
                if fragment == tab or fragment in anchors[tab]:
                    anchor = fragment
                else:
                    anchor = f'{tab}--{slug(fragment)}'
                link['href'] = '#' + quote(anchor)
            else:
                link['href'] = '#' + tab
        else:
            absolute = urlsplit(target.as_uri())
            link['href'] = urlunsplit((absolute.scheme, absolute.netloc, absolute.path, url.query, url.fragment))


def embed_images(body, path, tab, cache):
    for i, image in enumerate(body.find_all('img'), 1):
        url = urlsplit(image['src'])
        if url.scheme not in ('', 'file') or url.netloc:
            raise ValueError(f'{path}: expected a local image: {image["src"]}')
        target = local_path(url, path.parent)
        if target not in cache:
            mime, _ = guess_type(target.name)
            if target.suffix.lower() == '.svg':
                mime = 'image/svg+xml'
            if mime is None or not mime.startswith('image/'):
                raise ValueError(f'{path}: unsupported image type: {target}')
            encoded = b64encode(target.read_bytes()).decode('ascii')
            cache[target] = f'data:{mime};base64,{encoded}'
        image_id = f'figure-{tab}-{i}'
        image['id'] = image_id
        image['src'] = cache[target] + ('#' + url.fragment if url.fragment else '')
        image['loading'] = 'lazy'
        button = body.new_tag('button', attrs={'type': 'button', 'class': 'zoom',
                              'aria-label': f'放大图片：{image["alt"]}' if image['alt'] else '放大图片',
                              'aria-haspopup': 'dialog', 'data-zoom': image_id})
        parent_link = image.find_parent('a')
        if parent_link is None:
            image.wrap(button)
        else:
            button['class'].append('zoom-label')
            button.string = '放大'
            parent_link.insert_after(button)


def add_sidebar(soup, layout, tab, index):
    nav = soup.new_tag('nav', attrs={'class': 'sidebar', 'aria-label': '本页目录'})
    details = soup.new_tag('details', open='')
    title = soup.new_tag('summary')
    title.string = '本页目录'
    details.append(title)
    details.append(soup.new_tag('input', attrs={'type': 'search', 'aria-label': '搜索标题',
                                               'placeholder': '搜索标题'}))
    listing = soup.new_tag('ul')
    base_level = min(level for _, _, level in index)
    for anchor, text, level in index:
        row = soup.new_tag('li', style=f'--depth: {level - base_level}')
        link = soup.new_tag('a', href='#' + quote(anchor))
        link.string = text
        row.append(link)
        listing.append(row)
    details.append(listing)
    nav.append(details)
    layout.append(nav)


class OfflineMarkdown(MarkdownIt):
    def validateLink(self, url):
        candidate = url.strip()
        if not candidate.lower().startswith('file:'):
            return super().validateLink(url)
        local = urlsplit(candidate)
        decoded_path = unquote(local.path).replace('\\', '/')
        return (candidate.lower().startswith('file:///') and local.scheme == 'file'
                and not local.netloc and decoded_path.startswith('/')
                and not decoded_path.startswith('//'))


def render(root):
    root = root.resolve()
    markdown = OfflineMarkdown('commonmark', {'html': False}).enable('table')
    paths = {tab: root / name for tab, name, _ in PAGES}
    documents = {path.resolve(): tab for tab, path in paths.items()}
    bodies = {tab: BeautifulSoup(markdown.render(path.read_text(encoding='utf-8')), 'html.parser')
              for tab, path in paths.items()}
    indices = {tab: headings(tab, body) for tab, body in bodies.items()}
    anchors = {tab: {entry[0] for entry in index} for tab, index in indices.items()}
    soup = BeautifulSoup('''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>组会材料</title>
<style></style>
</head>
<body>
<header><nav class="tabs" aria-label="阅读材料" role="tablist"></nav></header>
<main></main>
<dialog id="figure-dialog" aria-labelledby="figure-title">
<div class="dialog-bar"><span id="figure-title">图片预览</span><form method="dialog"><button autofocus>关闭</button></form></div>
<img alt="">
</dialog>
<script></script>
</body>
</html>''', 'html.parser')
    soup.style.string = STYLE
    soup.script.string = SCRIPT
    tablist = soup.select_one('.tabs')
    cache = {}
    for tab, _, title in PAGES:
        body = bodies[tab]
        path = paths[tab].resolve()
        rewrite_links(body, path, documents, anchors)
        embed_images(body, path, tab, cache)
        for i, table in enumerate(body.find_all('table'), 1):
            for cell in table.select('thead th'):
                cell['scope'] = 'col'
            wrapper = body.new_tag('div', attrs={'class': 'table-scroll', 'tabindex': '0', 'role': 'region',
                                                 'aria-label': f'表格 {i}'})
            table.wrap(wrapper)
        button = soup.new_tag('a', href='#' + tab, attrs={'id': f'tab-{tab}', 'role': 'tab',
                              'aria-controls': tab, 'aria-selected': str(tab == 'talk').lower(),
                              'tabindex': '0' if tab == 'talk' else '-1'})
        button.string = title
        tablist.append(button)
        panel = soup.new_tag('section', id=tab, attrs={'class': 'panel', 'role': 'tabpanel',
                                                      'aria-labelledby': f'tab-{tab}'})
        if tab != 'talk':
            panel['hidden'] = ''
        layout = soup.new_tag('div', attrs={'class': 'layout'})
        if indices[tab]:
            add_sidebar(soup, layout, tab, indices[tab])
        else:
            layout.append(soup.new_tag('div', attrs={'aria-hidden': 'true'}))
        article = soup.new_tag('article', attrs={'class': 'article'})
        for item in list(body.contents):
            article.append(item)
        note = soup.new_tag('footer', attrs={'class': 'evidence-note'})
        note.string = '证据文件链接指向原工作区。需有工作区访问权限，可复制链接地址定位文件。'
        article.append(note)
        layout.append(article)
        panel.append(layout)
        soup.main.append(panel)
    return str(soup)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root):
        parser.error('--out must be outside --root')
    out.write_text(render(root), encoding='utf-8')


if __name__ == '__main__':
    main()
