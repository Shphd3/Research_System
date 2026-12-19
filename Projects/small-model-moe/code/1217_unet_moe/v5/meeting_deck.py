"""Build a single offline projection deck from slides.json and vetted SVGs."""
import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


MARKER = '<!doctype html>\n<!-- meeting_deck generated -->\n'
FIELDS = {'tag', 'title', 'lead', 'image', 'alt', 'focus', 'lines', 'foot'}
IMAGE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')

STYLE = '''
:root { color-scheme: light; --ink: #14283f; --teal: #006b63; --muted: #4c6076;
  --rule: #dbe5e8; --paper: #fff; --surround: #eaf0f2; }
* { box-sizing: border-box; }
html, body { margin: 0; }
body { color: var(--ink); background: var(--paper);
  font-family: "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif; }
h1, h2, p, figure { margin: 0; }
.slide { width: 1600px; height: 900px; padding: 34px 50px 30px;
  display: grid; grid-template-rows: auto minmax(0, 1fr) auto; row-gap: 18px;
  background: var(--paper); overflow-wrap: anywhere; line-break: strict; }
.eyebrow { display: flex; align-items: baseline; gap: 18px; color: var(--muted);
  font-size: 18px; line-height: 1.3; }
.tag { color: var(--teal); font-weight: 700; }
.folio { margin-inline-start: auto; white-space: nowrap; font-variant-numeric: tabular-nums; }
h1 { margin-block: 14px 8px; font-size: 47px; line-height: 1.17; font-weight: 750; }
.lead { font-size: 28px; line-height: 1.34; max-width: 1480px; }
.main { min-height: 0; display: grid; grid-template-columns: minmax(0, 1050px) minmax(0, 380px);
  column-gap: 70px; align-items: center; }
.figure { min-width: 0; min-height: 0; height: 100%; max-height: 555px; align-self: center; }
.figure-button { display: block; width: 100%; height: 100%; padding: 0; border: 0; background: transparent; }
.figure img { display: block; width: 100%; height: 100%; object-fit: contain; object-position: center; }
.copy { min-width: 0; }
.focus { color: var(--teal); font-size: 34px; line-height: 1.22; font-weight: 750;
  border-bottom: 1px solid var(--rule); padding-bottom: 14px; margin-bottom: 14px; }
.copy p { font-size: 26px; line-height: 1.52; }
.copy p + p { margin-top: 13px; }
.foot { border-top: 1px solid var(--rule); padding-top: 10px;
  color: var(--muted); font-size: 19px; line-height: 1.32; }
.controls { display: none; }
dialog:not([open]) { display: none; }
:focus-visible { outline: 2px solid var(--teal); outline-offset: 3px; }

@media screen {
  .present body { display: grid; grid-template-rows: minmax(0, 1fr) auto;
    height: 100vh; height: 100dvh; background: var(--surround); overflow: hidden; }
  .present:not(.ready) .deck { visibility: hidden; }
  .present .deck { position: relative; min-width: 0; min-height: 0; }
  .present .slide { position: absolute; left: 50%; top: 50%;
    transform: translate(-50%, -50%) scale(var(--scale, 1)); }
  .present .slide:not(.active) { display: none; }
  .present .figure-button { cursor: zoom-in; }
  .present .controls { display: flex; justify-content: center; align-items: center; gap: 12px;
    padding: 6px 8px 8px; }
  .controls button, .dialog-bar button { min-height: 34px; padding: 4px 12px; border: 1px solid var(--rule);
    border-radius: 3px; background: var(--paper); color: var(--ink); font: inherit; cursor: pointer; }
  button:disabled { color: var(--muted); opacity: .55; cursor: default; }
  .position { min-width: 4em; text-align: center; color: var(--muted); font-variant-numeric: tabular-nums; }
  dialog[open] { display: grid; grid-template-rows: auto minmax(0, 1fr); gap: 10px;
    width: calc(100vw - 32px); height: calc(100dvh - 32px); max-width: none; max-height: none;
    color: var(--ink); background: var(--paper); border: 1px solid var(--rule); padding: 14px; }
  dialog::backdrop { background: #14283fc7; }
  .dialog-bar { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px; }
  .dialog-bar h2 { font-size: 18px; margin-inline-end: auto; }
  .pan { overflow: auto; min-width: 0; min-height: 0; overscroll-behavior: contain; }
  .pan.zoomed { cursor: grab; touch-action: pan-x pan-y; }
  .pan.dragging { cursor: grabbing; }
  .pan img { display: block; object-fit: contain; object-position: center; user-select: none; }
}

@page { size: 1600px 900px; margin:0 }
@media print {
  html, body, .deck { display: block; margin: 0; padding: 0; background: white; }
  .slide { display: grid; break-inside: avoid; break-after: page;
    print-color-adjust: exact; -webkit-print-color-adjust: exact; }
  .slide:last-child { break-after: auto; }
  .controls, dialog { display: none !important; }
}
'''

SCRIPT = '''
const deck = document.querySelector('.deck');
const slides = Array.from(deck.querySelectorAll('.slide'));
const previous = document.getElementById('previous');
const next = document.getElementById('next');
const position = document.getElementById('position');
const dialog = document.getElementById('figure-dialog');
const pan = dialog.querySelector('.pan');
const image = pan.querySelector('img');
const zoomOut = document.getElementById('zoom-out');
const zoomIn = document.getElementById('zoom-in');
let current = 0;
let zoom = 1;
let drag = null;

function fitSlide() {
  const scale = Math.min(deck.clientWidth / 1600, deck.clientHeight / 900);
  deck.style.setProperty('--scale', scale);
}

function show(index, moveFocus = false) {
  current = Math.max(0, Math.min(index, slides.length - 1));
  for (const [i, slide] of slides.entries()) slide.classList.toggle('active', i === current);
  previous.disabled = current === 0;
  next.disabled = current === slides.length - 1;
  position.textContent = `${current + 1} / ${slides.length}`;
  if (moveFocus || document.activeElement === previous && previous.disabled ||
      document.activeElement === next && next.disabled) {
    slides[current].querySelector('h1').focus({preventScroll: true});
  }
}

function readLocation() {
  const match = /^#([1-9][0-9]*)$/.exec(location.hash);
  const index = match && Number(match[1]) <= slides.length ? Number(match[1]) - 1 : 0;
  show(index, !!document.activeElement.closest('.slide'));
}

function go(index, moveFocus = false) {
  show(index, moveFocus);
  const hash = `#${current + 1}`;
  if (location.hash !== hash) history.replaceState(null, '', hash);
}

function setZoom(level, center = true) {
  const w = pan.clientWidth;
  const h = pan.clientHeight;
  const oldWidth = image.offsetWidth;
  const oldHeight = image.offsetHeight;
  const cx = center && oldWidth ? (pan.scrollLeft + w / 2) / oldWidth : .5;
  const cy = center && oldHeight ? (pan.scrollTop + h / 2) / oldHeight : .5;
  zoom = Math.max(1, Math.min(level, 4));
  image.style.width = `${w * zoom}px`;
  image.style.height = `${h * zoom}px`;
  pan.scrollLeft = cx * image.offsetWidth - w / 2;
  pan.scrollTop = cy * image.offsetHeight - h / 2;
  pan.classList.toggle('zoomed', zoom > 1);
  zoomOut.disabled = zoom === 1;
  zoomIn.disabled = zoom === 4;
}

for (const button of deck.querySelectorAll('.figure-button')) {
  button.addEventListener('click', () => {
    const original = button.querySelector('img');
    image.src = original.src;
    image.alt = original.alt;
    dialog.showModal();
    setZoom(1, false);
  });
}
function changeZoom(level) {
  setZoom(level);
  if (document.activeElement === zoomOut && zoomOut.disabled ||
      document.activeElement === zoomIn && zoomIn.disabled) pan.focus();
}
zoomOut.addEventListener('click', () => changeZoom(zoom / 1.5));
zoomIn.addEventListener('click', () => changeZoom(zoom * 1.5));
document.getElementById('zoom-reset').addEventListener('click', () => setZoom(1, false));
document.getElementById('zoom-close').addEventListener('click', () => dialog.close());
pan.addEventListener('pointerdown', event => {
  if (event.pointerType !== 'mouse' || event.button !== 0 || zoom === 1 || event.target !== image) return;
  drag = {id: event.pointerId, x: event.clientX, y: event.clientY,
          left: pan.scrollLeft, top: pan.scrollTop};
  pan.setPointerCapture(event.pointerId);
  pan.classList.add('dragging');
  event.preventDefault();
});
pan.addEventListener('pointermove', event => {
  if (!drag || drag.id !== event.pointerId) return;
  pan.scrollLeft = drag.left + drag.x - event.clientX;
  pan.scrollTop = drag.top + drag.y - event.clientY;
});
pan.addEventListener('lostpointercapture', () => {
  drag = null;
  pan.classList.remove('dragging');
});

document.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.defaultPrevented) return;
  if (dialog.open) {
    if (event.key === '+' || event.key === '=' || event.key === '-' || event.key === '0') {
      event.preventDefault();
      changeZoom(event.key === '0' ? 1 : zoom * (event.key === '-' ? 1 / 1.5 : 1.5));
    }
    return;
  }
  const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1};
  if (event.key === ' ' && event.target.closest('button')) return;
  if (event.key === 'Home' || event.key === 'End' || event.key === ' ' || Object.hasOwn(step, event.key)) {
    event.preventDefault();
    const index = event.key === 'Home' ? 0 : event.key === 'End' ? slides.length - 1 :
                  current + (event.key === ' ' ? (event.shiftKey ? -1 : 1) : step[event.key]);
    go(index, true);
  }
});
previous.addEventListener('click', () => go(current - 1));
next.addEventListener('click', () => go(current + 1));
window.addEventListener('hashchange', readLocation);
new ResizeObserver(fitSlide).observe(deck);
window.addEventListener('resize', () => { if (dialog.open) setZoom(zoom); });
fitSlide();
readLocation();
document.documentElement.classList.add('ready');
'''


def image_uri(figures, name):
    if IMAGE_NAME.fullmatch(name) is None:
        raise ValueError(f'Expected a figure basename, got {name!r}')
    path = (figures / f'{name}.svg').resolve()
    if not path.is_relative_to(figures):
        raise ValueError(f'Figure is outside the figures directory: {name!r}')
    return 'data:image/svg+xml;base64,' + b64encode(path.read_bytes()).decode('ascii')


def render_slide(slide, uri, number, total):
    tag, title, lead, alt, focus, foot = (escape(slide[key]) for key in ('tag', 'title', 'lead', 'alt', 'focus', 'foot'))
    lines = ''.join(f'<p>{escape(line)}</p>' for line in slide['lines'])
    return f'''<section class="slide" id="{number}" aria-labelledby="title-{number}">
  <header>
    <div class="eyebrow"><span class="tag">{tag}</span><span>MoE  ·  长尾学习</span><span class="folio">{number} / {total}</span></div>
    <h1 id="title-{number}" tabindex="-1">{title}</h1>
    <p class="lead">{lead}</p>
  </header>
  <div class="main">
    <figure class="figure"><button class="figure-button" type="button" aria-label="放大图表 · {alt}" aria-haspopup="dialog" aria-controls="figure-dialog"><img src="{uri}" alt="{alt}"></button></figure>
    <div class="copy"><h2 class="focus">{focus}</h2>{lines}</div>
  </div>
  <footer class="foot">{foot}</footer>
</section>'''


def render(root):
    slides = json.loads((root / 'slides.json').read_text(encoding='utf-8'))
    if not isinstance(slides, list) or not slides:
        raise ValueError('slides.json must contain a nonempty array')
    figures = root.resolve() / 'figures'
    sections = []
    cache = {}
    for number, slide in enumerate(slides, 1):
        if slide.keys() != FIELDS:
            raise ValueError(f'Slide {number} must have exactly {sorted(FIELDS)}')
        lines = slide['lines']
        if not isinstance(lines, list) or len(lines) != 2:
            raise ValueError(f'Slide {number} must have two paragraphs')
        if len(slide['focus']) > 16:
            raise ValueError(f'Slide {number} focus exceeds 16 characters')
        name = slide['image']
        if name not in cache:
            cache[name] = image_uri(figures, name)
        sections.append(render_slide(slide, cache[name], number, len(slides)))
    content = '\n'.join(sections)
    return MARKER + f'''<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>MoE · 长尾学习组会</title>
<style>{STYLE}</style>
<script>document.documentElement.classList.add('present');</script>
</head>
<body>
<main class="deck" aria-label="组会幻灯片">
{content}
</main>
<nav class="controls" aria-label="幻灯片导航">
  <button type="button" id="previous">上一页</button>
  <span id="position" class="position" role="status" aria-label="当前页码"></span>
  <button type="button" id="next">下一页</button>
</nav>
<dialog id="figure-dialog" aria-labelledby="figure-title">
  <header class="dialog-bar">
    <h2 id="figure-title">图表预览</h2>
    <button type="button" id="zoom-out">缩小</button>
    <button type="button" id="zoom-in">放大</button>
    <button type="button" id="zoom-reset">恢复适合窗口</button>
    <button type="button" id="zoom-close" autofocus>关闭</button>
  </header>
  <div class="pan" tabindex="0" role="region" aria-label="图表浏览区，可用方向键平移"><img alt="" draggable="false"></div>
</dialog>
<script>{SCRIPT}</script>
</body>
</html>
'''


def write_deck(root, out):
    if out.suffix != '.html':
        raise ValueError('Output must end in .html')
    if out.is_symlink():
        raise FileExistsError(out)
    exists = out.exists()
    if exists:
        prefix = MARKER.encode('utf-8')
        with out.open('rb') as stream:
            if stream.read(len(prefix)) != prefix:
                raise FileExistsError(out)
    html = render(root)
    with TemporaryDirectory(dir=out.parent) as directory:
        staged = Path(directory) / out.name
        staged.write_text(html, encoding='utf-8', newline='\n')
        if exists:
            staged.replace(out)
        else:
            out.hardlink_to(staged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    write_deck(args.root, args.out)


if __name__ == '__main__':
    main()
