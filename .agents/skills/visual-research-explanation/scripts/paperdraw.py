#!/usr/bin/env python3
"""Use the pinned PaperDraw renderer, proofreader and sheets without its model launchers."""
import argparse
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

REV = '5de7daa9ecdf3330607050f0fb92587243514d58'
URL = 'https://github.com/xzx34/PaperDraw.git'
TOOLS = Path('/data/250010109/tools')
HOME = Path(os.environ.get('PAPERDRAW_HOME', TOOLS / 'paperdraw')).expanduser().resolve()
SOURCE = HOME / REV
DEPS = HOME / 'deps' / sys.implementation.cache_tag
DIGESTS = {
    'figkit': 'f99e89052426d880faf4d27958e5b55ffa1028d60f639e14f8665b5c61128cb1',
    'printpage': '12172884d0668af36a32b65d7d40d6a62e71e23b727f043800c83c5cbbc6858c',
    'figcheck': 'a7229753baf6ecdfffc637a794bf03c07e179fc851a143436934129026e50d92',
    'sheet': '7b134fae6f16b2e014473f14e0482b6452f4387f59db2bf6f797b1508ffd404f',
}


def setup():
    """Only this explicit command fetches dependencies. Never configure model accounts."""
    HOME.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            repo = Path(tmp) / 'source'
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            subprocess.run(['git', '-C', str(repo), 'fetch', '--depth=1', URL, REV], check=True)
            subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', REV], check=True)
            shutil.rmtree(repo / '.git')
            repo.rename(SOURCE)
    if not DEPS.exists():
        DEPS.parent.mkdir(exist_ok=True)
        packages = ['pymupdf==1.27.2.3']
        for module, package in [('PIL','pillow'), ('fontTools','fonttools'), ('numpy','numpy'), ('matplotlib','matplotlib')]:
            if not importlib.util.find_spec(module):
                packages.append(package)
        with tempfile.TemporaryDirectory(dir=DEPS.parent) as tmp:
            target = Path(tmp) / 'packages'
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:',
                            '--target', str(target), *packages], check=True)
            target.rename(DEPS)


def chrome_render(page, output, *viewport):
    # The workspace Chrome binary is a headless shell without --print-to-pdf.
    try:
        subprocess.run(['node', str(Path(__file__).with_name('render-figure.cjs')), str(page),
                        str(output), str(SOURCE / 'fonts'), *viewport], check=True, timeout=90)
    except subprocess.CalledProcessError as error:
        raise SystemExit('Figure render failed. Previous outputs were preserved.') from error


def load():
    sys.dont_write_bytecode = True
    for module, digest in DIGESTS.items():
        path = SOURCE / 'scripts' / (module + '.py')
        if not path.is_file():
            raise SystemExit(f'Missing {path}. Run paperdraw.py setup.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Unexpected PaperDraw source: {path}')
    sys.path[:0] = [str(SOURCE / 'scripts'), str(DEPS)]
    chrome = TOOLS / 'markdown-pdf/chrome'
    if chrome.is_file():
        os.environ.setdefault('CHROME', str(chrome))
    if not importlib.util.find_spec('pymupdf'):
        raise SystemExit('Missing PyMuPDF. Run paperdraw.py setup.')
    import figcheck, printpage, sheet
    if not os.environ.get('CHROME') and printpage.CHROME:
        os.environ['CHROME'] = printpage.CHROME
    printpage.chrome = chrome_render
    return figcheck, printpage, sheet


def positive(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError('expected a finite positive number')
    return n


def read_svg(source, width):
    svg = ET.parse(source).getroot()
    if svg.tag != '{http://www.w3.org/2000/svg}svg' or 'viewBox' not in svg.attrib:
        raise SystemExit('Expected a standalone SVG with viewBox.')
    try:
        _, _, w, h = map(float, svg.attrib['viewBox'].replace(',', ' ').split())
        height = width * positive(h) / positive(w)
    except (ValueError, argparse.ArgumentTypeError) as error:
        raise SystemExit('Expected an SVG viewBox with positive width and height.') from error
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    return ET.tostring(svg, encoding='unicode'), height


def page_for_svg(content, width, height, screen=False):
    """Keep SVG coordinates intact, with separate screen and print sizes."""
    if screen:
        size = f'width:{width}px;height:{height}px'
        face = ''
        for family, stem, style, weight in [('Lexend', 'Lexend', 'Regular', 400),
                                             ('Lexend', 'Lexend', 'SemiBold', 600),
                                             ('Lexend', 'Lexend', 'Bold', 700),
                                             ('Roboto Serif', 'RobotoSerif', 'SemiBold', 600)]:
            file = SOURCE / 'fonts' / f'{stem}-{style}.ttf'
            face += f'@font-face{{font-family:"{family}";font-weight:{weight};src:url("{file.as_uri()}")}}'
        page_css = face
    else:
        page_css = f'@page {{size:{width}pt {height}pt;margin:0}}'
        size = f'width:{width}pt;height:{height}pt'
    return f'''<!doctype html><html><head><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; font-src file: data:; img-src data:">
    <style>{page_css}
    body {{margin:0;print-color-adjust:exact;-webkit-print-color-adjust:exact}}
    body > svg {{display:block;{size}}}
    </style></head><body>{content}</body></html>'''


def screen(source, width):
    if source.suffix.lower() != '.svg':
        raise SystemExit('Expected a standalone SVG.')
    if not (SOURCE / 'fonts/Lexend-Regular.ttf').is_file():
        raise SystemExit('PaperDraw fonts missing. Run setup.')
    content, height = read_svg(source, width)
    chrome = TOOLS / 'markdown-pdf/chrome'
    if chrome.is_file():
        os.environ.setdefault('CHROME', str(chrome))
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        page = Path(tmp) / 'screen.html'
        page.write_text(page_for_svg(content, width, height, screen=True), encoding='utf-8')
        out = source.with_suffix('.png')
        preview = Path(tmp) / 'screen.png'
        chrome_render(page, preview, f'{width}x{math.ceil(height)}')
        preview.replace(out)
        print(out)


def check(checker, pdf, width):
    page, facts, found = checker.check(pdf, width)
    if not page.get_text().strip():
        found.append(('WARN', 'text', 'No extractable text. Check fonts and labels visually.'))
    for fact in facts:
        print(fact)
    for issue in found:
        print(*issue)
    errors = sum(level == 'ERROR' for level, *_ in found)
    print(f'{errors} error(s), {len(found)-errors} warning(s)')
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='mode', required=True)
    display = cmd.add_parser('screen', help='make a 2x PNG from an English SVG without printing')
    display.add_argument('source', type=Path)
    display.add_argument('--pixels', default=1080, type=int, help='reading width in CSS pixels')
    cmd.add_parser('setup', help='explicitly install pinned upstream and isolated Python dependencies')
    cmd.add_parser('doctor', help='inspect local dependencies without sending data')
    cmd.add_parser('path', help='print the pinned source folder')
    for name in ('render', 'check'):
        p = cmd.add_parser(name)
        p.add_argument('source', type=Path)
        p.add_argument('--width', required=True, type=positive, help='target width in PDF points (72 per inch)')
    grid = cmd.add_parser('compare', help='make a contact sheet, labelled A, B, ... in input order')
    grid.add_argument('out', type=Path)
    grid.add_argument('png', type=Path, nargs='+')
    grid.add_argument('--columns', type=int, choices=(1, 2, 3, 4), default=2)
    pages = cmd.add_parser('pages', help='preview selected pages in an already compiled manuscript')
    pages.add_argument('pdf', type=Path)
    pages.add_argument('out', type=Path)
    pages.add_argument('numbers', type=int, nargs='+')
    args = parser.parse_args()
    if args.mode == 'screen':
        if args.pixels <= 0:
            parser.error('expected a positive screen width')
        screen(args.source.resolve(strict=True), args.pixels)
        return 0
    if args.mode == 'path':
        print(SOURCE)
        return 0
    if args.mode == 'setup':
        setup()
    checker, printer, sheets = load()
    if args.mode in ('doctor', 'setup'):
        print('PaperDraw', SOURCE, 'PyMuPDF', printer.pymupdf.__version__)
        print('Chrome', printer.CHROME, 'LaTeX (optional)', shutil.which('tectonic') or shutil.which('latexmk'))
        if not printer.CHROME or not shutil.which(printer.CHROME) or not sheets.FACE.is_file():
            raise SystemExit('Check CHROME and bundled fonts.')
    elif args.mode == 'check':
        return check(checker, args.source, args.width)
    elif args.mode == 'render':
        source = args.source.resolve(strict=True)
        if source.suffix.lower() not in ('.svg', '.html'):
            raise SystemExit('Render an authored SVG or self-contained print HTML. Use check for an existing PDF.')
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            folder = Path(tmp)
            page = folder / 'figure.html'
            if source.suffix.lower() == '.svg':
                content, height = read_svg(source, args.width)
                html = page_for_svg(content, args.width, height)
            else:
                html = source.read_text(encoding='utf-8')
            page.write_text(html, encoding='utf-8')
            pdf = printer.print_page(page, scale=300/72)
            if check(checker, pdf, args.width):
                return 1
            for ext in ('.pdf', '.png'):
                target = source.with_suffix(ext)
                pdf.with_suffix(ext).replace(target)
                print(target)
    elif args.mode == 'compare':
        if not 2 <= len(args.png) <= 26:
            parser.error('compare needs 2 to 26 candidates')
        sheets.grid([(chr(65+i), p) for i, p in enumerate(args.png)], args.out, per_row=args.columns, width=1000)
    else:
        with printer.pymupdf.open(args.pdf) as doc:
            if any(n < 1 or n > len(doc) for n in args.numbers):
                parser.error(f'page numbers must be in 1..{len(doc)}')
        sheets.pages(args.pdf, args.out, numbers=args.numbers)
    return 0


if __name__ == '__main__':
    sys.exit(main())
