"""Offline regression checks for the PaperDraw adapter. Never start a model or install dependencies."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / '.agents/skills/visual-research-explanation/scripts/paperdraw.py'
SPEC = importlib.util.spec_from_file_location('paperdraw', SCRIPT)
pd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pd)


class PaperDrawTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / 'chart.svg'

    def svg(self, size):
        self.source.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 234 80">'
                               f'<text x="10" y="30" font-size="{size}" font-family="Lexend">A</text></svg>')

    def run_pd(self, *args, status=0):
        result = subprocess.run([sys.executable, '-B', str(SCRIPT), *args], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.assertEqual(result.returncode, status, result.stdout)
        return result.stdout

    def test_viewbox_defines_print_aspect(self):
        self.svg(12)
        content, height = pd.read_svg(self.source, 468)
        page = pd.page_for_svg(content, 468, height)
        self.assertIn('size:468pt 160.0pt', page)
        for value in ['nan', 'inf', '0', '-10']:
            with self.assertRaises(pd.argparse.ArgumentTypeError):
                pd.positive(value)

    @unittest.skipUnless(pd.SOURCE.exists(), 'requires local PaperDraw fonts')
    def test_screen_checks_labels_and_never_prints(self):
        from PIL import Image
        self.svg(10)
        original = self.source.read_text()
        args = ('screen', self.source, '--pixels', '468')
        self.run_pd(*args)
        png = self.source.with_suffix('.png')
        with Image.open(png) as im:
            self.assertEqual(im.size, (936, 320))
        before = png.read_bytes()
        for old, new, message in [('>A<', '>图<', 'Use English'), ('x="10"', 'x="-25"', 'Clipped label')]:
            self.source.write_text(original.replace(old, new))
            self.assertIn(message, self.run_pd(*args, status=1))
            self.assertEqual(before, png.read_bytes())
        self.assertFalse(self.source.with_suffix('.pdf').exists())

    @unittest.skipUnless(pd.SOURCE.exists() and pd.DEPS.exists(), 'requires local PaperDraw setup')
    def test_print_checks_and_comparison(self):
        from PIL import Image
        self.svg(10)
        self.run_pd('render', self.source, '--width', '234')
        pdf, png = self.source.with_suffix('.pdf'), self.source.with_suffix('.png')
        self.assertTrue(pdf.read_bytes().startswith(b'%PDF-'))
        before = [p.read_bytes() for p in (pdf, png)]
        self.run_pd('check', pdf, '--width', '234')
        self.assertIn('ERROR page', self.run_pd('check', pdf, '--width', '468', status=1))
        self.svg(5)
        self.assertIn('ERROR type', self.run_pd('render', self.source, '--width', '234', status=1))
        self.assertEqual(before, [p.read_bytes() for p in (pdf, png)])
        grid, proof = self.folder / 'grid.png', self.folder / 'page.png'
        self.run_pd('compare', grid, png, png)
        self.run_pd('pages', pdf, proof, '1')
        self.run_pd('pages', pdf, proof, '2', status=2)
        for path in (png, grid, proof):
            with Image.open(path) as im:
                im.verify()


if __name__ == '__main__':
    unittest.main()
