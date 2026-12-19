// Static figures only. Screenshots never enter the PDF or print path.
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const runtime = '/data/250010109/tools/markdown-pdf';
const puppeteer = require(require.resolve('puppeteer-core', {paths: [__dirname, runtime]}));

async function render() {
  const [source, output, fontDir, viewport] = process.argv.slice(2);
  const url = pathToFileURL(source).href;
  const fonts = pathToFileURL(fontDir + path.sep).href;
  const browser = await puppeteer.launch({executablePath:process.env.CHROME, headless:true});
  try {
    const page = await browser.newPage();
    await page.setJavaScriptEnabled(false);
    await page.setRequestInterception(true);
    const blocked = new Set();
    page.on('request', req => {
      const target = req.url();
      if (target === url || target.startsWith('data:') ||
          (req.resourceType() === 'font' && target.startsWith(fonts))) {
        return req.continue();
      }
      blocked.add(req.resourceType());
      return req.abort();
    });
    if (viewport) {
      const [width, height] = viewport.split('x').map(Number);
      await page.setViewport({width, height, deviceScaleFactor:2});
    } else {
      await page.emulateMediaType('print');
    }
    await page.goto(url, {waitUntil:'load'});
    await page.evaluate(() => document.fonts.ready);
    if (viewport) {
      const errors = await page.evaluate(() => {
        const root = document.querySelector('svg');
        const frame = root.getBoundingClientRect();
        const problems = [];
        const labels = root.querySelectorAll('text, title, desc, tspan');
        for (const t of labels) {
          if (/\p{Script=Han}/u.test(t.textContent)) problems.push('Use English in the figure: '+t.textContent.slice(0,40));
          if (t.localName !== 'text') continue;
          const box = t.getBoundingClientRect();
          if (box.left < frame.left-1 || box.right > frame.right+1 ||
              box.top < frame.top-1 || box.bottom > frame.bottom+1)
            problems.push('Clipped label: '+t.textContent.slice(0,40));
        }
        return problems;
      });
      if (errors.length) throw new Error([...new Set(errors)].join('\n'));
      await page.screenshot({path:output});
    } else {
      await page.pdf({path:output, printBackground:true, preferCSSPageSize:true});
    }
    if (blocked.size) throw new Error('External resources blocked: '+[...blocked].join(', '));
  } finally {
    await browser.close();
  }
}
render().catch(e => {console.error(e.message);process.exitCode=1;});
