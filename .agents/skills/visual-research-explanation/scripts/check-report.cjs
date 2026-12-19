#!/usr/bin/env node
// Render an authored local report. Check the initial view, not its scientific claims.
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const runtime = '/data/250010109/tools/markdown-pdf';
const puppeteer = require(require.resolve('puppeteer-core', {paths: [__dirname, process.cwd(), runtime]}));

async function inspect(browser, url, width, js, preview) {
  const page = await browser.newPage();
  const errors = [];
  try {
    await page.setViewport({width, height: 900});
    await page.setJavaScriptEnabled(js);
    page.on('pageerror', e => errors.push(e.message));
    await page.setRequestInterception(true);
    page.on('request', r => {
      if (r.url() === url || r.url().startsWith('data:')) return r.continue();
      errors.push('External dependency: ' + r.url().slice(0, 150));
      return r.abort();
    });
    await page.goto(url, {waitUntil: 'load', timeout: 30000});
    await page.evaluate(() => document.fonts.ready);
    const report = await page.evaluate(() => {
      const problems = [];
      if (!document.body.innerText.trim()) problems.push('Empty reading surface');
      if (document.documentElement.scrollWidth > innerWidth + 1) problems.push('Page overflow');
      for (const img of document.images) if (!img.naturalWidth) problems.push('Missing image');
      for (const a of document.querySelectorAll('a[href^="#"]')) {
        if (!document.getElementById(decodeURIComponent(a.hash.slice(1)))) problems.push('Missing ' + a.hash);
      }
      const figures = [...document.querySelectorAll('svg[viewBox]:not(.katex svg)')];
      const visible = figures.filter(svg => svg.checkVisibility({visibilityProperty: true, opacityProperty: true}));
      let smallestLabelPx = Infinity;
      for (const svg of visible) {
        const box = svg.getBoundingClientRect();
        for (const label of svg.querySelectorAll('text')) {
          const b = label.getBoundingClientRect();
          if (!b.width || !label.checkVisibility({visibilityProperty: true, opacityProperty: true})) continue;
          const {c, d} = label.getScreenCTM();
          smallestLabelPx = Math.min(smallestLabelPx, parseFloat(getComputedStyle(label).fontSize) * Math.hypot(c, d));
          if (b.left < box.left - 1 || b.right > box.right + 1 ||
              b.top < box.top - 1 || b.bottom > box.bottom + 1) {
            problems.push('SVG text outside viewport: ' + label.textContent.slice(0, 80));
          }
        }
      }
      return {figures: figures.length, visibleFigures: visible.length,
              smallestLabelPx: Number.isFinite(smallestLabelPx) ? +smallestLabelPx.toFixed(1) : null,
              formulas: document.querySelectorAll('.katex').length, problems};
    });
    const {problems, ...metrics} = report;
    errors.push(...problems);
    if (js && preview) await page.screenshot({path: preview + '-' + width + '.png', fullPage: true});
    console.log(JSON.stringify({width, js, ...metrics, errors}));
    return errors.length;
  } finally {
    await page.close();
  }
}

async function main() {
  const [file, preview] = process.argv.slice(2);
  if (!file) throw new Error('Usage: node check-report.cjs report.html [preview-prefix]');
  const url = pathToFileURL(path.resolve(file)).href;
  const executablePath = process.env.CHROME_BIN || path.join(runtime, 'chrome');
  const browser = await puppeteer.launch({executablePath, headless: true});
  try {
    for (const [width, js] of [[1120, true], [390, true], [1120, false]]) {
      if (await inspect(browser, url, width, js, preview)) process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
}
main().catch(e => { console.error(e.message); process.exitCode = 1; });
