'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const puppeteer = require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');

const DIR = __dirname;
const URL = pathToFileURL(path.join(DIR, 'index.html')).href;
const CHROME = '/data/250010109/tools/markdown-pdf/chrome';
const widths = [1120, 390];

async function verifyReadme() {
  const readme = await fs.readFile(path.join(DIR, 'README.md'), 'utf8');
  const targets = [...readme.matchAll(/\]\((?:<([^>]+)>|([^\s)]+))\)/gu)]
    .map(match => decodeURIComponent(match[1] ?? match[2]));
  for (const required of ['index.html', 'plotted.csv', 'examples.json', 'sources.json',
    'log.md', 'nested_probe.md', 'synthetic_structure.md', '12_14_unet_moe_anchor.md',
    'plotting.py', 'charts.py', 'zh.svg', 'related.md', 'render_meeting.py', 'verify_meeting.cjs']) {
    assert(targets.some(target => path.basename(target) === required), required);
  }
  assert(targets.includes('figures/ss3_swap.svg'));
  for (const target of new Set(targets)) {
    assert((await fs.stat(path.resolve(DIR, target))).isFile(), target);
  }
  return targets.length;
}

async function verifyPage(browser, width, javascript) {
  const page = await browser.newPage();
  const refused = [];
  const errors = [];
  try {
    await page.setViewport({width, height: 900, deviceScaleFactor: 1});
    await page.setJavaScriptEnabled(javascript);
    await page.setOfflineMode(true);
    await page.setRequestInterception(true);
    page.on('request', request => {
      const url = request.url();
      if ((request.isNavigationRequest() && url === URL) || url.startsWith('data:')) {
        return request.continue();
      }
      refused.push(url);
      return request.abort();
    });
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(URL, {waitUntil: 'load'});
    const result = await page.evaluate(async ({javascript, width}) => {
      function check(condition, label) {
        if (!condition) throw new Error(label);
      }
      await document.fonts.ready;
      check(document.title === '学过的预测能否帮上新题', '标题');
      check(document.documentElement.scrollWidth <= width, '页面横向溢出');
      check(document.fonts.check('18px FigureHan', '预测'), '中文字体未加载');
      check([...document.fonts].some(font => font.family.replaceAll('"', '') === 'FigureHan' &&
        font.status === 'loaded'), '缺少已加载的内嵌中文字体');
      const anchors = [...document.querySelectorAll('a[href]')];
      const nav = [...document.querySelectorAll('nav a[href]')];
      const requiredNav = [['purpose', '目的'], ['results', '结论'], ['hypotheses', '假设'],
        ['analysis', '分析'], ['tables', '组别表'], ['observed', '切换句子'],
        ['synthetic', '切换条件'], ['frozen', '交换功能']];
      for (const [id, label] of requiredNav) {
        check(nav.some(link => link.getAttribute('href') === `#${id}` && link.textContent === label),
          `目录链接缺失 ${id}`);
      }
      check(nav.some(link => link.getAttribute('href') === '#extra') ===
        Boolean(document.getElementById('extra')), '后续补充目录与正文不一致');
      for (const anchor of anchors) {
        const href = anchor.getAttribute('href');
        check(href.startsWith('#') && document.getElementById(href.slice(1)), `无效网页链接 ${href}`);
      }
      const figures = [...document.querySelectorAll('figure svg')];
      check(figures.length >= 13 && figures.every(svg => svg.hasAttribute('viewBox')), '图或 viewBox 缺失');
      check(document.querySelector('#fig-switch').nextElementSibling.id === 'fig-ss3_swap', '互换图位置');
      const diagram = document.querySelector('figure img');
      check(diagram.complete && diagram.naturalWidth > 0 &&
        diagram.getAttribute('src').startsWith('data:image/svg+xml;base64,'), '分析图未内嵌');
      if (width === 390) {
        const scroller = figures[0].parentElement;
        check(scroller.scrollWidth > scroller.clientWidth && scroller.tabIndex === 0, '手机图无法横滑');
        check(getComputedStyle(scroller.previousElementSibling).display !== 'none', '横滑提示缺失');
      }
      check(document.querySelector('details summary').textContent === '一分钟讲稿', '讲稿折叠缺失');
      check(document.querySelectorAll('table').length === 2, '组别表缺失');

      const evidence = JSON.parse(document.querySelector('#meeting-evidence').textContent);
      const pairs = ['01', '02', '03', '12', '13', '23'];
      const cells = ['c0n0', 'c1n0', 'c0n1', 'c1n1'];
      const arms = ['serial_cap', 'flat0', 'flat'];
      const exposures = ['old', 'x1', 'x2', 'x4', 'x8', 'x16', 'review'];
      const fmt = (number, digits) => number.toFixed(digits).replace('-', '−');
      const pct = number => `${fmt(number * 100, 2)}%`;
      function observed(index) {
        const row = evidence.observed[index];
        const diff = row.nll[row.select.nested] - row.nll[row.select.additive];
        const values = {
          sentence: `${row.prefix} ${row.word}`, g: row.G ? '是' : '否',
          additive: pairs[row.select.additive], nested: pairs[row.select.nested],
          native: pairs[row.select.native], difference: (diff >= 0 ? '+' : '') + fmt(diff, 5),
        };
        pairs.forEach((pair, i) => { values[`pair_${pair}`] = fmt(row.nll[i], 5); });
        return values;
      }
      function synthetic(cell, arm, exposure) {
        const row = evidence.synthetic[cell];
        const choice = row.out[arm][exposure];
        const fields = {old: row.old, demo_2: row.demos[0], demo_17: row.demos[1],
          prediction: choice.prediction, gold_probability: pct(choice.gold_probability),
          selected: JSON.stringify(choice.selected), step: choice.step};
        if (arm === 'serial_cap') fields.coarse_prediction = choice.coarse_prediction;
        return fields;
      }
      function frozen(i, j) {
        const {sources, outcomes, revision_mass: revisionMass} = evidence.frozen;
        const source = sources[i];
        const final = outcomes[i][j].final;
        return {first: source.predicted, amber: pct(source.probability_of_intermediate),
          revision_mass: pct(revisionMass), prediction: final.prediction,
          gold_probability: pct(final.gold_probability)};
      }
      function testWidget(id, axes, defaults, expected) {
        const widget = document.querySelector(`[data-widget="${id}"]`);
        const controls = [...widget.querySelectorAll('select')];
        check(controls.length === axes.length, `${id} 控件数`);
        check(widget.querySelector('fieldset').disabled === !javascript, `${id} 控件启用态`);
        for (const [i, control] of controls.entries()) {
          const values = [...control.options].map(option => option.value);
          check(JSON.stringify(values) === JSON.stringify(axes[i]), `${id} 控件选项`);
          check(control.value === defaults[i], `${id} 默认控件值`);
        }
        function readState(keys) {
          const shown = [...widget.querySelectorAll('[data-state]:not([hidden])')];
          const key = keys.join('/');
          check(shown.length === 1 && shown[0].dataset.state === key, `${id} ${key} 显示组合`);
          const nodes = [...shown[0].querySelectorAll('[data-field]')];
          const fields = expected(...keys);
          check(nodes.length === Object.keys(fields).length, `${id} ${key} 字段数`);
          const seen = new Set();
          for (const node of nodes) {
            const field = node.dataset.field;
            check(Object.hasOwn(fields, field) && !seen.has(field) &&
              node.textContent === String(fields[field]), `${id} ${key} ${field} 读数`);
            seen.add(field);
          }
        }
        readState(defaults);
        if (!javascript) return 1;
        let count = 0;
        function visit(keys) {
          if (keys.length === axes.length) {
            controls.forEach((control, i) => {
              control.value = keys[i];
              control.dispatchEvent(new Event('change', {bubbles: true}));
            });
            readState(keys);
            count++;
          } else {
            for (const value of axes[keys.length]) visit([...keys, value]);
          }
        }
        visit([]);
        controls.forEach((control, i) => {
          control.value = defaults[i];
          control.dispatchEvent(new Event('change', {bubbles: true}));
        });
        readState(defaults);
        return count;
      }
      const indexes = n => Array.from({length: n}, (_, i) => String(i));
      check(evidence.observed.length === 2 && evidence.frozen.sources.length === 5 &&
        evidence.frozen.conditions.length === 17, '案例数量');
      const cases = {
        observed: testWidget('observed', [indexes(2)], ['0'], observed),
        synthetic: testWidget('synthetic', [cells, arms, exposures], ['c1n1', 'serial_cap', 'x16'], synthetic),
        frozen: testWidget('frozen', [indexes(5), indexes(17)], ['0', '0'], frozen),
      };
      check(document.documentElement.scrollWidth <= width, '切换后页面横向溢出');
      return {width, javascript, cases, figures: figures.length, anchors: anchors.length};
    }, {javascript, width});
    assert.deepEqual(refused, [], 'offline page requested additional resources');
    assert.deepEqual(errors, [], 'uncaught browser errors');
    if (width === 1120 && javascript) await page.screenshot({path: path.join(DIR, 'browser.png')});
    return result;
  } finally {
    await page.close();
  }
}

async function main() {
  const readmeLinks = await verifyReadme();
  const browser = await puppeteer.launch({executablePath: CHROME, args: ['--no-sandbox']});
  try {
    const viewports = [];
    for (const width of widths) {
      for (const javascript of [true, false]) {
        viewports.push(await verifyPage(browser, width, javascript));
      }
    }
    await fs.writeFile(path.join(DIR, 'verification.json'),
      JSON.stringify({readmeLinks, browser: await browser.version(), viewports}, null, 2) + '\n');
  } finally {
    await browser.close();
  }
}

main();
