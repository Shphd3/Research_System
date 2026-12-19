// Build a single local HTML file from trusted markup. No browser-side TeX dependency.
const fs = require('node:fs');
const path = require('node:path');

const paths = [__dirname, process.cwd(), '/data/250010109/tools/markdown-pdf'];
const read = name => fs.readFileSync(name, 'utf8');

function escape(value) {
  const entities = {'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'};
  return String(value).replace(/[&<>"']/g, c => entities[c]);
}

// Inside <script>, raw '<' can end the script even inside a quoted JSON string.
function json(value) {
  return JSON.stringify(value, (key, item) => {
    if (typeof item === 'number' && !Number.isFinite(item)) {
      throw new Error('Non-finite number at ' + key + '. Mark missing observations explicitly.');
    }
    return item;
  }).replaceAll('<', '\\u003c');
}

function tex(latex, displayMode = false) {
  const katex = require(require.resolve('katex', {paths}));
  return katex.renderToString(latex, {displayMode, trust: false, throwOnError: true});
}

function mathStyles() {
  const dist = path.dirname(require.resolve('katex', {paths}));
  const license = read(path.join(dist, '..', 'LICENSE'));
  const css = read(path.join(dist, 'katex.min.css')).replace(
    /src:url\(fonts\/([a-zA-Z0-9_-]+\.woff2)\)[^;}]+/g, (_, file) => {
      const font = fs.readFileSync(path.join(dist, 'fonts', file)).toString('base64');
      return 'src:url(data:font/woff2;base64,' + font + ') format("woff2")';
    });
  if (/url\((?!data:)/.test(css)) throw new Error('KaTeX has unbundled fonts');
  return '/* ' + license + ' */\n' + css;
}

function page({title, body, css = '', script = '', lang = 'zh-CN'}) {
  if (!title || !body) throw new Error('Provide title and body');
  const math = body.includes('class="katex') ? mathStyles() : '';
  const theme = read(path.join(__dirname, '../assets/reading.css'));
  return [
    '<!doctype html><html lang="' + escape(lang) + '"><head><meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width, initial-scale=1">',
    '<title>' + escape(title) + '</title><style>', math, theme, css, '</style></head>',
    '<body><main>', body, '</main>', script ? '<script>' + script + '</script>' : '', '</body></html>'
  ].join('\n');
}

module.exports = {page, tex, escape, json};
