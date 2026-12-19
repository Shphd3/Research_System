'use strict';

const SEEDS = ['1213', '1214', '1215', 'pooled'];
const INK = '#14283f';
const BLUE = '#3657b5';
const GREEN = '#00796f';
const METRICS = [
  'X (%)', 'Xt (%)', 'G (10⁻⁶ nats/token)', 'L (10⁻⁶ nats/token)',
  'KL A − B (10⁻⁶ nats/token)', 'Read MSE A − B',
];

function readRow(rows, seed, round, head) {
  const matches = rows.filter(row => row.seed === seed && row.round === String(round) && row.head === String(head));
  if (matches.length !== 1) throw new Error(`Expected one row for seed ${seed}, round ${round}, head ${head}`);
  return matches[0];
}

function number(row, field) {
  const raw = row[field];
  if (typeof raw !== 'string' || raw.trim() === '' || !Number.isFinite(Number(raw))) {
    throw new Error(`Missing or non-finite ${field} in ${row.seed}/${row.round}/${row.head}`);
  }
  return Number(raw);
}

function depth(rows) {
  const chart = [];
  const blue = BLUE;
  const green = GREEN;
  const line = (a, b, c, d, color, width = 1) => chart.push(
    `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${color}" stroke-width="${width}"/>`);
  const text = (x, y, value, {anchor = 'start', size = 18, weight = 400, fill = INK} = {}) => chart.push(
    `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}" fill="${fill}">${value}</text>`);
  const marker = (x, y, key) => chart.push(key === 'G'
    ? `<circle cx="${x}" cy="${y}" r="5.5" fill="${blue}"/>`
    : `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" rx="1" fill="${green}"/>`);
  const left = value => 96 + value / 3.3 * 274;
  const right = value => 480 + (value + 300) / 700 * 380;
  const rowY = round => 118 + (round - 2) * 49;
  const signedTick = value => value < 0 ? `−${-value}` : value > 0 ? `+${value}` : '0';

  chart.push('<rect width="900" height="425" fill="#ffffff"/>',
    `<rect x="22" y="${rowY(4) - 23}" width="856" height="46" rx="7" fill="#eef3fa"/>`);
  text(36, 43, 'Excess local energy (%)', {size: 21, weight: 700});
  text(480, 43, 'Prediction gain', {size: 21, weight: 700});
  marker(611, 70, 'G');
  text(625, 76, 'G  A − B');
  marker(742, 70, 'L');
  text(756, 76, 'L  C − B');
  for (const value of [0, 1, 2, 3.3]) {
    const x = left(value);
    line(x, 93, x, 348, '#e1e7ef');
    text(x, 374, value, {anchor: 'middle', size: 17});
  }
  for (const value of [-300, -200, -100, 0, 100, 200, 300, 400]) {
    const x = right(value);
    line(x, 93, x, 348, value === 0 ? '#8797ab' : '#e1e7ef', value === 0 ? 1.6 : 1);
    text(x, 374, signedTick(value), {anchor: 'middle', size: 17});
  }
  line(96, 348, 370, 348, '#8797ab');
  line(480, 348, 860, 348, '#8797ab');
  text(670, 405, '10⁻⁶ nats/token   ·   Positive favors B', {anchor: 'middle', size: 17});

  for (let round = 2; round <= 6; round += 1) {
    const row = readRow(rows, 'pooled', round, 'all');
    const y = rowY(round);
    const value = 100 * number(row, 'X');
    if (value < 0 || value > 3.3) throw new Error(`R${round} X lies outside the requested axis`);
    text(37, y + 6, `R${round}`, {weight: round === 4 ? 700 : 400});
    chart.push(`<rect x="${left(0)}" y="${y - 7}" width="${left(value) - left(0)}" height="14" rx="3" fill="#aabce8"/>`);
    chart.push(`<circle cx="${left(value)}" cy="${y}" r="4" fill="${blue}"/>`);
    text(left(value) + 10, y + 6, `${value.toFixed(2)}%`, {size: 17, weight: 700});
    for (const [key, shift, color] of [['G', -8, blue], ['L', 8, green]]) {
      const mean = 1e6 * number(row, key);
      const low = 1e6 * number(row, `${key}_ci95_low`);
      const high = 1e6 * number(row, `${key}_ci95_high`);
      if (low < -300 || high > 400 || low > high || mean < -300 || mean > 400) {
        throw new Error(`R${round} ${key} interval or mean lies outside the requested axis`);
      }
      const py = y + shift;
      chart.push(`<g><title>R${round} ${key} ${mean.toFixed(2)} with 95% interval ${low.toFixed(2)} to ${high.toFixed(2)}</title>`);
      line(right(low), py, right(high), py, color, 2);
      line(right(low), py - 4, right(low), py + 4, color, 1.6);
      line(right(high), py - 4, right(high), py + 4, color, 1.6);
      marker(right(mean), py, key);
      chart.push('</g>');
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="425" viewBox="0 0 900 425" role="img" aria-labelledby="value-depth-title value-depth-desc" font-family="Arial, sans-serif">
<title id="value-depth-title">Local value energy and prediction gain</title>
<desc id="value-depth-desc">Five rounds from the pooled panel. Points and horizontal lines show joint-head means and 95% intervals. Positive gain means lower loss for B.</desc>
${chart.join('\n')}
</svg>`;
}

function explorerData(rows) {
  const bySeed = {};
  const extent = METRICS.map(() => 0);
  for (const seed of SEEDS) {
    const heads = [];
    const joint = [];
    for (let round = 1; round <= 6; round += 1) {
      const group = [];
      for (let head = 1; head <= 8; head += 1) {
        const row = readRow(rows, seed, round, head);
        const get = key => number(row, key);
        const x = 100 * get('X');
        const xt = 100 * get('Xt');
        const nll = ['full', 'A', 'B', 'C'].map(arm => get(`${arm}_nll`));
        const kl = ['A', 'B', 'C'].map(arm => get(`${arm}_kl`));
        const read = ['A', 'B', 'C'].map(arm => get(`read_mse_${arm}`));
        const value = ['A', 'B', 'C'].map(arm => get(`v_mse_${arm}`));
        const gain = ['G', 'L'].map(key => 1e6 * get(key));
        const intervals = seed === 'pooled' ? ['G', 'L'].map(key =>
          ['low', 'high'].map(bound => 1e6 * get(`${key}_ci95_${bound}`))) : null;
        const heat = [x, xt, ...gain, 1e6 * (kl[0] - kl[1]), read[0] - read[1]];
        heat.forEach((entry, i) => { extent[i] = Math.max(extent[i], Math.abs(entry)); });
        group.push({heat, nll, kl, read, value, gain, intervals});
      }
      heads.push(group);
      const row = readRow(rows, seed, round, 'all');
      joint.push(['G', 'L'].map(key => 1e6 * number(row, key)));
    }
    bySeed[seed] = {heads, joint};
  }
  return {bySeed, extent, metrics: METRICS};
}

// Kept self-contained so the identical renderer is used for the static and live views.
function renderExplorer(data, state) {
  const {seed, metric, round, head} = state;
  const {heads, joint} = data.bySeed[seed];
  const extent = data.extent[metric];
  const color = value => {
    const tone = value < 0 ? '191, 93, 38' : '54, 87, 181';
    const opacity = extent === 0 ? 0 : 0.58 * Math.abs(value) / extent;
    return `rgba(${tone}, ${opacity})`;
  };
  const signed = (value, digits = 4) => value === 0 ? '0'
    : `${value < 0 ? '−' : '+'}${Math.abs(value).toPrecision(digits)}`;
  const fixed = value => value.toFixed(7).replace('-', '−');
  const headings = heads[0].map((_, h) => `<th scope="col">H${h + 1}</th>`).join('');
  const heat = heads.map((group, r) => {
    const cells = group.map((cell, h) => {
      const value = cell.heat[metric];
      const active = r === round && h === head;
      const name = `R${r + 1} H${h + 1}`;
      return `<td><button type="button" data-round="${r}" data-head="${h}" aria-pressed="${active}" aria-label="${name} ${signed(value)}" style="background-color:${color(value)}">${signed(value)}</button></td>`;
    }).join('');
    return `<tr><th scope="row">R${r + 1}</th>${cells}</tr>`;
  }).join('');
  const grid = `<table aria-label="${data.metrics[metric]} by round and head"><thead><tr><th scope="col">Round</th>${headings}</tr></thead><tbody>${heat}</tbody></table>`;
  const scale = `<span>Fixed across seeds</span>${[-extent, 0, extent].map(value =>
    `<span class="vx-scale-value" style="background-color:${color(value)}">${signed(value)}</span>`).join('')}`;
  const selected = heads[round][head];
  const tableRow = (name, cells) => `<tr><th scope="row">${name}</th>${cells.map(cell => `<td>${cell}</td>`).join('')}</tr>`;
  const rawRows = tableRow('NLL (nats/token)', selected.nll.map(fixed))
    + tableRow('KL (nats/token)', ['—', ...selected.kl.map(fixed)])
    + tableRow('Read MSE', ['—', ...selected.read.map(fixed)])
    + tableRow('Value MSE', ['—', ...selected.value.map(fixed)]);
  const gainRows = tableRow('Selected head', selected.gain.map(value => signed(value, 6)))
    + (selected.intervals === null ? '' : tableRow('Simultaneous 95% interval', selected.intervals.map(([low, high]) =>
      `${signed(low, 6)} to ${signed(high, 6)}`)))
    + tableRow('Joint intervention', joint[round].map(value => signed(value, 6)));
  const details = `<h3>R${round + 1} H${head + 1} · ${seed === 'pooled' ? 'Pooled' : `Seed ${seed}`}</h3>
<p>X ${signed(selected.heat[0], 6)}% <span class="vx-gap">Xt ${signed(selected.heat[1], 6)}%</span></p>
<div class="vx-scroll" tabindex="0" aria-label="Selected head metrics"><table><thead><tr><th scope="col">Metric</th><th scope="col">Full</th><th scope="col">A</th><th scope="col">B</th><th scope="col">C</th></tr></thead><tbody>${rawRows}</tbody></table></div>
<div class="vx-scroll" tabindex="0" aria-label="Prediction gains"><table><thead><tr><th scope="col">Gain (10⁻⁶ nats/token)</th><th scope="col">G (A − B)</th><th scope="col">L (C − B)</th></tr></thead><tbody>${gainRows}</tbody></table></div>`;
  return {grid, scale, details};
}

function bindExplorer(root, data, render) {
  const initial = {seed: '1213', metric: 0, round: 3, head: 3};
  const state = {...initial};
  const seed = root.querySelector('[data-seed]');
  const metric = root.querySelector('[data-metric]');
  const reset = root.querySelector('[data-reset]');
  const grid = root.querySelector('[data-grid]');
  const scale = root.querySelector('[data-scale]');
  const details = root.querySelector('[data-details]');
  root.dataset.ready = 'true';
  for (const control of [seed, metric, reset]) control.disabled = false;

  function refresh(focus = false, preventScroll = true) {
    const view = render(data, state);
    grid.innerHTML = view.grid;
    scale.innerHTML = view.scale;
    details.innerHTML = view.details;
    if (focus) grid.querySelector(`[data-round="${state.round}"][data-head="${state.head}"]`).focus({preventScroll});
  }

  seed.addEventListener('change', () => { state.seed = seed.value; refresh(); });
  metric.addEventListener('change', () => { state.metric = Number(metric.value); refresh(); });
  reset.addEventListener('click', () => {
    Object.assign(state, initial);
    seed.value = state.seed;
    metric.value = String(state.metric);
    refresh();
  });
  grid.addEventListener('click', event => {
    const cell = event.target.closest('button[data-head]');
    if (!cell) return;
    state.round = Number(cell.dataset.round);
    state.head = Number(cell.dataset.head);
    refresh(true);
  });
  grid.addEventListener('keydown', event => {
    const cell = event.target.closest('button[data-head]');
    const direction = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[event.key];
    if (!cell || !direction) return;
    event.preventDefault();
    state.round = Math.max(0, Math.min(5, Number(cell.dataset.round) + direction[0]));
    state.head = Math.max(0, Math.min(7, Number(cell.dataset.head) + direction[1]));
    refresh(true, false);
  });
}

function explorer(rows) {
  const data = explorerData(rows);
  const initial = renderExplorer(data, {seed: '1213', metric: 0, round: 3, head: 3});
  const body = `<section class="value-explorer" data-value-explorer aria-label="Value intervention explorer">
<style>
.value-explorer{box-sizing:border-box;min-width:0;max-width:100%;width:100%;color:#14283f;background:#fff;font:17px/1.45 Arial,sans-serif}
.value-explorer .vx-controls,.value-explorer .vx-scale{display:flex;flex-wrap:wrap;align-items:center;gap:.6rem 1rem;margin:.6rem 0}
.value-explorer label{display:inline-flex;flex-wrap:wrap;align-items:center;gap:.35rem;max-width:100%}
.value-explorer select,.value-explorer button{box-sizing:border-box;max-width:100%;font:inherit;color:inherit;background:#fff;border:1px solid #a9b7c8;border-radius:4px;padding:.35rem .55rem}
.value-explorer select{min-width:0}
.value-explorer .vx-scale-value{min-width:3.5em;text-align:center;border:1px solid #e1e7ef;border-radius:4px;padding:.15rem .35rem;font-variant-numeric:tabular-nums}
.value-explorer .vx-scroll{min-width:0;max-width:100%;overflow-x:auto;margin:.6rem 0;overscroll-behavior-inline:contain}
.value-explorer table{border-collapse:collapse;width:max-content;min-width:100%;font-variant-numeric:tabular-nums}
.value-explorer th,.value-explorer td{white-space:nowrap;border-bottom:1px solid #e1e7ef;text-align:right;padding:.32rem .62rem}
.value-explorer th:first-child{text-align:left}
.value-explorer [data-grid] td{padding:.18rem}
.value-explorer [data-grid] button{min-width:4.8em;padding:.45rem .32rem;border-color:transparent}
.value-explorer [data-grid] button[aria-pressed="true"]{border-color:#14283f;box-shadow:inset 0 0 0 1px #14283f;font-weight:700}
.value-explorer button:focus-visible,.value-explorer select:focus-visible,.value-explorer .vx-scroll:focus-visible{outline:2px solid #3657b5;outline-offset:-2px}
.value-explorer h3{font-size:20px;margin:.85rem 0 .2rem}
.value-explorer p{margin:.1rem 0 .4rem}
.value-explorer .vx-gap{margin-inline-start:1rem}
</style>
<div class="vx-controls">
<label>Seed <select data-seed disabled>${SEEDS.map(seed => `<option value="${seed}">${seed === 'pooled' ? 'Pooled' : seed}</option>`).join('')}</select></label>
<label>Metric <select data-metric disabled>${METRICS.map((label, i) => `<option value="${i}">${label}</option>`).join('')}</select></label>
<button type="button" data-reset disabled>Reset</button>
</div>
<div class="vx-scale" data-scale>${initial.scale}</div>
<div class="vx-scroll" data-grid tabindex="0" aria-label="Head heatmap">${initial.grid}</div>
<div data-details aria-live="polite">${initial.details}</div>
</section>`;
  const encoded = JSON.stringify(data).replace(/</g, '\\u003c');
  const script = `(() => {
  const data = ${encoded};
  const render = ${renderExplorer.toString()};
  const bind = ${bindExplorer.toString()};
  function mount() {
    const root = document.querySelector('[data-value-explorer]:not([data-ready])');
    if (root) bind(root, data, render);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, {once: true});
  else mount();
})();`;
  return {body, script};
}

module.exports = {depth, explorer};
