# 独立的交互讲解

对话里先答问题，网页承载需要来回比较的部分。首屏放结论、问题和最有解释力的对照。长推导、逐项数值和出处可展开。每个控件对应一个可以预测的变化。在图旁标出固定量、单位和当前值。提供初始态与重置，键盘可操作，关掉脚本也能读到核心结果。

需要参考成品时，在浏览器打开[位置找对了，为什么还会答错？](../../../../daily_research_reports/1212/attention_readout/index.html)。要复用窄屏布局、算例或实测切换，按需查看[生成脚本](../../../../daily_research_reports/1212/attention_readout/build.cjs)。避免把内嵌字体读进对话。

## 生成

交付一个能通过 `file://` 打开的 HTML。嵌入 SVG、必要数据、样式、脚本和排好的公式。避免依赖 CDN、本地服务、相邻文件和联网字体。出处可列原记录、字段、版本和复算方法。只嵌入回答问题所需的数据。正式报告的独立 SVG 与内嵌图共用同一来源。遵守[交付路径](../../../../AGENTS.md#persistent-deliverables)，显式指定的试用或隔离测试目录除外。

可用 [report.cjs](../scripts/report.cjs) 生成页面。下例在仓库根运行，`REPORT` 指向本次输出路径。先写入静态内容，再用脚本更新图上相同的量。

```js
const fs = require('node:fs');
const {page, tex, escape, json} = require(process.cwd() + '/.agents/skills/visual-research-explanation/scripts/report.cjs');
const title = '只把分子翻倍，比值怎样变？';
const body = `<h1>${escape(title)}</h1><p>分母固定时，比值翻倍。</p>
<p>数学算例　${tex(String.raw`\frac{2}{4}=0.5`)}。</p>
<form hidden><label>分子 <input type="range" min="0" max="8" value="2"></label>
<output>0.5</output> <button type="reset">复原</button></form>`;
const script = `
  const form = document.querySelector('form');
  form.hidden = false;
  const show = () => form.querySelector('output').value = form.querySelector('input').value / 4;
  form.oninput = show;
  form.onreset = event => {
    event.preventDefault();
    const input = form.querySelector('input');
    input.value = input.defaultValue;
    show();
  };
`;
fs.writeFileSync(process.env.REPORT, page({title, body, script}), {flag: 'wx'});
```

示例只演示接口。真实讲解按问题设计。用 `tex(latex, true)` 排独行公式。构建时使用 KaTeX，保留 LaTeX 源、MathML 和内嵌字体。样式可通过 `css` 扩展[基础样式](../assets/reading.css)。宽图优先分步展示，必要时把图放进有阅读提示的 `.scroll` 区域。给 SVG 添加可读标题、描述和唯一 ID。文字插入 HTML 用 `escape(value)`，脚本中的数据用 `json(data)` 序列化。只执行自己审阅过的脚本。

## 验收

```bash
node .agents/skills/visual-research-explanation/scripts/check-report.cjs "$REPORT" /tmp/reading-preview
```

[检查脚本](../scripts/check-report.cjs) 在宽屏、窄屏和关闭脚本时加载本地文件，阻断其他文件和网络请求。第二个参数可省略，提供时保存两张供检查的截图。这里的 Node 工具优先使用可解析的本地依赖，也查找挂载盘的 `tools/markdown-pdf`。其他环境可提供 `katex`、`puppeteer-core` 和 `CHROME_BIN` 或用等效的本地工具。

对照总图数与初始可见图数，留意缩放后的最小字号。打开截图检查上下标缺字、标注压住邻柱、箭头与读数是否清楚。再实际切换控件，核对起点、边界和复原后的图形、数值与说明。用原数据或独立计算复核，尤其检查换分组后分母是否更新。脚本通过只说明初始渲染检查通过。没检查的部分按实说明。
