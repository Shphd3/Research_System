// Build only from trusted project code and the frozen report table.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {page, tex, json} = require(process.cwd() + '/.agents/skills/visual-research-explanation/scripts/report.cjs');
const [runtime, dest] = process.argv.slice(2);
const read = (dir,file) => fs.readFileSync(path.join(dir,file),'utf8');
const material=JSON.parse(read(runtime,'ui.json'));
const raw=read(runtime,'report-body.html');
const body=raw.replace(/@@([\s\S]*?)@@/g,(_,expr)=>'<div class="math" tabindex="0">'+tex(expr.trim(),true)+'</div>')
              .replace(/§([^§]*?)§/g,(_,expr)=>tex(expr.trim()));
if (body.includes('@@') || body.includes('§')) throw new Error("Unrendered math");
const script="(()=>{'use strict';const data="+json(material)+";\n"+read(__dirname,'report16.js')+"\n})();";
const rendered=page({title:'共享同一份 KV 后，再算一轮增加了什么？ | 恒杰 V7 Base · H16',body,script,css:read(__dirname,'report16.css')});
const target=path.join(dest,'index.html');
fs.writeFileSync(target+'.tmp',rendered);
fs.renameSync(target+'.tmp',target);
console.log('HTML',target, fs.statSync(target).size, 'bytes');

