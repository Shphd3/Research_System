const {page}=require(process.cwd()+'/.agents/skills/visual-research-explanation/scripts/report.cjs');
const fs=require('fs');
const body=fs.readFileSync(process.env.TW_OUT+'/body.html','utf8');
const script=`
const el=id=>document.getElementById(id);
const choose=()=>document.querySelectorAll('.panel').forEach((d,i)=>d.hidden=i!==el('pick').selectedIndex);
el('pick').onchange=choose;
el('first').onclick=()=>{el('pick').selectedIndex=0;choose()};
choose();el('switch').hidden=false;
const draw=()=>{const x=+el('delta').value;
el('answer').textContent='剩余 '+x.toFixed(4)+'，恢复 '+(100*(1-x/.02)).toFixed(1)+'%。'+(x<=.001?'两项点估计都通过。':x<=.002?'仅恢复比例达到目标。':'两项均未通过。')};
el('delta').oninput=draw;el('demo').onreset=()=>setTimeout(draw,0);draw();el('demo').hidden=false;
`;
const css=`
main{width:min(100% - 2rem,56rem)}p{max-width:49em}h1{letter-spacing:-.02em}header{border-top:5px solid #12665c;padding-top:1rem}
nav{display:flex;flex-wrap:wrap;gap:.4rem 1.2rem}a,strong,.eyebrow{color:#006b60}.eyebrow{font-weight:700}.lead{font-size:1.13rem}.meta,.note{color:#536579;font-size:.94rem}h2{color:#184675}
table{font-size:.94rem;line-height:1.55;width:100%}th{background:#edf3f7}th,td{min-width:7rem;padding:.62rem .55rem}tr>td:first-child{font-weight:600}
.panel td,.panel th{white-space:nowrap;min-width:auto}.formula,form,blockquote{background:#eaf5f3;border-left:4px solid #007668;padding:.8rem 1rem;margin:1rem 0}
blockquote{font-family:Georgia,serif;font-size:1.15rem}blockquote b{color:#ac441c}.formula{font-weight:600}.scroll>svg{min-width:775px}svg text{font-family:Arial,sans-serif}figcaption{margin-bottom:1rem}
@media(max-width:700px){figure:before{content:"左右滑动看全图";font-size:.84rem;color:var(--muted)}}
`;
fs.writeFileSync(process.env.TW_FIG+'/index.html',page({title:'H18 · 最后一次 KV 写入，值得等到 L7 吗？',body,script,css}));
