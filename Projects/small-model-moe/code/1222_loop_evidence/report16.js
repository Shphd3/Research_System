// All numbers in the case and rank controls come from the saved measurements.
const byId=k=>document.getElementById(k);
const node=(type,txt,cls)=>{
    const n=document.createElement(type);
    if(txt!=null)n.textContent=txt;
    if(cls)n.className=cls;
    return n;
};
function showTable(box,names,rows) {
    const t=node('table');
    const head=t.createTHead().insertRow();
    names.forEach(label=>{const th=node('th',label);th.scope='col';head.append(th)});
    const body=t.createTBody();
    rows.forEach(r=>{
        const row=body.insertRow();
        r.forEach((v,i)=>{
            const c=node(i?'td':'th',String(v));
            if(!i)c.scope='row';
            row.append(c);
        });
    });
    const wrap=node('div',null,'scroll data active');
    wrap.tabIndex=0;wrap.append(t);box.append(wrap);
}
const fmt=(x,places)=>Number(x).toFixed(places).replace('-','−');
const signed=(x,p=3)=>(Number(x)>0?'+':'')+fmt(x,p);
const pct=(x,p=2)=>fmt(100*x,p)+'%';
function refreshCase(){
    const id=byId('word').value,cache=byId('cache').value;
    const meta=data.meta.find(r=>r.answer===id);
    const rows=data.records.filter(r=>r.answer===id&&r.cache===cache);
    const base=rows.find(r=>r.intervention==='A'),reuse=rows.find(r=>r.intervention==='B');
    byId('sampleIntro').textContent=data.cases[id];
    const quote=meta.slot ? '… '+meta.excerpt.trim().replace(/[.]{3}$/,'').trim()+' … '+meta.context.trim() : meta.excerpt.trim();
    byId('inputText').textContent=quote+' ____';
    const box=byId('sampleScores');box.replaceChildren();
    const s=node('div',null,'metrics');
    for(const [title,val] of [['正确词 · '+meta.answer,'对手 · '+meta.rival],['B → A 正确词概率',pct(reuse.word_p,3)+' → '+pct(base.word_p,3)],['B → A 分差变化',signed(base.margin-reuse.margin,4)]]) {
        const panel=node('div');panel.append(node('span',title),node('b',val));s.append(panel);
    }
    box.append(s);
    const asText=r=>r.top_text.replace(/^['"]|['"]$/g,'').replace(/^\s/,'␣')||r.top_id;
    showTable(box,['替换动作','正确词概率','分差','正确词名次','词表第一'],rows.map(r=>[data.acts[r.intervention],pct(r.word_p,4),signed(r.margin,5),r.rank,asText(r)]));
    box.append(node('p',meta.tag+' / '+meta.index+'　查询索引 '+meta.query+(meta.slot?'　历史索引 '+meta.slot:'')+'　·　␣ 表示词元开头的空格。表中保留实际排名，概率取四位小数。','quiet'));
}
function refreshRank(){
    const basis=byId('basis').value,k=byId('rankN').value;
    const summary=data.rank[basis][k];
    const box=byId('rankResult');box.replaceChildren();
    const panel=node('div',null,'strips');
    const ci=(array,f,p)=>fmt(array[0]*f,p)+' ['+fmt(array[1]*f,p)+', '+fmt(array[2]*f,p)+']';
    [['delta_energy','保住逐词差异能量'],['Denergy','保住读出差异能量'],['recovered','挽回预测增损']].forEach(([metric,label],index)=>{
        const row=node('div',null,'strip');row.append(node('b',label));
        const group=node('div',null,'track');group.setAttribute('aria-hidden','true');
        const v=node('div',null,'bar b'+index);v.style.width=Math.max(0,Math.min(100,100*summary[metric][0]))+'%';
        group.append(v);row.append(group,node('span',ci(summary[metric],100,2)+' %'));panel.append(row);
    });
    box.append(panel);
    box.append(node('p','每头仍需存 '+k+' 个逐词系数。相对原生的损失差为 '+ci(summary.loss,1,6)+' nat/目标。','outcome'));
    box.append(node('p','三项均列均值与 95% 区间。参考线在 90%。横条只画 0–100%，负值或超过 100% 时请读数字。','quiet'));
}
const mib=n=>fmt(n/1048576,4);
function refreshCost(){
    const len=Number(byId('tLen').value),batch=Number(byId('batch').value),b=Number(byId('bytes').value);
    byId('lenOut').textContent=len; byId('batOut').textContent=batch;
    const base=5*512*(len+Math.min(256,len))*b,table=50304*512*b;
    const rows=[['原生',base,0],['存键并恢复',base-512*len*b,4202496],['存写入输入',base-768*len*b,0],['V0 查词表',base-512*len*b+4*len,table],['存输入与查表',base-1280*len*b+4*len,table]];
    const box=byId('money');box.replaceChildren();
    const storage=rows[2][1];
    box.append(node('p','该配置下，存写入输入可把每条序列的常驻缓存从 '+mib(base)+' MiB 降至 '+mib(storage)+' MiB，少 '+pct(1-storage/base,1)+'。这个数字没有计入重算的临时张量。','outcome'));
    showTable(box,['缓存形式','每条 MiB','实例固定 MiB','合计 MiB','总量相对原生'],rows.map(([name,per,shared])=>{
        const v=per*batch+shared;
        return [name,mib(per),mib(shared),mib(v),signed(100*(v/(base*batch)-1),2)+'%'];
    }));
}
function bind(keys,fn){
    keys.forEach(k=>{const o=byId(k);o.addEventListener('input',fn);o.addEventListener('change',fn)});
    fn();
}
bind(['word','cache'],refreshCase);
bind(['basis','rankN'],refreshRank);
bind(['tLen','batch','bytes'],refreshCost);
byId('budgetReset').addEventListener('click',()=>{
    byId('tLen').value=1024; byId('batch').value=1;byId('bytes').value=4;refreshCost();
});
const links=[...document.querySelectorAll('nav a')];
let activeLink;
function toc(){
    const current=links.filter(a=>byId(a.hash.substring(1)).getBoundingClientRect().top<115).pop()||links[0];
    if(current===activeLink)return;
    if(activeLink)activeLink.removeAttribute('aria-current');
    current.setAttribute('aria-current','location');
    activeLink=current;
    const nav=current.parentElement;
    if(current.offsetLeft+current.offsetWidth>nav.scrollLeft+nav.clientWidth||current.offsetLeft<nav.scrollLeft){
        nav.scrollLeft=current.offsetLeft-nav.clientWidth*.25;
    }
}
window.addEventListener('scroll',toc,{passive:true});toc();

