const fs=require('node:fs'),path=require('node:path');
const {page,json}=require(process.cwd()+'/.agents/skills/visual-research-explanation/scripts/report.cjs');
const d=path.resolve(__dirname,'../../../../daily_research_reports/1215/rank_results');
function read(name){
 const lines=fs.readFileSync(d+'/'+name+'.csv','utf8').trim().split(/\r?\n/),keys=lines.shift().split(',');
 return lines.map(s=>{const a=s.split(',');if(a.length!==keys.length)throw Error(name);return Object.fromEntries(a.map((v,i)=>[keys[i],v!==''&&Number.isFinite(+v)?+v:v]));});
}
const blocks=['Q','K','V','O'];
const figureData={conflict:read('conflict'),ranks:read('boundaries').filter(x=>x.model===4&&[1,4].includes(x.loop)),qa:read('qa').filter(x=>x.contrast==='delete'),town:read('town_summary'),phase:read('phase'),cost:read('e95')};
const save=(f,s)=>fs.writeFileSync(d+'/'+f,s);
function make({conflict,ranks,qa,town,phase,cost}){
 const letters=['Q','K','V','O'],labels=['F','E','S','T','RND'],ink='#172b40',gray='#4a6476',blue='#176394',rust='#a1471d',paper='#e7eef1';
 const txt=(x,y,t,col=ink,fs=17,a='start',w=450)=>`<text x="${x}" y="${y}" font-size="${fs}" font-weight="${w}" text-anchor="${a}" fill="${col}">${t}</text>`;
 const line=(a,b,c,d,col=paper,w=1)=>`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${col}" stroke-width="${w}"/>`;
 const box=(x,y,w,h,col)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="2" fill="${col}"/>`;
 const dot=(x,y,c)=>`<circle cx="${x}" cy="${y}" r="6" fill="${c}"/>`;
 const wrap=(cap,h,parts)=>`<svg viewBox="0 0 700 ${h}" width="700" height="${h}" role="img" aria-label="${cap}" xmlns="http://www.w3.org/2000/svg" font-family="Noto Sans CJK SC, sans-serif"><title>${cap}</title>${box(0,0,700,h,'white')}${parts.join('')}</svg>`;
 function conflictFig(start){
   const cap=start==='all'?'学习其他镇的同职业规则，例外损失增加多少？':'只看原来答对的题';
   const ar=[txt(15,29,cap,ink,22,'start',700),txt(15,60,'横轴为例外物品损失的变化，单位为千分之一 nat。越靠右，损伤越大。',gray,17)];
   const x=v=>131+v*(start==='all'?177:708),step=start==='all'?.5:.125;
   for(let i=0;i<=5;i++){const a=i*step;ar.push(line(x(a),108,x(a),319,i===0?'#80919f':paper),txt(x(a),345,a.toFixed(start==='all'?1:3),gray,15,'middle'));}
   ar.push(dot(110,88,blue),txt(126,94,'换成其他职业',blue),dot(328,88,rust),txt(344,94,'沿用同一职业',rust),txt(674,94,'同职业损伤更大',ink,16,'end'));
   letters.forEach((b,j)=>{
     const r=conflict.find(z=>z.seed==='pool'&&z.start===start&&z.block===b),a=r.delta*1000,c=r.delta_other*1000,y=130+j*55;
     ar.push(txt(15,y+6,b,ink,20,'start',700),line(x(c),y,x(a),y,'#94aab7',3),dot(x(c),y,blue),dot(x(a),y,rust),txt(x(c)-11,y+6,c.toFixed(3),blue,16,'end'),txt(x(a)+11,y+6,a.toFixed(3),rust,16),txt(673,y+6,r.n_rules_more_harm+' / '+r.rules,ink,17,'end',600));
   });
   ar.push(txt(15,378,'右侧按规则计数，先在每条规则内平均可用措辞。每块均单独做一次局部更新。',gray,16));
   return wrap(cap,396,ar);
 }
 function rankFig(p,tol,g){
   const name={all:'整体',high:'高频',low:'低频',middle:'中频'}[g];
   const cap=`同一权重，保住${name}预测需要几维？`;
   const a=[txt(15,30,cap,ink,22,'start',700),txt(15,62,`${p?'复核面板 B':'原面板 A'} · 容许平均新增损失 ${tol.toFixed(3)} nat · 每次只动一个块的一轮`,gray,17)];
   const x=k=>68+k*.55;
   for(const k of [0,128,256,384,512,640,768,896,1024])a.push(line(x(k),116,x(k),402),txt(x(k),427,k,gray,16,'middle'));
   a.push(box(64,84,24,14,blue),txt(98,97,'第 1 轮',blue),box(198,84,24,14,rust),txt(232,97,'第 4 轮',rust),txt(660,97,'短线表示配对重抽范围',gray,16,'end'));
   letters.forEach((b,i)=>{
    const y=143+i*73;
    a.push(txt(18,y+6,b,ink,21,'start',700));
    [1,4].forEach((t,j)=>{
      const r=ranks.find(z=>z.panel===p&&z.tol===tol&&z.group===g&&z.loop===t&&z.block===b),c=j?rust:blue;
      const pos=y+(j?13:-13);
      a.push(box(x(0),pos-8,x(r.k)-x(0),16,c),txt(Math.max(x(r.k),x(r.boot_hi))+9,pos+6,r.k,c,17,'start',650));
      if(r.boot_lo!==r.boot_hi)a.push(line(x(r.boot_lo),pos,x(r.boot_hi),pos,ink,2),...[r.boot_lo,r.boot_hi].map(k=>line(x(k),pos-5,x(k),pos+5,ink,2)));
    });
   });
   a.push(txt(15,460,'横轴为保留的奇异方向数。数字是实测档位中，此档及以上都过线的最小值。',gray,16));
   return wrap(cap,477,a);
 }
 function table(head,rows){
    return '<div class="scroll"><table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
 }
 function qaTab(b,split){
    const x=qa.filter(r=>r.split===split);
    return table(['删掉的 8 对','问答 ΔL','四次答对','复制 ΔL','四次答对'],['base',...labels].map(l=>{
      const cells=[l==='base'?'完整':l==='RND'?'随机':l];
      for(const kind of ['qa','copy']){
        const v=x.find(r=>r.name===(l==='base'?l:b+l)&&r.task===kind);
        cells.push(l==='base'?'—':(v.delta>0?'+':'')+v.delta.toFixed(4),v.correct+' / '+v.facts);
      }
      return cells;
    }));
 }
 function details(b){
   return table(['候选','常规 ΔL','例外 ΔL','例外正确率','等长随机 ΔL'],labels.map(k=>{
     const rs=town.filter(x=>x.block===b&&x.name===k&&x.template==='seen');
     const q=rs.find(x=>x.ctrl==='delete'&&x.group==='exception'),r=rs.find(x=>x.ctrl==='rand'&&x.group==='exception');
     return [k==='RND'?'随机':k,rs.find(x=>x.ctrl==='delete'&&x.group==='ordinary').delta.toFixed(5),q.delta.toFixed(3),(q.acc*100).toFixed(1)+'%',r?r.delta.toFixed(3):'—'];
   }));
 }
 function phaseTab(panel){
   return table(['块和轮次','输出有效秩','输出改动','截断 ΔL','等幅随机 ΔL','固定 10% ΔL'],letters.flatMap(b=>[1,4].map(t=>{
     const r=phase.find(q=>q.panel===panel&&q.block===b&&q.loop===t);
     const find=tag=>cost.find(q=>q.panel===panel&&q.block===b&&q.loop===t&&q.ctrl===tag);
     return [b+' · '+t,r.centered_erank.toFixed(1),(r.mean_relative*100).toFixed(1)+'%',find('cut').all.toFixed(4),find('rand_mean').all.toFixed(4),r.all.toFixed(4)];
   })));
 }
 return {conflictFig,rankFig,table,qaTab,details,phaseTab};
}
const render=make(figureData);
const a=render.conflictFig('all'),r=render.rankFig(1,.010,'all');
save('01-conflict.svg',a);save('02-loop.svg',r);
module.exports={render,make,save,page,json,figureData,blocks,a,r};

