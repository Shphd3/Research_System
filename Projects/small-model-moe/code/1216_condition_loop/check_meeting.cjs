// Read the self-contained report without network. Verify switches against the embedded pilot records.
const fs=require('fs'),path=require('path');
const {pathToFileURL}=require('url');
const runtime=process.env.CHROME_ROOT||'/data/250010109/tools/markdown-pdf';
const puppeteer=require(require.resolve('puppeteer-core',{paths:[runtime,process.cwd()]}));
const file=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]),final=process.argv.includes('--final');
fs.mkdirSync(out,{recursive:true});
const url=pathToFileURL(file).href;
async function test(browser,w){
 const page=await browser.newPage(),errors=[],screens=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url().slice(0,70))});
 await page.setViewport({width:w,height:920});
 await page.setOfflineMode(true);
 await page.goto(url,{waitUntil:'load'});await page.evaluate(()=>document.fonts.ready);
 const pages=await page.evaluate(()=>[...document.querySelectorAll('nav a')].map(b=>b.hash.slice(1)));
 async function visit(key){
  await page.evaluate(k=>{location.hash=k;activeTab()},key);
  await page.waitForFunction(k=>!document.getElementById(k).hidden,{},key);
 }
 async function screenshot(img){const target=path.join(out,img+'-'+w+'.png');await page.screenshot({path:target});screens.push(target)}
 for(const id of pages){
  await visit(id);
  const issues=await page.evaluate(id=>{
   const data=[],q=document.getElementById(id);
   if(document.body.scrollWidth>window.innerWidth+1)data.push(id+' page overflows by '+(document.body.scrollWidth-window.innerWidth));
   if(q.innerText.includes('undefined')||q.innerText.includes('[object Object]')||q.innerText.includes('NaN'))data.push(id+' bad text');
   if(document.querySelectorAll('section[data-view]:not([hidden])').length!==1)data.push('wrong active section');
   for(const svg of q.querySelectorAll('svg')){
     if(!svg.getClientRects().length)continue;
     const a=svg.getBoundingClientRect();
     for(const label of svg.querySelectorAll('text')){
      const b=label.getBoundingClientRect();if(!b.width)continue;
      if(b.left<a.left-1||b.right>a.right+1||b.top<a.top-1||b.bottom>a.bottom+1)data.push(id+' clipped '+label.textContent.slice(0,35))
     }
   }
   for(const f of q.querySelectorAll('figure')){
    if(!f.querySelector('svg')||f.querySelectorAll('button[data-art]').length!==2)data.push('figure missing downloads');
    if(f.previousElementSibling?.tagName!=='H3')data.push('figure lacks headline '+f.innerText.slice(0,25));
   }
   return data;
  },id);
  errors.push(...issues);
  if(w===1280||id==='talk'||id==='phase'||id==='change'||id==='failure')await screenshot(id)
 }
 const stats=await page.evaluate(final=>{
   const assert=(b,m)=>{if(!b)throw Error(m)};
   const set=(k,v)=>{let a=$(k);a.value=String(v);a.dispatchEvent(new Event('change',{bubbles:true}))};
   const counts={tabs:0,sources:0,questions:0,counterfactuals:0,position:0,curves:0,acquisition:0,crossed:0,files:0};
   for(const k of Object.keys(payload.svg)){
     assert(payload.svg[k].includes('<svg')&&payload.csv[k].split('\n').length>3,k+' source absent');
     counts.sources++
   }
   counts.tabs=document.querySelectorAll('nav a').length;
   const bad=s=>/(undefined|NaN|\[object Object\])/.test(s);
   const len=o=>Object.keys(o).length;
   if(final)assert(len(payload.tables)===3&&len(payload.rules)===4&&payload.changes.Both.length===12,'final assets');
if(final){
     assert(payload.failure.tokens.length===128,'snapshots');counts.lossSources=0;counts.params=0;counts.timestamps=0;
     location.hash='failure';activeTab();
     for(const opt of $('break-case').options){
       const seed=Number(opt.value);set('break-case',seed);
       const w=payload.failure.tokens.filter(e=>e.world===seed);
       const snap=payload.failure.timeline.filter(e=>e.world===seed);
       const mixes=payload.failure.mix.filter(e=>e.world===seed);
       for(let i=1;i<=14;i++){
          $('break-words').children[i-1].click();
          const row=w.find(r=>r.source==='only'&&r.position===i);
          const cell=$('break-show').querySelectorAll('tbody tr')[1].querySelectorAll('td');
          assert(+cell[1].textContent===row.old&&cell[2].textContent===row.old_ce.toFixed(4),'loss source');
          counts.lossSources++
       }
       for(let i=0;i<16;i++){
         const b=[...$('break-flags').querySelectorAll('input')];
         b.forEach((e,k)=>e.checked=Boolean(i&(1<<k)));b[0].dispatchEvent(new Event('change'));
         const row=$('break-mix').querySelectorAll('tbody tr')[1].querySelectorAll('td');
         assert(+row[1].innerText===mixes[i].old&&row[2].innerText===mixes[i].old_ce.toFixed(4),'update combination');
         counts.params++
       }
       for(let i=0;i<=168;i++){
         $('break-time').value=i;$('break-time').dispatchEvent(new Event('input'));
         assert($('break-snap').textContent.includes(snap[i].old_ce.toFixed(4)),'step');counts.timestamps++
       }
     }
     assert(payload.phase&&len(payload.phase)===3,'calibration panel');
     location.hash='phase';activeTab();counts.calibration=0;
     for(const [cohort,models] of Object.entries(payload.phase)){
       set('clock-set',cohort);
       for(const [n,w] of models.entries()){
         set('clock-model',n);
         assert($('clock-fit').innerText.includes('锁定第 '+w.choice+' 轮'),'picked on regular');
         for(const i of [0,1,8,9]){
           set('clock-question',i);
           const q=w.answers[i];
           for(const [a,b] of [[1,1],[8,1],[8,8],[1,8]]){
             $('dir-'+a+'-'+b).click();
             const word=k=>k===1?'item':'branch';
             const cells=[...$('clock-result').querySelectorAll('tbody tr')];
             assert(cells[0].lastElementChild.textContent===w.answers[i^a^b].answer,'expected target');
             for(let z=2;z<=3;z++){
               const t='r'+z+'_';
               const expected=['K_addr_'+word(a),'V_code_'+word(b),'double_'+word(a)+'_'+word(b)];
               const actual=[...cells[z-1].querySelectorAll('b')].map(x=>x.textContent);
               assert(expected.every((key,j)=>q.result[t+key]===actual[j]),'timing controls');
               counts.calibration++
             }
           }
         }
       }
     }
   }

   location.hash='words';activeTab();
   for(const [task,run] of Object.entries(payload.tables)){
      set('task',task);
      for(const [i,world] of run.worlds.entries()){
        set('seed',i);
        assert($('case-provenance').textContent.includes(String(world.world)),'world');
        for(const opt of $('base-question').options){
          const n=+opt.value;set('base-question',n);
          const q=world.queries[n];counts.questions++;
          if(task==='e13'||task==='e15'){
             assert(!$('crossed').hidden&&$('crossed-choices').querySelectorAll('td').length===9,'crossed view');
             assert($('crossed-answer').textContent.endsWith(q.crossed.double_branch_item+'。'),'crossed answer');
             assert(!bad($('crossed').innerText),'crossed values');counts.crossed+=9
          }
          for(const k of Object.keys(q.switch)){
            $('mode-'+k).click();$('set-0').click();
            for(let j=0,last=0;j<16;j++){
              let t=j^(j>>1);
              if(t!==last)$('loop-'+Math.log2(t^last)).click();
              last=t;
              assert($('answer').querySelector('strong').textContent===q.switch[k][t],'round '+k+' '+t);
              counts.counterfactuals++
            }
          }
        }
      }
    }
    location.hash='change';activeTab();
    for(const [key,seeds] of Object.entries(payload.changes)){
      set('move-model',key);
      for(const [i,w] of seeds.entries()){
        set('move-world',i);
        for(const [j,q] of w.queries.entries()){
          for(const [key,vals] of Object.entries(q.moves))for(const data of vals)assert(Number.isInteger(data.hits)&&data.hits>=0&&data.hits<=16,'random');
          {
            set('move-source',j);
            for(const [k,values] of Object.entries(q.moves)){
              $('move-'+k).click();
              for(const n of [0,1]){
                $('cut-'+n).click();
                const raw=$('move-answer').querySelectorAll('strong');
                assert(raw[0].textContent===w.queries[j^Number(k)].answer&&raw[1].textContent===values[n].actual,'semantic '+k);
                const comparison=[...$('move-side').querySelectorAll('tbody tr')];
                for(const [pos,arm] of ['J','Rec','Both','Novel'].entries()){
                  const expected=payload.changes[arm][i].queries[j].moves[k][n];
                  assert(comparison[pos].querySelectorAll('b')[n+1].textContent===expected.actual,'paired change');
                }
              }
            }
            assert($('move-limited').hidden===!q.read,'appropriate intervention scope');
            assert($('move-side').querySelectorAll('tbody tr').length===4&&!bad($('move-side').textContent),'four arms');
            if(q.read)for(const [k] of choices){
              $('route-'+k).click();
              assert($('pos-answer').querySelector('.good,.bad').textContent===q.read[k].pred&&!bad($('pos-measures').innerText),'position '+k);
              counts.position++
            }
          }
        }
      }
    }
    location.hash='rules';activeTab();
    for(const [k,run] of Object.entries(payload.rules)){
      set('collection',k);
      assert(run.rules.length===42,'42 rules');
      for(const [j,r] of run.rules.entries()){
        set('rule',j);
        assert(r.runs.length===run.arms.length,'arm count');
        for(const [i,v] of r.runs.entries()){
          const ok=v.pred.map((z,b)=>run.vocab[z]===r.actual&&v.wrong[b]===0);
          let count=65;
          for(let t=3;t<=64;t++)if(ok[t]&&ok[t-1]&&ok[t-2]){count=t;break}
          assert(v.arm===run.arms[i]&&count===v.wait&&v.pc.length===65,'attainment '+v.arm+' '+count+' vs '+v.wait);
          assert(v.pc.every(x=>x>=0&&x<=1),'probabilities');counts.acquisition++;
        }
        set('arm-a',j%r.runs.length);set('arm-b',(j+3)%r.runs.length);
        for(const t of [0,1,13,32,63,64]){
          $('epoch').value=t;$('epoch').dispatchEvent(new Event('input'));
          for(const s of ['a','b']){
            let a=r.runs[+$('arm-'+s).value];
            const q=$(s+'-values');
            assert(q.querySelector('strong').textContent===run.vocab[a.pred[t]]&&!bad(q.innerText),'answer at '+t);
            assert(!bad($('rule-figure').innerHTML),'legend at '+t);
            counts.curves++
          }
        }
      }
    }
$('mason-demo').click();
    const terms=[...$('peer-matrix').querySelectorAll('b')].map(q=>q.textContent);
    assert($('epoch').value==='15'&&terms.join(' ')==='needle needle drill needle','wrong replay');
    assert($('peer-matrix').innerText.includes('同一非默认词')&&$('peer-matrix').innerText.includes('两题都对'),'mason comparison');
    if(matchMedia('(max-width:924px)').matches){
      for(const f of document.querySelectorAll('figure')){
        assert(f.classList.contains('whole'),'mobile fit');
        f.querySelector('.fig').click(); assert(!f.classList.contains('whole'),'expand');
        f.querySelector('.fit-btn').click(); assert(f.classList.contains('whole'),'restore');
      }
    }

    return counts
 },final);
 await visit('words');
 if(final){
   await page.select('#task','e13');await page.select('#seed','0');await page.select('#base-question','0');
   await page.evaluate(()=>$('crossed').scrollIntoView({block:'center'}));await screenshot('cross')
 }
 await visit('change');
 await page.select('#move-model','Both');await page.select('#move-world','0');await page.select('#move-source','0');
 await page.evaluate(()=>{$('route-V').click();$('pos-measures').scrollIntoView({block:'center'})});await screenshot('keyValue')
 await visit('rules');await page.evaluate(()=>{$('rule-figure').scrollIntoView({block:'center'})});await screenshot('training');
 const download=await page.evaluate(async()=>{
    const files=[];
    const orig=HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click=function(){files.push({name:this.download,url:this.href})};
    const f=document.querySelector('figure');for(const b of f.querySelectorAll('[data-art]'))b.click();
    HTMLAnchorElement.prototype.click=orig;
    return await Promise.all(files.map(async x=>[x.name,(await(await fetch(x.url)).text()).length]));
 });
 stats.files=download.length;
 if(download.length!==2||download.some(x=>x[1]<35))errors.push('broken downloads');
 await page.close();
 return {width:w,checks:stats,errors:[...new Set(errors.filter(x=>!x.startsWith('blob:')))]}
}
(async()=>{
 const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN||path.join(runtime,'chrome'),headless:true});
 try{
   const results=[];
   for(const w of [1280,390]){
     const check=await test(browser,w);results.push(check);console.log(JSON.stringify(check));
     if(check.errors.length)process.exitCode=1;
   }
   fs.writeFileSync(path.join(out,'ui-check.json'),JSON.stringify(results,null,2))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
