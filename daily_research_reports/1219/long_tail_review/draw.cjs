// Regenerate the editable SVGs in a new subdirectory with Node.js.
'use strict';
function draw(D){
const ink='#14283F', slate='#4C6076', blue='#3657B5',teal='#00796F',warm='#AD511F',gray='#E0E7EB',paper='#F3F6F9',pale='#EBEFFC',mint='#E4F4EF',peach='#FEF1E5'
const f={},xss=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
let id
const t=(x,y,w,size=17,col=ink,weight=500,a='start',ex='')=>`<text x="${x}" y="${y}" font-family="Arial, Liberation Sans, sans-serif" font-size="${size}" fill="${col}" font-weight="${weight}" text-anchor="${a}" ${ex}>${xss(w)}</text>`,m=(x,y,s,sz=17,c=ink,b=600)=>t(x,y,s,sz,c,b,'middle'),r=(x,y,w,h,fill,stroke='none',rx=8)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}"/>`,c=(x,y,f,rad=4)=>`<circle cx="${x}" cy="${y}" r="${rad}" fill="${f}"/>`,path=(d,color=slate,l=2,dash='',head=false)=>`<path d="${d}" fill="none" stroke="${color}" stroke-width="${l}" stroke-linejoin="round" ${dash?`stroke-dasharray="${dash}"`:''} ${head?`marker-end="url(#${id}${color.slice(1)})"`:''}/>`,a=(d,color=slate,dashed=false)=>path('M'+d,color,2,dashed?'5 4':'',true),ln=(x,y,X,Y,color=gray,s=1)=>path(`M${x},${y} L${X},${Y}`,color,s),box=(x,y,w,h,txt,sub='',fill=paper,col=ink)=>r(x,y,w,h,fill)+m(x+w/2,y+h/2+(sub?-3:6),txt,17,col)+(!sub?'':m(x+w/2,y+h/2+19,sub,15,slate,400)),init=k=>{id=k},end=(h,title,desc,body)=>{f[id]=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 ${h}" role="img" aria-labelledby="${id}title ${id}desc"><title id="${id}title">${title}</title><desc id="${id}desc">${desc}</desc><defs>${[slate,blue,teal,warm].map(k=>`<marker id="${id}${k.slice(1)}" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M1,1 L7,4 L1,7" fill="none" stroke="${k}" stroke-width="1.35"/></marker>`).join('')}</defs>${r(0,0,820,h,'#fff')}${body}</svg>`}
init('contrast')
let b=t(12,25,'AFTER 2,048 UPDATES',15,slate,700)+t(806,25,'Fraction of decline recovered',16,slate,500,'end')+ln(12,41,808,41)
for(let [j,title,sub,v,co] of [[0,'Binding preference','0.03509 / 0.03494',100*D.ratios.all[0],blue],[1,'Full-vocabulary NLL','0.01851 / 2.33888',100*.018511828/2.33888,teal]]){
let y=79+j*76;b+=t(14,y-2,title,18,ink,650)+t(14,y+20,sub,15,slate)+r(227,y-11,466,20,gray,'none',3)+r(227,y-11,v*4.66,20,co,'none',1)+ln(693,y-18,693,y+15,slate,1.3)+t(806,y+7,v.toFixed(j?2:1)+'%',25,co,700,'end')
}b+=t(227,200,'0%',15,slate)+t(693,200,'100%',15,slate,500,'end')
end(211,'One intervention, two recovery measures','The full-model transplant recovers nearly all of the lost contrast and little of the rise in negative log likelihood.',b)
init('worlds')
b=t(12,28,'01   EXCHANGE THE ASSIGNMENT',15,blue,700)+t(468,28,'02   KEEP THE QUESTION FIXED',15,teal,700)+ln(12,45,808,45)
for(let i of [0,1]){let x=12+i*222;b+=r(x,61,202,197,i?mint:pale)+t(x+15,91,'World '+(i?'Y':'X'),20,i?teal:blue,700)
for(let j of [0,1]){let y=133+j*79;b+=t(x+14,y+6,j?'friends':'turn',17)+r(x+112,y-20,77,40,'#fff')+m(x+150,y+6,j===1?'further':'weight',16,j===1?warm:blue)}
b+=a(`${x+78},133 L${x+105},${i?212:133}`,i?teal:blue)+a(`${x+78},212 L${x+105},${i?133:212}`,i?teal:blue)}
b+=r(466,61,342,197,paper)+t(484,94,'The code for project turn is …',19,ink,600)+ln(482,112,791,112)
for(let i of [0,1])b+=t(484,148+i*37,i?'Y':'X',18,i?teal:blue,700)+t(517,148+i*37,'logit(weight) − logit(further)',17)
b+=t(484,232,'F = ½ (margin X − margin Y)',19,ink,600)
end(273,'Counterfactual binding probe','Both worlds have the same names and answers. Compare the same question under exchanged associations.',b)
init('retention')
let colors={e108m:blue,e108r:teal,e108c:warm,e108z:slate}
let arms=Object.keys(colors).filter(k=>D[k]),labels=['Mixed','Random mask','High frequency','No LM loss']
for(let temp of ['near','far','exact']){
 init('retention'+(temp=='exact'?'':temp))
 let xmax=786,y0=326,x=v=>88+Math.log2(1+v)/Math.log2(2049)*(xmax-88)
 let top=Math.max(...arms.flatMap(k=>D[k][temp].map(a=>a[3]))),up=temp=='far'?Math.ceil(top*125)/125:Math.ceil(top*25)/25,y=v=>y0-238*v/up;
 b=t(10,24,'Paired preference F  (nat)',18,ink,650)+t(807,24,({exact:'Original wording',near:'Near paraphrase',far:'Far paraphrase'})[temp],16,slate,500,'end')
 for(let i=0;i<=4;i++){let n=i/4*up;b+=ln(88,y(n),788,y(n),gray)+t(78,y(n)+5,(Math.round(n*1000)/1000).toFixed(3),15,slate,500,'end')}
 for(let v of [0,1,8,32,128,512,2048])b+=m(x(v),350,v.toLocaleString('en-US'),15,slate,400)
 b+=m(434,382,'Subsequent updates   ·   log2(1 + step)',16,slate,500)
 for(let [i,k] of arms.entries()){
 let co=colors[k],v=D[k][temp],line=v.map(([it,n])=>[x(it),y(n)].join(',')).join(' L'),leg=[92,227,428,627][i],dash=['','8 5','3 4','12 4 3 4'][i];b+=path('M'+leg+',57 h29',co,2.6,dash)+t(leg+37,62,labels[i],15,co,650)+path('M'+line,co,2.7,dash)
 for(let [it,n,lo,hi] of v)b+=ln(x(it),y(lo),x(it),y(hi),co,1.25)+c(x(it),y(n),co,3.8)
 }
 end(398,'Retention during continued training','Measured checkpoints with 95% paired bootstrap intervals. Connecting segments are visual guides.',b)
}
init('recover')
b=t(14,26,'Parameter group',16,slate,650)+t(239,26,'Gain in binding preference   ·   millinats',16,slate,650)+t(804,26,'Estimate',16,slate,650,'end')
let order=['all','lm_head','body','FFN','VO','QK','L5.QK','Router'],scale=n=>236+n*11
for(let i of [0,10,20,30,40])b+=ln(scale(i),43,scale(i),359,i?gray:slate)+m(scale(i),384,i,15,slate,500)
order.forEach((k,j)=>{let y=67+j*39,[v,l,h]=D.e109m.find(x=>x[1]==k&&x[2]=='exact'&&x[3]=='recovery').slice(4).map(s=>s*1000),co=j==1?teal:j==6?warm:blue
b+=t(13,y+5,['Full model','Vocabulary head','Backbone¹','All FFNs','All V and O','All Q and K','Layer 5 Q and K','FFN routers'][j],17,ink,550)+ln(scale(l),y,scale(h),y,co,2.6)+ln(scale(l),y-5,scale(l),y+5,co,1.7)+ln(scale(h),y-5,scale(h),y+5,co,1.7)+c(scale(v),y,co,5)+t(804,y+6,v.toFixed(3),17,co,650,'end')})
b+=t(13,415,'¹ Excludes input and output vocabulary matrices. Groups overlap. Bars show 95% intervals.',15,slate)
end(431,'Restore the old difference in one parameter group','Compare one intervention at a time against the current model. Intervals resample 128 entity pairs.',b)
init('query')
b=t(13,26,'LAYER 5   /   HEAD 4',15,blue,700)+t(803,26,'One token · one attention read',16,slate,500,'end')+ln(12,42,808,42)
b+=box(12,103,129,71,'Input z','256 dims')+box(192,62,164,66,'Shared Q','64 dims',pale,blue)+box(192,185,164,69,'Private ΔQ','64 dims · zero init',mint,teal)
b+=a('141,131 H162 V95 H191',blue)+a('141,145 H162 V219 H191',teal)+t(32,217,'Stop gradient',15,teal,650)
b+=box(389,271,171,66,'Gate p','prefix + cue',mint,teal)+box(192,271,164,66,'Schedule α','training window',peach,warm)
b+=a('356,219 H451',teal)+a('474,271 V243',teal)+a('356,302 H373 V243 H451',warm,true)+a('356,95 H546',blue)+a('497,219 H569 V118',teal)+c(474,219,teal,21)+m(474,226,'×',25,'white')+c(569,95,blue,21)+m(569,103,'+',25,'white')
b+=box(631,62,175,66,'Attention','shared K and V',pale,blue)+a('591,95 H630',blue)+a('719,128 V183',blue)+box(631,185,175,69,'Head output','64 dims')+a('13,179 V363 H474 V339',teal,true)+t(21,353,'Detached input to gate',15,teal)
end(378,'Stage-dependent query residual','Shared query plus a gated private query, followed by one attention operation. The schedule applies only to the selected head.',b)
init('recall')
b=t(12,25,'VISIBLE PREFIX',15,slate,700)+t(807,25,'Current token: York',16,slate,500,'end')
;['New','York','City','…','New','York'].forEach((s,i)=>{let x=[15,133,251,369,487,605][i];b+=box(x,52,95,48,s,'',i===2?mint:[1,5].includes(i)?pale:paper,i===2?teal:ink)})
b+=a('652,52 V35 H180 V51',blue)+a('229,77 H250',teal)+box(72,171,232,65,'Successor value','V at City',mint,teal)+a('298,101 V139 H188 V170',teal)
b+=box(329,171,177,65,'Gate α','left match + state',peach,warm)+a('624,101 V138 H417 V170',warm)+box(532,171,231,65,'Causal attention','standard read A',pale,blue)+a('662,101 V170',blue)
b+=a('188,237 V299 H243',teal)+a('417,237 V265',warm)+a('647,237 V299 H589',blue)+box(245,267,342,64,'A + α (V − A)','one vector per head')+a('588,317 H625')+t(639,323,'Output map',17,ink,600)
end(350,'E48 reads the last matching successor','York selects its last appearance. City is already in the visible prefix. A separate gate controls the contribution.',b)
init('nestor')
b=t(12,26,'NESTOR   /   ONE BLOCK',15,blue,700)+t(807,26,'Illustration · 2 of 3 columns',16,slate,500,'end')+ln(12,41,808,41)
b+=box(13,133,133,71,'Column gate','once per block')+a('146,157 H166 V92 H187',blue)+a('146,180 H166 V243 H187',teal)
;[0,1].forEach(i=>{let y=60+i*151,col=i?teal:blue;b+=box(188,y,194,64,'Column '+(i?'B':'A'),i?'tokens 1, 3, 4':'tokens 1, 2, 4',i?mint:pale,col)+a(`382,${y+32} H425`,col)+box(426,y,154,64,'FFN gate','each layer',paper,col)+a(`580,${y+32} H615`,col)
for(let j=0;j<4;j++)b+=r(619+j*46,y+8,40,48,(i?[1,2]:[0,3]).includes(j)?col:paper)+m(639+j*46,y+38,'E'+(j+1),16,(i?[1,2]:[0,3]).includes(j)?'#fff':slate)})
b+=m(312,168,'Within-column causal attention',15,slate,500)+m(642,168,'Two distinct expert pools',15,slate,500)
end(296,'Two levels of routing in Nestor','The fourth token selects columns, which determine visible subsequences and available expert pools. The diagram shows routing constraints only.',b)
init('proposal')
b=t(12,26,'PROPOSAL   /   VALIDATE BEFORE ROUTING',15,teal,700)+ln(12,42,808,42)
b+=box(14,66,196,68,'Same checkpoint','same optimizer')+box(297,66,199,68,'Native update','all weights',pale,blue)+box(297,163,199,68,'Protected update','one group only',mint,teal)+a('210,99 H296',blue)+a('210,105 H251 V196 H296',teal)
b+=a('496,99 H571',blue)+a('496,196 H539 V126 H571',teal)+box(572,66,231,82,'Matched follow-up','same future batches')+a('687,148 V176')+box(572,177,231,70,'Delayed evaluation','binding + natural loss')
b+=ln(12,268,808,268)+t(15,296,'Only if the advantage transfers to held-out runs',16,warm,650)+box(14,320,196,60,'Gradient summary','training batches')+a('210,350 H296')+box(297,320,199,60,'Update gate','training only',mint,teal)+a('496,350 H571',teal)+box(572,320,231,60,'Scale the update','native inference',pale,blue)
end(397,'An intervention before learning a gate','A paired short trial for model selection, then a training-only gate if predictive validation succeeds.',b)
init('decomposition')
b=t(12,24,'2048 UPDATES',15,slate,700)+r(239,10,15,15,blue,'none',2)+t(263,24,'Parameter difference',16,blue,600)+r(473,10,15,15,teal,'none',2)+t(497,24,'Shared center',16,teal,600)+t(810,24,'Net loss',16,slate,600,'end')
let x0=175,S=7.3
for(let n of [0,20,40,60])b+=ln(x0+S*n,42,x0+S*n,291,n?gray:slate)+m(x0+S*n,311,n,15,slate)
for(let [i,k] of ['e109m','e109r','e109c','e109z'].entries()){
let val=s=>-1000*D[k].find(x=>x[1]=='all'&&x[2]=='exact'&&x[3]==s)[4],v=val('delta_shapley'),u=val('center_shapley'),y=66+i*64
b+=t(12,y+4,['Mixed','Random mask','High frequency','No LM loss'][i],16,ink,600)+r(x0,y-16,S*v,15,blue,'none',2)+r(x0+Math.min(0,S*u),y+3,S*Math.abs(u),15,teal,'none',2)+t(x0+S*v+6,y-3,v.toFixed(2),15,blue,600)+t(x0+Math.max(0,S*u)+6,y+16,u.toFixed(2),15,teal,600)+t(810,y+6,(u+v).toFixed(2),18,ink,650,'end')
}
b+=m(427,343,'Contribution to lost binding preference (millinats)',16,slate,500)
end(356,'Similar declines, different parameter contrasts','Symmetric two-factor decomposition of the decline in the original wording. A negative value offsets loss.',b)
init('lookup')
b=t(12,25,'SYNTHETIC LOOKUP   /   Q72',15,blue,700)+t(808,25,'Training only: four predictions',16,slate,500,'end')+ln(12,40,808,40)
b+=box(12,62,200,65,'Two prompt fields','visible before answer')+a('212,94 H262',blue)+box(264,62,216,65,'Linear router','4 prior probabilities',pale,blue)+a('480,94 H675 V152',blue)+m(653,79,'Prior',15,blue)
b+=box(12,206,200,75,'Shared lookup','Q, K and V')+a('212,243 H262')+r(264,151,216,187,paper)
for(let i=0;i<4;i++){let y=160+44*i;b+=r(273,y,198,36,i==0?pale:mint)+m(372,y+24,i?'Key gain '+i:'Original keys',16,i?teal:blue)+a('471,'+(y+18)+' H510',i?teal:blue)+m(544,y+24,'p'+i+'(y)',15,ink)+a('573,'+(y+18)+' H610')}
b+=box(612,154,195,180,'Responsibility','prior × likelihood',peach,warm)+t(12,317,'Shared values in all paths',15,slate)+a('709,376 V336',warm,true)+m(707,398,'Observed answer',16,warm)+ln(12,359,570,359)+t(12,394,'Inference: use one route selected by the prompt.',17,ink,600)
end(412,'Four predictions teach a single deployment route','The input gate proposes an assignment. Training compares four likelihoods of the observed color. Values are shared.',b)
init('pulse')
b=t(12,26,'Paired preference F   (nat)',18,ink,650)+t(802,26,'One update on 256 bindings',16,slate,500,'end')
for(let i=0;i<=4;i++){let y=302-53*i;b+=ln(78,y,747,y)+t(66,y+5,(i*.01).toFixed(2),15,slate,500,'end')}
let xx=i=>85+Math.log2(i+1)*59,yy=n=>302-n*5300
for(let [j,key] of ['dl','ml'].entries()){let val=D.pulse[key],co=j?blue:teal;b+=path('M'+val.map(([i,v])=>xx(i)+','+yy(v)).join(' L'),co,2.8,j?'':'8 5')+path('M'+(145+277*j)+',53 h35',co,2.8,j?'':'8 5')+t(192+277*j,58,j?'Start at step 2,048':'Start at step 512',16,co,600)
 for(let [i,v,l,h] of val){b+=ln(xx(i),yy(h),xx(i),yy(l),co,1.6)+c(xx(i),yy(v),co,4.4)
 if(!j)b+=m(xx(i),325,i.toLocaleString('en-US'),15,slate,500)
 if(i==2048)b+=t(749,yy(v)+5,v.toFixed(4),16,co,600)}}
b+=m(417,361,'Subsequent mixed updates   ·   log2(1 + step)',16,slate)
end(376,'Response to a single binding update','Different starting points show a delayed rise and later decline on the same original prompts. Intervals resample entity pairs.',b)
init('learning')
b=t(12,26,'Rare-rule accuracy  (%)',18,ink,650)+t(806,26,'Q72   /   160 worlds',16,slate,500,'end')
let lx=i=>69+i*3.14,ly=v=>322-v*233
for(let i=0;i<=4;i++){let y=ly(i/4);b+=ln(69,y,672,y)+t(56,y+6,String(25*i),16,slate,500,'end')}
for(let i=0;i<=192;i+=24)b+=m(lx(i),347,''+i,15,slate,500)
b+=m(373,383,'Mixed batches after warm-up',16,slate,500)+ln(lx(48),89,lx(48),322,slate,1.3)
for(let [i,key,lab,col,dash] of [[2,'recent26/slow','One read + feedback',warm,'3 5'],[1,'single20/slow','Tuned single read',teal,'8 5'],[0,'oldknear/live','Four predictions',blue,'']]){
let val=D.q72[key].filter(p=>p[0]<=192),pick=val.find(p=>p[0]===48),u=90+232*i
b+=path('M'+val.map(([i,v])=>lx(i)+','+ly(v)).join(' L'),col,3,dash)+path('M'+u+',55 h29',col,3,dash)+t(u+39,61,lab,16,col,600)+c(lx(48),ly(pick[1]),col,5)
b+=t(697,165+40*i,(100*pick[1]).toFixed(1)+'%',20,col,650)}
b+=t(697,125,'Batch 48',16,slate,500)
end(405,'Four predictions accelerate early learning','Mean accuracy across three rare operations in the first half of mixed training. The advantage contracts with more examples.',b)
init('account')
b=t(12,26,'Contribution to mean loss change',18,ink,650)+t(800,26,'E104a vs. native   /   0.001 nat',16,slate,500,'end')
let zx=559
b+=t(297,61,'Lower loss',16,teal,650)+t(583,61,'Higher loss',16,warm,650)+ln(14,77,805,77)+ln(14,264,805,264)
for(let [j,k,lab] of [[0,1,'Common'],[1,2,'A   First mention'],[2,4,'B   New pair'],[3,5,'C   Repeated pair'],[4,0,'Overall']]){
let z=D.a104[k],v=z.n*z.delta*1000/131072,w=226*Math.abs(v),y=103+45*j+(j===4?11:0),col=j===4?blue:v<0?teal:warm
b+=t(12,y+5,lab,17,ink,j===4?700:500)+r(v<0?zx-w:zx,y-10,w,20,col,'none',2)+t(790,y+6,(v>0?'+':'')+v.toFixed(4).replace('-','−'),18,col,650,'end')}
b+=ln(zx,77,zx,316,slate,1.25)+m(zx,341,'0',15,slate,500)
end(355,'A small group accounts for the aggregate gain','Each group loss difference is weighted by its share of 131,072 validation positions. The four contributions sum to the overall change.',b)
return f}
if(require.main===module){
const fs=require('node:fs'),path=require('node:path');
const dest=path.join(__dirname,'redrawn')
fs.mkdirSync(dest,{recursive:true})
const figs=draw(require('./evidence.json'))
for(const [k,svg] of Object.entries(figs))fs.writeFileSync(path.join(dest,k+'.svg'),svg)
}
module.exports=draw;
