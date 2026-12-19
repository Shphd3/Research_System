function draw(data) {
 const B=data.results.confirm_prefix_rewire,ex=data.examples[0],last=ex.frames.at(-1)
 const txt=(x,y,s,f=18,c='#203344',bold=false,align='start')=>`<text x="${x}" y="${y}" fill="${c}" font-size="${f}" font-weight="${bold?700:400}" text-anchor="${align}">${s}</text>`
 const rect=(x,y,w,h,c,r=5)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}"/>`
 const teal='#067564', blue='#275698', gold='#a04719', ink='#132f48', gray='#52697a'
 const percent=v=>(v*100).toFixed(2)+'%'
 let out=`<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="576" viewBox="0 0 1040 576" style="font-family:'Noto Sans CJK SC', sans-serif"><title>同一件物品，只有决定改法的线索改变时才换专家</title>`+rect(0,0,1040,576,'#ffffff',0)
 out+=txt(34,42,'只翻转一个属性，Router 会换专家吗？',29,ink,true)
 out+=txt(35,75,`世界 ${ex.seed}  ·  第 96 步  ·  商品 ${ex.items[0]}  ·  默认码 ${ex.truth[0][0]}  ·  每行显示同一模型的实际选择`,17,gray)
 out+=rect(34,95,972,201,'#f3f7fa',9)
 for(const [x,label] of [[52,'操作'],[241,'前缀的 16 个属性'],[664,'选中专家'],[792,'预测码'],[913,'正确码']]) out+=txt(x,123,label,16,gray,true)
 const vals=[0,1,4],names=['原前缀',`只改第 ${ex.select} 位`,`只改第 ${ex.irrelevant} 位`]
 vals.forEach((v,i)=>{
   const y=139+50*i, p=last.scores[v], e=p.indexOf(Math.max(...p)), c=i===1?blue:teal
   out+=txt(52,y+24,names[i],18,ink,i===1)
   ex.h[v].forEach((val,j)=>{
     const change=ex.h[0][j]!==val,x=240+j*24
     out+=rect(x,y,21,32,change?(i===1?blue:gold):val?'#d3e2ef':'#fff',3)
     out+=txt(x+10.5,y+23,val,16,change?'white':ink,true,'middle')
   })
   out+=txt(694,y+24,e,22,c,true,'middle')+txt(816,y+24,last.answers[0][e],22,c,true,'middle')+txt(937,y+24,ex.truth[0][v===4?1:v+1],22,ink,true,'middle')
 })
 out+=txt(34,340,'在 16 个新世界里，改答题有多少能整码答对？',23,ink,true)
 const bars=[['保留学到的路由',B.strong.selected.tail,teal],['去掉初始公共偏置，重训',B.nobal.selected.tail,blue],['只打乱已选路由',B.strong.selected.shuffle,gold]]
 bars.forEach(([label,v,c],i)=>{
  const y=362+41*i
  out+=txt(35,y+20,label,18,ink)+rect(282,y,602,23,'#eef2f5')+rect(282,y,602*v,23,c)+txt(991,y+20,percent(v),20,c,true,'end')
 })
 out+=txt(35,515,`每个世界用训练损失从 4 次拟合中选 1 次。保留所有起点时，主方法平均 ${percent(B.strong.single.tail)}。`,16,gray)
 out+=txt(35,544,'分母只含正确码不同于默认码的题，八位全对才计分。打乱时各路负载不变。',16,gray)
 return out+'</svg>'
}
module.exports=draw
