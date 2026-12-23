from draw import *
def deep():
    r={v['metric']:point(v) for v in tab('cross.csv')}
    bar=lambda key:[(f'L{i}',r[f'{key}{i}'],color) for i,color in zip([5,6],[rust,teal])]
    bars3('read','What changes after the same query reads an older value?', 'V7-Full   /   Step 1,000   /   512 new web documents × 32 targets   /   95% document bootstrap intervals',
          [('Fused readout','RMS change',.4,bar('read')),('Attention write','RMS change',.8,bar('write')),('Prediction','NLL increase (nat/target)',.12,bar('loss_raw'))],
          'Only F changes. Each layer keeps its own query and key. Compare layers within a panel, not heights across panels.')
    rows=[(f'Into L{i}    from L{j}',r[f'loss_{i}{j}'],col) for i in [5,6] for j,col in zip([5,6],[rust,teal])]
    horiz('swap','Does the same perturbation hurt more at L5 or at L6?', 'V7-Full   /   Step 1,000   /   512 new web documents × 32 targets   /   95% document bootstrap intervals',rows,0,.045,[0,.01,.02,.03,.04],'Increase in NLL (nat/target)','The two write errors are shortened to the same per-token norm. Only the injection site changes within each color.',left=280,h=405)
def spec():
    r={(v['mode'],v['group']):point(v) for v in tab('spec_estimates.csv') if v['split']=='1234'}
    rows=[(lab+'   '+group,r[x,y],col) for x,lab in [('raw','Original'),('matched','Matched')] for y,group,col in [('low','Low frequency',rust),('head','High frequency',blue),('difference','Low minus high',teal)]]
    mi=math.floor(min(v[1] for _,v,c in rows)/.02)*.02-.01
    ma=math.ceil(max(v[2] for _,v,c in rows)/.02)*.02+.01
    horiz('frequency','Which K directions support low-frequency targets?', 'V7-Base   /   Step 61,036   /   Reader L9   /   512 new web documents   /   95% document bootstrap intervals',rows,mi,ma,[t/100 for t in range(-18,10,2) if mi<t/100<ma], 'More aligned minus less aligned: NLL increase (nat/target)','Negative values indicate a larger loss from weakening the less aligned directions. Matching uses native NLL bins.',left=329,h=490)
if __name__=='__main__':
    deep()
    if (L/'spec_estimates.csv').exists():spec()
def tracks():
    rows=[(f'L{t}    '+lb,a(f'{t}_dn_KF',case=ar+'-1000'),col) for t,name in [(2,'base'),(5,'l5'),(8,'l8')] for ar,lb,col in [('full','Full',blue),(name,'Sparse',rust)]]
    horiz('tracks','Does sparse training increase dependence on a write?', 'V7 d384   /   Step 1,000   /   256 new web documents × 32 targets   /   95% document bootstrap intervals',rows,0,.12,[0,.02,.04,.06,.08,.10,.12],'Increase in NLL (nat/target)','Full writes at every layer. Each sparse model writes at L0, L1, L4, L7 and the indicated reader. One reader changes.',left=211,h=479)
