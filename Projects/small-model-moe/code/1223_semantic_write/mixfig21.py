"""S9 measured contrasts. Separate the two baselines before interpreting the components."""
from plots21 import *
def draw():
    steps=sorted(set(int(r['step'])for r in table('web_mix')))
    start('A10','Which part of a later KV write helps a fixed reader?',
      'V7-Full   /   L6 reads L5 instead of L4   /   256 web documents × 32 targets   /   95% paired intervals',504)
    def metric(s,id):return arr(row('web_mix',step=s,metric=id))
    groups=[('K','F','total'),('insert','reweight','F_last')]
    lab=[['Update K','Update F','Total'],['Add V5','Reweight','Total']]
    head=['Change K and F together','Change F with K5 fixed']
    txt(33,122,'NLL reduction (nat/target). Each component averages both update orders.',18,slate)
    peak=max(metric(s,v)[2] for s in steps for group in groups for v in group)
    xhi=nice(1.03*peak)
    if xhi>.10001:xhi=math.ceil(peak*1.03/.04)*.04
    lo=min(metric(s,v)[1] for s in steps for group in groups for v in group)
    xl=min(0,-nice(-lo)) if lo<0 else 0
    line(542,138,542,432)
    for k,group in enumerate(groups):
        sx=32+521*k
        heading(sx,161,head[k])
        x=scale(sx+116,sx+413,xl,xhi)
        vals=np.linspace(0,xhi,5)
        if xl<0:vals=np.r_[xl,vals]
        ticks(x,vals,192,410,lambda a:f'{a:.3f}'.rstrip('0').rstrip('.'))
        for j,s in enumerate(steps):
            y0=184+j*117
            txt(sx,y0+5,f'Step {s:,}',16,slate,'start',550)
            for i,name in enumerate(group):
                color=[blue,teal,ink][i]
                y=y0+27+29*i
                a=metric(s,name)
                txt(sx,y+6,lab[k][i],17,color,'start',590 if i==2 else 450)
                horiz(x,y,a,color,['c','s','d'][i])
                txt(sx+489,y+6,f'{a[0]:.4f}',17,color,'end',590 if i==2 else 450)
    finish('A10_mix','The left total is the gain from K4,F4 to K5,F5. The right total is the gain from K5,F4 to K5,F5.')
if __name__=='__main__':draw()

def rescue():
    start('B8','Does a shared direction still need a new coefficient?',
        'V7-Full   /   L6 reads K4 with F5   /   Restore selected parts of K5 at matched attention changes',525)
    steps=sorted({int(r['step']) for r in sel('shares',reader=6,model='full')})
    def v(s,g,j):
        r=row('shares',step=s,reader=6,model='full',panel='questions' if g else 'web',level=g,action='repair_match_'+j)
        return 1000*arr(r)
    def lim(s):
        a=1.10*max(abs(v(t,g,j)).max()for t in steps for g in s for j in ['hi','lo'])
        return nice(a)
    badge(35,120,'Higher overlap',blue)
    badge(277,120,'Lower overlap',teal,'s')
    txt(1038,120,'95% paired intervals',17,slate,'end')
    heading(34,168,'Step')
    heading(329,168,'Answer margin (0.001 nat)')
    heading(747,168,'Web NLL gain (0.001 nat)')
    x0,x1=lim([1,3]),lim([0])
    x=scale(218,675,-x0,x0);y=scale(746,1030,-x1,x1)
    for k,s in enumerate(steps):
        if k==0:rect(32,185,1012,111,pale)
    ticks(x,np.linspace(-x0,x0,5),185,414);ticks(y,np.linspace(-x1,x1,5),185,414)
    line(710,145,710,438)
    for k,s in enumerate(steps):
        y0=210+116*k
        txt(35,y0+32,f'{s:,}',18,ink,'start',600)
        for l,(g,lab) in enumerate([(1,'Field'),(3,'Topic')]):
            txt(109,y0+l*51+6,lab,17,slate)
            for j,(z,col) in enumerate([('hi',blue),('lo',teal)]):
                horiz(x,y0+51*l+20*j-9,v(s,g,z),col,'c' if j==0 else 's',6)
        for j,(z,col) in enumerate([('hi',blue),('lo',teal)]):
            horiz(y,y0+14+23*j,v(s,0,z),col,'c' if j==0 else 's',6)
    txt(34,463,'Positive values favor the restored component. The two panels use different scales.',17,slate)
    finish('B8_repair','Left uses 256 question families. Right uses 256 web documents. Each restore updates four directions per KV head.')
if __name__=='__main__':rescue()
