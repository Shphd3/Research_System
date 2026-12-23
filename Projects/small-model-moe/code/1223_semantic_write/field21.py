"""Plot the prespecified P0 label counts, orientation and fitted constant on the original pairs."""
from plots21 import *
import plots21 as style
def values(s,fold):
    a=np.load(p0path('full',s,fold=fold))
    aa=a['lp'].astype(np.float64).reshape(512,3,2,2)
    # Each row lists the gold first, independent of candidate order in the prompt.
    v=(aa[:,0,:,0]-aa[:,0,:,1]).mean(-1)
    y=v[:256]; x=-v[256:]
    ids=a['fam'].reshape(512,3,2)[:,0,0]
    assert (ids[256:]==ids[:256]+256).all()
    return x,y,ids
def scatter():
    start('A11','Can the model rank the questions but choose the wrong label?',
      'V7-Full   /   Math versus physics   /   Each dot pairs a physics and a math question in the same wording style.',561)
    points=[]
    for j,s in enumerate([3000,6000]):
        p,q,_=values(s,'fit');bias=(p.mean()+q.mean())*.5
        a,b,ids=values(s,'hold')
        assert max(abs(a).max(),abs(b).max())<3.9
        r=p0('full',s,1)
        nr=(b>a).sum()
        n0=(b>0).sum()+(a<0).sum()
        nfit=(b>bias).sum()+(a<bias).sum()
        assert num(r,'pair_mean')*256==nr and num(r)*512==n0 and num(r,'cal_mean')*512==nfit
        assert num(r,'left')*256==(b>0).sum() and num(r,'right')*256==(a<0).sum()
        for i in range(len(a)):
            points.append(dict(step=s,math_id=ids[i],physics_id=ids[i+256],style=i%2,math_preference_physics=a[i],math_preference_math=b[i],fit_shift=bias))
        sx=71+520*j;sy=139
        n=307
        x=scale(sx,sx+n,-4,4);y=scale(sy+n,sy,-4,4)
        txt(sx,119,f'Step {s:,}',19,ink,'start',640)
        txt(sx+n,119,'Math item (nat) ↑',17,slate,'end')
        rect(x(-4),y(4),x(0)-x(-4),y(0)-y(4),mist)
        for v in [-4,-2,0,2,4]:
            line(x(v),y(4),x(v),y(-4),zc if v==0 else grid,2.05 if v==0 else 1)
            line(x(-4),y(v),x(4),y(v),zc if v==0 else grid,2.05 if v==0 else 1)
            txt(x(v),y(-4)+23,str(v),16,slate,'middle')
            txt(x(-4)-10,y(v)+6,str(v),16,slate,'end')
        line(x(-4),y(-4),x(4),y(4),ink,1.7)
        line(x(bias),y(-4),x(bias),y(4),warm,1.75,'5 4')
        line(x(-4),y(bias),x(4),y(bias),warm,1.75,'5 4')
        for i,k in zip(a,b):
            style.parts.append(f'<circle cx="{x(i):.3f}" cy="{y(k):.3f}" r="3.0" fill="{blue}" fill-opacity=".58" stroke="#ffffff" stroke-width=".4"/>')
        txt(sx+n/2,496,'Physics item (nat) →',17,slate,'middle')
        for k,(lab,val,c) in enumerate([('Ranked',f'{nr}/256',blue),('Correct',f'{n0}/512',ink),('Recentered',f'{nfit}/512',warm),('Fitted shift',f'{bias:+.2f} nat',warm)]):
            txt(sx+n+20,sy+k*73+20,lab,16,slate)
            txt(sx+n+20,sy+k*73+49,val,20,c,'start',630)
    line(535,102,535,494)
    finish('A11_pair','Scores are log P(math) minus log P(physics). Above the diagonal means correct ranking. Dashed lines use separate fit data.')
    writecsv('field_pairs.csv',points)
if __name__=='__main__':scatter()
