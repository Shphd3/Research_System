from plots21 import *
def bags():
    start('B1','Topic similarity within and across KV writes',
        'V7-Base   /   Step 61,036   /   16 MMLU subjects   /   8 questions × 20 tokens per bag   /   4 KV heads',487)
    heading(34,131,'Comparison')
    heading(263,131,'Same-subject change in top-eight K overlap (pp)')
    txt(1039,131,'A / B',17,slate,'end')
    X=scale(275,907,-2,13)
    ticks(X,[-2,0,3,6,9,12],156,378)
    cases=[('K2 vs K2','native','within_change'),('K2 vs K2','scramble','within_change'),
           ('K1 vs K2','native','change'),('K1 vs K2','scramble','change')]
    for j,(v,order,field) in enumerate(cases):
        y=178+51*j+(18 if j>=2 else 0)
        if j==2:line(33,y-37,1046,y-37)
        txt(35,y+5,v,17,ink,'start',600)
        txt(147,y+5,'Original' if order=='native' else 'Shuffled',16,slate)
        for index,p in enumerate(['m32','m24']):
            c=[blue,teal][index]
            if field=='change':
                arr0=[num(row0,'overlap')-num(row('bag_draws',panel=p,group='mixed',form='raw',order=order,kind='K',draw=row0['draw']),'overlap') for row0 in sel('bag_draws',panel=p,order=order,kind='K',group='subject',form='raw')]
            else:
                arr0=[num(row0,'same')-num(row0,'other') for row0 in sel('bag_within',panel=p,order=order,kind='K',group='subject',form='raw')]
            assert len(arr0)==5
            z=100*np.array(arr0)
            np.testing.assert_allclose(z.mean(),100*num(getbag(p,order),field),atol=1.e-8)
            yy=y+(-12 if index==0 else 12)
            line(X(0),yy,X(z.mean()),yy,c,2.6)
            horiz(X,yy,(z.mean(),min(z),max(z)),c,'c' if index==0 else 's',6)
            txt(1041,yy+6,('A' if index==0 else 'B')+f'   {z.mean():+.2f}',16,c,'end',600)
    finish('B1_bags','A: 512 questions. B: 256 other questions. Whiskers show the range over five regroupings of each set.')
def spectrum():
    start('B2','Shared projection changes the measured overlap',
          'V7-Base   /   Same K projection at L1 and L2   /   Top-eight subspaces after key normalization and RoPE',465)
    badge(282,127,'Trained singular values',blue);badge(621,127,'Equal singular values',teal,'s')
    txt(33,177,'Input to the projection',17,ink,'start',600)
    heading(298,177,'K1–K2 overlap (%)')
    txt(1040,177,'Change (pp)',17,ink,'end',600)
    xx=scale(302,892,0,90)
    ticks(xx,[0,20,40,60,80],194,357)
    for j,(p,t) in enumerate([('m32','MMLU A · 64 bags'),('m24','MMLU B · 32 bags'),('noise','Noise · 64 pairs')]):
        if p=='noise':r=row('noise',stage='rope');a,b=num(r,'native'),num(r,'flat')
        else:r=row('geom_projection',panel=p,form='raw');a,b=num(r,'trained'),num(r,'flat')
        y=225+j*52
        txt(33,y+6,t,18)
        line(xx(b*100),y,xx(a*100),y,zc,2.5)
        for point,c,k,sign in [(a,blue,'c',1),(b,teal,'s',-1)]:
            dot(xx(point*100),y,c,7,k);txt(xx(point*100)+15*sign,y+6,f'{point*100:.1f}',17,c,'start' if sign==1 else 'end',600)
        txt(1040,y+6,f'{(b-a)*100:+.2f}',18,teal,'end',600)
    finish('B2_spectrum','A and B keep the two real input states fixed. The noise test uses independent Gaussian inputs at both writes.')
def query():
    start('B3','Key alignment and the effect of removing four directions',
       'V7-Base   /   Last prompt query to stem keys   /   256 families × 2 phrasings   /   95% family intervals',482)
    txt(35,131,'Reader / task',18,ink,'start',600)
    heading(207,131,'Removal · attention TV (%)')
    heading(644,131,'Matched TV · H minus L (mnat)')
    line(606,111,606,379)
    x=scale(219,528,0,7)
    y=scale(660,963,-5,5)
    levels=[(1,1),(1,3),(2,1),(2,3)]
    mx=nice(max(1000*max(abs(arr(getq(t,'H-L',g)))) for t,g in levels)*1.07)
    y=scale(665,935,-mx,mx)
    ticks(x,[0,2,4,6],155,359)
    ticks(y,[-mx,-mx/2,0,mx/2,mx],155,359)
    for i,(t,g) in enumerate(levels):
        ordinate=174+i*52+11*(i>=2)
        txt(36,ordinate+7,f'L{t}    '+('Field' if g==1 else 'Topic'),18,ink,'start',550)
        for j,kind in enumerate(['hi','lo']):
            col=[blue,teal][j];yy=ordinate-12+24*j
            vals=arr(mv(t,'off_'+kind+'_tv',g))*100
            horiz(x,yy,vals,col,'c' if j==0 else 's',5.8)
            txt(586,yy+6,f'{vals[0]:.2f}',16,col,'end',550)
        val=arr(getq(t,'H-L',g))*1000
        horiz(y,ordinate,val,ink)
        txt(1041,ordinate+6,f'{val[0]:+.2f}',17,ink,'end',550)
    badge(37,412,'H: higher overlap',blue);badge(295,412,'L: lower overlap',teal,'s')
    txt(570,412,'Positive: greater margin loss for H',17,slate)
    finish('B3_read','TV is half the summed absolute change in attention weights. Right: prediction margin loss in thousandths of a nat.')
def replace():
    start('B4','Erasing a key direction and reusing old coefficients',
          'V7-Base   /   Four high-overlap directions   /   256 web documents × 32 targets   /   95% paired intervals',501)
    txt(31,134,'Reader',18,ink,'start',600)
    heading(192,134,'Extra NLL (mnat/target)')
    heading(650,134,'Erase minus reuse (mnat/target)')
    def val(t,k):
        return arr(row('dose_effect',step=61036,reader=t,group='hi',op=k))*1000
    scalev=nice(max(abs(v) for t in [2,3] for k in ('erase','keepold','gap','erase_gap_equal') for v in val(t,k))*1.03)
    x=scale(186,498,-5,scalev);y=scale(676,956,-5,scalev)
    for X in [x,y]:ticks(X,[-5,0,5,10,15,20] if scalev>=20 else [-5,0,5,10,15],160,339)
    for j,t in enumerate([2,3]):
        cy=201+j*94
        txt(36,cy+7,'L'+str(t),20,ink,'start',600)
        for pos,kind in enumerate(['erase','keepold']):
            yy=cy-17+pos*34
            c=[blue,teal][pos]
            z=val(t,kind)
            horiz(x,yy,z,c,'c' if not pos else 's')
            txt(597,yy+6,f'{z[0]:+.2f}',17,c,'end',600)
        for pos,kind in enumerate(['gap','erase_gap_equal']):
            yy=cy-17+pos*34
            c=[ink,warm][pos]
            w=val(t,kind)
            horiz(y,yy,w,c,'c' if not pos else 's')
            txt(1042,yy+6,f'{w[0]:+.2f}',17,c,'end',600)
    line(619,107,619,366)
    badge(52,409,'Erase',blue);badge(216,409,'Reuse from K1',teal,'s')
    badge(650,409,'Original',ink);badge(832,409,'Matched TV',warm,'s')
    finish('B4_reuse','Only one reader changes. K2 supplies the other directions. F2 and the direct V0 path remain available.')
def geometric():
    start('B5','Do aligned directions also contain the mean key?',
         'V7-Base   /   L2   /   Four KV heads   /   Direction groups estimated only from the 256 fitting families',508)
    txt(32,130,'Alignment measure',18,ink,'start',600)
    txt(414,130,'Squared projection (%)',18,ink,'start',600)
    txt(1038,130,'Mean',18,ink,'end',600)
    X=scale(418,934,0,100)
    ticks(X,[0,20,40,60,80,100],150,369)
    for i,(ds,metric,label) in enumerate([('controlled','cos2','Across writes'),('controlled','mean_align','Mean key direction'),('m32','overlap8','MMLU A · top eight'),('m24','overlap8','MMLU B · top eight')]):
        y=170+55*i
        txt(34,y+8,label,18)
        for m,group in enumerate(['hi','lo']):
            vals=np.array([num(r,metric)*100 for r in sel('common_axes',model='base',t=2,step=61036,source=ds,group=group)])
            assert len(vals)==4
            c=[blue,teal][m];yy=y-12+24*m
            line(X(vals.min()),yy,X(vals.max()),yy,c,1.7)
            for u in vals:dot(X(u),yy,c,4.2,'c' if not m else 's')
            txt(1042,yy+6,f'{vals.mean():.1f}',16,c,'end',650)
    badge(34,428,'Higher alignment',blue);badge(310,428,'Lower alignment',teal,'s')
    txt(635,428,'Points are individual KV heads',16,slate)
    finish('B5_axes','Each row uses a different reference subspace. Compare the two groups within the same row.')
if __name__=='__main__':
    for name,f in [('bags',bags),('spectrum',spectrum),('read',query),('reuse',replace),('axes',geometric)]:oneline(name,f)
