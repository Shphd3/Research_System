from fig22 import *
def detail():
    begin(820,'Full · Current token identity and local context diverge','Step 6,000   /   Linear probe accuracy (%)   /   Darker cells indicate higher accuracy within each task.')
    rr=[only('inventory',step=6000,layer=t) for t in range(10)]
    loc=lambda t:245+t*80+((t+2)//3)*7
    for t in range(10):
        label(loc(t),136,'L'+str(t),18,sub,600,'middle')
    for a in [1,4,7]:
        label(loc(a+1),105,'Stage '+'ABC'[a//3],17,ink,700,'middle')
        line(loc(a)-36,114,loc(a+2)+36,114)
    y=145
    for k,name in [('token','Current token'),('prev','Previous token'),('std1','Subject'),('std2','Branch'),('std3','Topic')]:
        mods='KVFN' if k in ['token','prev','std3'] else 'KVF'
        label(28,y+23,name,17,ink,600)
        for o in mods:
            label(195,y+22,{'N':'F − V0'}.get(o,o),16,orange if o=='N' else ink,600,'end')
            for t,r in enumerate(rr):
                if o=='N' and t==0:continue
                v=float(r['no0_std3' if o=='N' and k=='std3' else o+'_'+k])
                f=max(0,min(1,(v-(.16 if k=='prev' else .5))/(.58 if k=='prev' else .50)))
                col='#'+''.join('%02x'%round(i+f*(j-i)) for i,j in zip([246,249,249],[18,94,121]))
                box(loc(t)-38,y,76,30,col,2)
                label(loc(t),y+21,f'{100*v:.1f}',17,'#ffffff' if f>.61 else ink,520,'middle')
            y+=32
        y+=11
    label(29,790,'Web: 9,048 current and 8,988 previous tokens. Questions: 256 families × 2 styles. F − V0 omits the V0 slot.',16,sub)
    end('04_detail')
def geo():
    begin(525,'The strongest subspace overlap occurs in Stage B','Full · Step 6,000   /   Eight directions per head   /   Four heads   /   Each pair uses its own coordinate system.')
    for i,a in enumerate((1,4,7)):
        x=358+235*i
        label(x+101,127,f'Stage {"ABC"[i]}    K{a} to K{a+1}',19,ink,650,'middle')
        r=only('depth_geometry',step=6000,stage=a,rank=8)
        for j,(k,name,c) in enumerate([('top1','First write · variance (%)',blue),('top2','Second write · variance (%)',blue),('overlap','Subspace overlap (%)',teal),('same','Aligned coefficients (r)',orange),('rotate','Shift within document (r)',sub),('cross','Different document (r)',sub),('delta','Update energy in first span (%)',blue)]):
            y=166+45*j;v=float(r[k]);frac=k in ('same','rotate','cross')
            if not i:label(31,y+6,name,18,ink,540)
            box(x,y-7,132,14,'#e8eff3',2);box(x,y-7,132*v,14,c,1)
            label(x+193,y+6,f'{v:.3f}' if frac else f'{100*v:.1f}',18,c,650,'end')
    line(30,145,1047,145);line(30,278,1047,278);line(30,413,1047,413)
    label(30,486,'Top three rows use 512 basic question families. Remaining rows use 512 held-out web documents.',17,sub)
    label(30,510,'Bar lengths use 0–100% for fractions and 0–1 for correlation. The within-document shift is 37 tokens.',16,sub)
    end('05_directions')
def effects():
    begin(622,'The value of a new write depends on what changes','Full · Step 6,000   /   512 web documents × 32 targets   /   Paired 95% intervals   /   Units of 0.001 nat per target')
    label(27,118,'K update relative to the first write',21,ink,700)
    label(562,118,'Value rollback relative to the second write',21,ink,700)
    for x,y,col,s,sq in [(38,151,blue,'Inside',0),(165,151,orange,'Outside',1),(310,151,teal,'Complete K',0),(576,151,blue,'Restore earlier weights',0),(829,151,orange,'Replace new V',1)]:
        dot(x,y,col,sq);label(x+14,y+6,s,17,col,560)
    s1=axis(132,446,184,477,[-20,-10,0,10,20]);s2=axis(573,976,184,477,[-10,0,10,20,30,40,50,60,70])
    for i,a in enumerate((1,4,7)):
        y=231+99*i;label(28,y,'Stage '+'ABC'[i],19,ink,650);label(28,y+22,'Read L'+str(a+2),16,sub)
        if i:line(26,y-50,1052,y-50)
        for new,sc,xx in [(False,s1,523),(True,s2,1056)]:
            for k,off,col,sq in ([('insert-Fb',-15,blue,False),('swap-Fb',15,orange,True)] if new else [('A-B',-27,blue,False),('A-C',0,orange,True),('A-D',27,teal,False)]):
                r=only('depth_effects',step=6000,stage=a,action=k)
                mark(sc,y+off,r,col,sq,1000)
                label(xx,y+off+6,f"{1000*float(r['mean']):+.2f}",16,col,600,'end')
    label(281,537,'NLL reduction',19,ink,600,'middle');label(777,537,'NLL increase',19,ink,600,'middle')
    label(28,579,'Left: K changes while the reader retains its own F. Right: F changes while the reader retains its own K.',17,sub)
    label(28,605,'Positive effects favor the updated component. The reader’s own key is a separate reference.',17,sub)
    end('06_gain')
detail();geo();effects()
