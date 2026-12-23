"""Prespecified semantic contrast plus the post-hoc offset check."""
from plots21 import *
def gain():
    start('A12','Does the later write help identify a specific topic?',
        'V7-Full   /   L6 reads L5 instead of L4   /   256 question families × 2 phrasings   /   95% paired intervals',563)
    badge(35,122,'All items',slate,'c')
    badge(186,122,'Matched by native margin',teal,'s')
    badge(474,122,'Matched, less label offset (post hoc)',warm,'d')
    txt(1046,122,'Positive favors L5.',17,slate,'end')
    txt(33,166,'Step',18,ink,'start',630)
    txt(156,166,'Decision',18,ink,'start',630)
    txt(343,166,'Gain in correct-label margin (nat)',18,ink,'start',630)
    txt(1043,166,'Matched',18,ink,'end',630)
    x=scale(315,930,-.15,.20)
    groups=[(3000,208),(6000,363)]
    for s,yy in groups:
        if s==3000:rect(30,181,1020,153,pale)
    ticks(x,[-.15,-.1,-.05,0,.05,.10,.15,.20],181,480,lambda f:f'{f:+.2f}' if f else '0')
    for s,y0 in groups:
        txt(34,y0+27,f'{s:,}',19,ink,'start',630)
        coverage=pct(getact(s,'benefit_KF','G3',mt=True),'coverage')
        txt(34,y0+54,coverage,17,slate)
        for j,(k,label) in enumerate([('G1','Field'),('G3','Topic'),('G3-G1','Topic − field')]):
            y=y0+j*51
            txt(156,y+5,label,17,ink,'start',590 if j<2 else 420)
            v=getact(s,'benefit_KF',k)
            u=getact(s,'benefit_KF',k,mt=True)
            horiz(x,y-14,arr(v),slate,'c',5.3)
            horiz(x,y,arr(u),teal,'s',5.4)
            post=row('match_parts',step=s,level=k,panel='matched',item='remainder')
            horiz(x,y+14,arr(post),warm,'d',5.6)
            txt(1042,y+6,f'{num(u):+.4f}',18,teal,'end',650)
    finish('A12_gain','Percentages show the matched weight. Label offsets use separate fit items. Topic minus field is a paired contrast.')
if __name__=='__main__':gain()
