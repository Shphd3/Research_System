"""N9 held-out contrasts. The four panels within a row share a single trained checkpoint."""
from figures import *
def figure():
    t=review('guard_runs')
    u=t[t.arm.eq('wordCal')]
    a=Art(1080,634,'平均少损 0.00511，却只赢两条流','四条数据流中的等比例与分别控制。同样使用开发问答时，两种方法四流都守住旧问答。分开控制在前两流明显占优，后两流略差。','12   /   Qwen3-0.6B-Base · L19 O　　同一训练终点，两种校准')
    a.text(39,80,'两种办法都保住了旧题，哪种能多学到网页？',29,INK,700)
    a.text(39,118,'每条流用 128 篇网页和同一套开发问答选倍率。下图在各自另 512 篇网页和留出的旧题上评分。',18,MUT)
    a.text(39,176,'数据流',16,MUT,600)
    a.text(149,176,'分开调',16,MUT,600)
    a.text(308,176,'网页下词损失的减少量　·　越靠右越好',17,INK,600)
    a.text(790,176,'分开多省',16,MUT,600,'end')
    a.text(912,176,'旧问答达标',17,INK,600,'middle')
    a.text(149,205,'共享 / 专家',15,MUT)
    a.text(790,205,'nat / 词元',15,MUT,400,'end')
    for x,n,c in [(865,'统一',BLUE),(974,'分开',TEAL)]:
        a.text(x,205,n,16,c,600,'middle')
    X=lambda f:270+f/.04*390
    for i in range(5):
        x=X(i*.01)
        a.line(x,224,x,493,FAINT)
        a.text(x,517,f'{i*.01:.2f}',16,MUT,400,'middle')
    wins=0
    for i in range(4):
        v=u[u.stream.eq(i)]
        t,s=[v[v['mode']==j+'_guard'].iloc[0]for j in ['tied','split']]
        d=t.web-s.web
        wins+=int(d>0)
        y=258+67*i
        a.text(43,y+6,str(i+1),20,INK,600)
        a.text(149,y+6,f'{s.s:g} / {s.a:g}',17,INK,600)
        a.box(270,y-16,-t.web/.04*390,13,BLUE,2)
        a.box(270,y+3,-s.web/.04*390,13,TEAL,2)
        a.text(790,y+6,('%+.6f'%d).replace('-','−'),18,TEAL if d>0 else ORANGE,600,'end')
        for x,w in [(865,t),(974,s)]:
            assert max(w.common,w['tail'])<=.01
            a.text(x,y+6,'通过',17,TEAL,600,'middle')
        if i<3:a.line(39,y+33,1038,y+33,BG,1.5)
    assert wins==2
    for x,n,c in [(274,'统一倍率',BLUE),(456,'共享、专家分开调',TEAL)]:
        a.box(x,540,24,12,c,2)
        a.text(x+36,552,n,17,c,650)
    a.line(39,579,1040,579)
    a.text(39,609,'两组旧题相对原模型各自最多多损 0.01 nat。第 3、4 流里的微小反向差异均计入，未达到预定的三流改善。',16,MUT)
    a.save('12-guard')
if __name__=='__main__':figure()
