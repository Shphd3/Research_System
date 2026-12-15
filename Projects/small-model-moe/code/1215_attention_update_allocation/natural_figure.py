"""Loss deltas vs the independent ordinary learned O, and recalibration controls."""
from figures import *
def extra():
    a=Art(1080,616,'低秩输出与调幅的两次网页读数','在两份真实网页上分别减去普通可学习 O 的损失。越靠左越好。第二组复用同一终点。','11   /   Qwen3-0.6B-Base · 第 19 层 O · 网页下词预测')
    a.text(38,79,'当前词位调节写入强度，换一批网页仍有改善',29,INK,700)
    a.text(39,115,'每个点与同列的普通可学习 O 相比。单位为千分之一 nat。负值表示预测变好。',18,MUT)
    old=frame('native_results','test_arms')
    new=review('word_streams').query("panel=='all'")
    arms=[('dense','Dense O'),('read','普通可学习 O'),('prefix','前缀门 · 全矩阵'),('prefixCal','前缀门 · 低秩 O'),('wordCal','再加当前位置调幅')]
    for j,ds in enumerate([old.pivot(index='rank',columns='arm',values='d_all'),new.pivot(index='stream',columns='arm',values='change')]):
        x=267+390*j
        a.text(x,166,['131,072 个下词 · 选出候选','65,536 个下词 · 复查权重'][j],18,INK,650)
        X=lambda t:x+126+t*31.5
        for val in [-4,-2,0,2,4]:
            a.line(X(val),209,X(val),484,MUT if val==0 else FAINT,1.4)
            a.text(X(val),200,str(val).replace('-','−'),15,MUT,400,'middle')
        for i,(k,label) in enumerate(arms):
            y=237+i*55
            v=1000*(ds[k]-ds.read)
            d=v.mean()
            c=TEAL if d<0 else ORANGE if d>0 else MUT
            if j==0:a.text(39,y+6,label,17,INK,650 if i==4 else 430)
            a.line(X(v.min()),y,X(v.max()),y,c,2.3)
            for l,t in enumerate(v):a.dot(X(t),y+[-7,-3,3,7][l],3.6,c,WHITE)
            a.dot(X(d),y,7.5,c)
            a.text(x+335,y+6,((f'{d:+.2f}'if abs(d)>.0001 else '0.00').replace('-','−')),17,c,700,'end')
    a.line(39,507,1042,507)
    a.text(39,541,'大点是四流平均。细线是四条数据流的范围。两次读数使用相同权重、不同网页。',17,INK,600)
    a.text(39,578,'仍有代价。调幅方案对高热度问答比 Dense O 多损 0.01382 nat，超过允许的 0.01。',17,ORANGE,600)
    a.save('11-web')
if __name__=='__main__':extra()
