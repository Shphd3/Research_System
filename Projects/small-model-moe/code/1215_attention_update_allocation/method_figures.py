"""Counterfactual gate location and method comparisons. Rows always carry their experiment scope."""
from figures import *
def location():
    x=review('syntax_sites').query("group=='eligible'")
    a=Art(1080,680,'城镇出现在哪里，会改变哪一个位置需要专家','同样一组词，换一句语序重新训练。纵向小柱表示只换该词位的 V 门引起的例外答案损失增量。','07   /   可控英语 · 11 个共同起点合格的世界 · 每项 42 个例外')
    a.text(39,78,'把某个词的专家换成另一座城镇的，哪个位置最要紧？',28,INK,700)
    a.text(39,113,'柱越高，换错专家后例外答案的损失增加越多。三排用同一尺度。蓝色标城镇，橙色标影响最大的位置。',17,MUT)
    for j,(k,desc,words)in enumerate([
        ('normal','城镇在前','In Glen , the gardener visits the depot and receives the'),
        ('moved','移动逗号','In Glen the gardener visits the depot , and receives the'),
        ('late','职业在前','The gardener visits the depot in Glen , and receives the')]):
        sel=x[x.condition==k].set_index('slot')
        yy=251+154*j
        peak=sel.delta.idxmax()
        a.line(154,yy,1032,yy,MUT)
        a.line(154,yy-76,1032,yy-76,FAINT,1,'3 5')
        a.text(38,yy-55,desc,18,INK,700)
        a.text(38,yy-25,'峰值 '+str(int(sel.loc[peak].count_peak))+'/11',15,MUT)
        for i,t in enumerate(words.split(),start=1):
            r=sel.loc[i]
            px=189+(i-1)*80
            v=r.delta
            if i==peak:a.box(px-38,yy+6,76,31,'#ffeadf',4)
            a.text(px,yy+28,t,16 if len(t)<8 else 15,BLUE if t=='Glen'else ORANGE if i==peak else INK,650 if i==peak or t=='Glen'else 400,'middle')
            if v>0:a.box(px-19,yy-max(1,38*v),38,max(1,38*v),ORANGE if i==peak else BLUE if t=='Glen'else TEAL,2)
            elif v<-.0001:a.line(px-18,yy+1,px+18,yy+1,ALT,2)
            if i==peak or v>.1:a.text(px,yy-38*max(v,0)-9,f'+{v:.2f}',18,ORANGE if i==peak else INK,650,'middle')
    a.line(40,615,1041,615)
    a.text(39,643,'例句取自世界 15101。各位置固定原句和注意力权重，只替换 V 的选择与权重，轮换其余 11 个城镇。',16,MUT)
    a.text(39,666,'标注为平均增加的 nat。峰值计数表示有多少个世界在该位置受影响最大。功能词和绝对位置都无法独自解释三排。',15,MUT)
    a.save('07-sites')
def cook():
    t=review('positions_s2_items')
    z=t[(t.seed==13101)&(t.arm=='value')&(t.job=='cook')&(t.town=='Finch')].iloc[0]
    a=Art(1080,433,'一次只换一个词位的门','Finch 的厨师按例外规定领取小提琴。替换不同位置的 V 门，模型给 violin 的概率不同。','08   /   一句合成英语 · S2 世界 13101 · 事后选出的单例')
    a.text(39,78,'In Finch, the cook visits the depot and receives the …',29,INK,700)
    a.text(39,115,'厨师通常领平底锅。Finch 的厨师改领小提琴。这条例外在混训中出现了 16 次。',18,MUT)
    a.text(38,168,'只换 V 的专家选择和权重',17,MUT)
    a.text(1042,168,'下一个词是 violin 的概率',17,MUT,500,'end')
    for i,(key,label)in enumerate([('p_true','原句'),('p_2','换掉 Finch 处的门'),('p_4','换掉第一个 the 的门'),('p_5','换掉 cook 处的门')]):
        yy=211+i*47
        val=z[key]
        color=ORANGE if key=='p_4'else TEAL
        a.text(39,yy,label,18,INK,500)
        a.box(312,yy-17,610,20,BG,3)
        a.box(312,yy-17,610*val,20,color,3)
        a.text(1041,yy,f'{val*100:.2f}%',20,color,680,'end')
    a.line(39,382,1041,382)
    a.text(39,411,'替换材料取同一职业、同一句式的 Elm。句面保持 Finch。第一个 the 还没看见 cook，也没有看见答案。',16,MUT)
    a.save('08-cook')
if __name__=='__main__':location();cook()
