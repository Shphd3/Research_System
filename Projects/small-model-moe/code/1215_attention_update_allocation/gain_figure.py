"""Selected method outcomes on the two independent sets of synthetic training worlds."""
from figures import *

def recovery():
    a=Art(1070,611,'没有再次读到这些组合，也能恢复一部分答案','选择倍率只用过往的训练文本。图中每行在相同的世界缺席组合上比较，第四种提问方式。条长是不同世界的等权平均正确率。','09   /   合成英语 · 普通可学习 V 的终点 · 新措辞')
    a.text(38,80,'过去学过、校准时没有再见的例外',30,INK,700)
    a.text(39,117,'每个世界先算答对的比例，再让 16 个世界一票一个。两批独立训练，各有各的起点。',18,MUT)
    left=review('memory_s2_summary').query("group=='absent' & arm=='value'").set_index('method')
    right=review('memory_s3_summary').query("group=='absent' & arm=='value'").set_index('method')
    cols=[(left,306,'第一批　526 个组合',BLUE),(right,687,'第二批　509 个组合',TEAL)]
    for z,start,label,c in cols:
        a.text(start,168,label,18,c,700)
        for p in [0,20,40,60,80]:
            pos=start+3.28*p
            a.line(pos,209,pos,503,FAINT,1)
            a.text(pos,198,f'{p}%',14,MUT,400,'middle')
    for i,(k,title)in enumerate([('origin','常规续训后 · 原 Top-2'),('top1','直接只用一位专家'),('replay8','补训同样的八批旧句'),('replay16','八批旧句补训两遍'),('cal1','校准后用一位专家'),('cal2','校准后用两位专家')]):
        y=233+i*49
        a.text(39,y+6,title,17,TEAL if k[:3]=='cal'else INK,650 if k[:3]=='cal'else 450)
        for z,start,label,c in cols:
            v=z.loc[k].new_acc
            color=c if k.startswith('cal') else '#829aaa' if k.startswith('replay') else '#bfcad1'
            a.box(start,y-10,v*328,20,color,3)
            a.text(start+v*328+10,y+6,f'{100*v:.2f}%',16,INK,650)
    a.line(39,518,1031,518)
    a.text(39,552,'第二批与补训八批相比，单专家校准多答对 4.62 个百分点。配对区间为 −0.23 到 +9.44 个百分点。',17,INK,600)
    a.text(39,582,'校准多次试算同一批文本。补训会改变模型权重。两者都额外读了旧句，计算预算并不相等。',16,MUT)
    a.save('09-recover')
def where():
    a=Art(1070,602,'缩放哪一部分，恢复结果会改变','横轴为例外正确率。同一训练终点位于两列中的不同位置。每个端点的倍率都只用旧文本选择。','10   /   同一批文本选幅度 · 42 项例外的三种训练措辞')
    a.text(38,80,'调节整张 V，同样能找回许多答案',30,INK,700)
    a.text(39,117,'每个点是 16 个世界的均值。下方两行来自单独训练的 Dense 对照。',18,MUT)
    for x,c,label in [(320,BLUE,'第一批'),(481,TEAL,'第二批')]:
        a.dot(x,161,7,c)
        a.text(x+15,167,label,17,c,650)
    X=lambda v:322+(v-.3)*1190
    a.text(931,167,'第一批',15,BLUE,700,'middle')
    a.text(1011,167,'第二批',15,TEAL,700,'middle')
    for j in [30,40,50,60,70,75]:
        x=X(j/100)
        a.line(x,208,x,544,FAINT)
        a.text(x,198,str(j)+'%',14,MUT,400,'middle')
    methods=[('start','原可学 V · Top-2'),('contrast','只调专家间的差异'),('merged','合并后调幅 · 关闭路由'),('only_experts','只调专家修正'),('whole','共享 V 与专家一起调'),('dense','原 Dense'),('matrix','Dense 调整 V 整张矩阵')]
    for i,(k,label)in enumerate(methods):
        y=232+i*46+int(i>=5)*14
        if i==5:a.line(39,y-31,1032,y-31)
        a.text(39,y+6,label,17,INK,600 if k in ['whole','matrix']else 400)
        vals=[]
        for tag in ['s2','s3']:
            if k in ['start','dense']:
                arm='value' if k=='start'else'dense'
                v=review('memory_'+tag+'_mean').query("arm==@arm & method=='origin'").iloc[0].macro_acc
            else:
                arm='dense' if k=='matrix'else'value'
                v=review('where_'+tag+'_mean').query("block=='v' and arm==@arm and scale_target==@k").iloc[0].macro_acc
            vals.append(v)
        a.line(X(vals[0]),y-4,X(vals[1]),y+4,'#9fb3c2',2)
        for j,(v,c) in enumerate(zip(vals,[BLUE,TEAL])):
            a.dot(X(v),y-4+j*8,7.5,c)
            a.text(931+80*j,y+5,f'{v:.1%}',16,c,650,'middle')
    a.text(39,581,'只调专家差异时保留了共享部分。校准不接收例外标签。未检验跨模型的最优倍率。',16,MUT)
    a.save('10-scale')
if __name__=='__main__':recovery();where()
