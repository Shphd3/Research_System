"""Report E23. All inputs saved from the two interventions."""
from stats23 import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import PowerNorm
import io,base64
R=Path(os.environ['ZR']); R.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelcolor':'#26384d','text.color':'#132b42','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afbdc8','xtick.color':'#384d60','ytick.color':'#384d60','svg.fonttype':'none','svg.hashsalt':'E23'})
pal=['#3167bd','#028379','#c05022']
def title(f,h,sub):
    f.text(.035,.926,h,weight='bold',size=16);f.text(.035,.864,sub,color='#496578',size=11)
def export(f,name):
    f.savefig(R/(name+'.svg'),metadata={'Date':None})
    f.savefig(R/(name+'.png'),dpi=165);plt.close(f)
def matrix(step,head=None,savefile=True):
    z=np.load(Z/f'full{step}.npz')
    f,ax=plt.subplots(1,3,figsize=(12.5,5.1))
    f.subplots_adjust(left=.073,right=.89,bottom=.16,top=.725,wspace=.27)
    title(f,'Alignment of all 128 key directions',f'V7-Full   /   Step {step:,}   /   '+('Mean of four KV heads' if head is None else f'KV head {head}')+'   /   1,024 fitting texts   /   Dashed lines mark rank 32')
    for i,a in enumerate([1,4,7]):
        r=ax[i];ranks=[head] if head!=None else range(4)
        M=np.mean([z[f'{a}_{j}_M'] for j in ranks],0)
        heat=r.imshow(M,cmap='magma',norm=PowerNorm(.33,vmin=0,vmax=1),interpolation='nearest')
        r.axvline(31.5,ls='--',color='#dce5e8',alpha=.8,lw=1)
        r.axhline(31.5,ls='--',color='#dce5e8',alpha=.8,lw=1)
        r.set_title('Stage '+'ABC'[i]+f'    K{a} → K{a+1}',pad=12)
        for fun in (r.set_xticks,r.set_yticks):fun([0,31,63,95,127],[1,32,64,96,128])
        r.set_xlabel('Later direction rank')
        if not i:r.set_ylabel('Earlier direction rank')
    c=f.colorbar(heat,cax=f.add_axes([.907,.164,.013,.56]),ticks=[0,.001,.01,.1,.5,1])
    c.set_label('Squared cosine')
    if savefile:export(f,'01_alignment')
    else:
        by=io.BytesIO();f.savefig(by,format='png',dpi=125);plt.close(f)
        return base64.b64encode(by.getvalue()).decode()
def signals():
    f,axs=plt.subplots(1,2,figsize=(12.5,5))
    title(f,'Variance growth and amplification of the earlier signal', 'V7-Full   /   Step 6,000   /   Each point is one of the 49 axes that entered the top 32 on the fitting set.')
    f.subplots_adjust(left=.081,right=.97,top=.73,bottom=.165,wspace=.15)
    for n,(d,r) in enumerate(zip(['web','q'],axs)):
        for i,a in enumerate(['1','4','7']):
            data=[q for q in get('axes6000') if q['domain']==d and q['group']=='SL' and q['stage']==a]
            r.scatter([float(v['ratio']) for v in data],[float(v['slope']) for v in data],marker=['o','s','^'][i],color=pal[i],label='Stage '+'ABC'[i],edgecolors='white',linewidths=.6,s=45)
        r.axhline(1,color='#6c7f90',ls='--',lw=1);r.axvline(1,color='#6c7f90',ls='--',lw=1)
        r.set_title(['512 web documents','512 held-out stems'][n]);r.set_xlabel('Later / earlier variance');r.set_ylim(.25,1.10);r.set_xlim(.25,3.9)
        assert min(z.get_offsets()[:,1].min() for z in r.collections)>.25 and max(z.get_offsets()[:,0].max() for z in r.collections)<3.9
        if not n:r.set_ylabel('Same-axis regression slope')
        if n:r.legend(loc='lower right',frameon=False)
    export(f,'02_coefficients')
def points(ax,labels,sets,legend,colors):
    y=np.arange(len(labels))[::-1]
    ax.axvline(0,ls='--',color='#708090',lw=1)
    ax.set_yticks(y,labels);ax.set_ylim(-.55,len(labels)-.42)
    for j,data in enumerate(sets):
        x,lo,hi=np.array(data).T
        ax.errorbar(x,y+.10-.20*j,xerr=[x-lo,hi-x],label=legend[j],fmt=['o','s'][j],color=colors[j],capsize=3,ms=6,lw=1.65)
    ax.grid(axis='y',alpha=.15)
def obs(rows,adj=False,**kwargs):
    hit=[q for q in rows if all(q[k]==str(v) for k,v in kwargs.items())]
    assert len(hit)==1
    return [float(hit[0][k]) for k in (['mean','lo6','hi6'] if adj else ['mean','lo','hi'])]
def effects():
    f,ax=plt.subplots(1,2,figsize=(12.5,5.1))
    title(f,'Do rising directions matter more than persistent large directions?', 'V7-Full   /   Rising minus persistent large   /   99.17% paired intervals for six contrasts per checkpoint')
    f.subplots_adjust(left=.088,right=.97,top=.72,bottom=.25,wspace=.24)
    for n,r in enumerate(ax):
        d=[]
        for s in ('6000','3000'):
            kw=dict(level='topic-subject') if n==0 else dict(style='matched',metric='low-high')
            d.append([obs(get(('plain' if not n else 'web')+s),True,t=t,group='SL-LL',**kw) for t in (3,6,9)])
        points(r,['L3','L6','L9'],d,['Step 6,000','Step 3,000'],pal[:2])
        r.set_title(['Topic vs. subject  ·  256 families','Low vs. high frequency  ·  512 documents'][n])
        r.set_xlabel(['Difference in margin loss (nat)','Difference in NLL increase (nat/target)'][n])
        r.locator_params(axis='x',nbins=5)
    f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    export(f,'03_tests')
def path():
    f,ax=plt.subplots(1,2,figsize=(12.5,5.1))
    title(f,'Sensitivity to prior occurrences of the target token', 'Post hoc   /   Step 6,000   /   Same K8 and F8   /   Matched attention shift   /   95% document bootstrap intervals')
    f.subplots_adjust(left=.16,right=.975,top=.72,bottom=.25,wspace=.44)
    for n,r in enumerate(ax):
        d=[]
        for t in ('8','9'):
            d.append([obs(get('path6000'),t=t,group=g,metric='loss',freq='low',slice=['repeat','first'][n]) for g in ('LL','SS','SL','rnd')])
        points(r,['Persistent large','Persistent small','Rising','Random'],d,['L8','L9'],[pal[1],pal[2]])
        r.set_title(['Repeated  ·  172 low-frequency targets','First occurrence  ·  460 targets'][n]);r.set_xlim(-.012,.084)
        r.set_xlabel('NLL increase (nat/target)')
    f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    export(f,'04_repeat')
if __name__=='__main__':
    matrix(6000);signals();effects();path()
