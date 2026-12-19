"""Outcome-stratified illustrations. Results are separately measured over all positions."""
from util import *
from word_features import classify,words
from real_results import previous
import sys,math

NOUNS="""art radio coffee water office server piano engine beach engine garden school street camera hair summer store food computer internet library file doctor music box tree wall door kitchen energy phone chair bicycle chocolate airport beach laptop newspaper flower magazine air battery museum football rain weather animal train software network printer hospital park dog cat wine cheese paper article hotel river song horse train house winter owner group plant website member plant camera film picture team bag hotel recipe design machine sound sound cloud milk mountain family sea bread word image page player product city cake oil code house ship school guitar""".split()
def find(stage,seed,arm,source='text'):
    from tokenizers import Tokenizer
    run=ROOT/'remote'/stage/'results/eval'
    name=f's{seed}_{arm}'
    store=run/name/'text.npz'
    assert sha(store)==json.load(open(run/'manifest.json'))['files'][name+'/text.npz']
    tok=Tokenizer.from_file(str(ROOT/'text/tokenizer.json'))
    groups=np.load(ROOT/'text/groups.npy')
    counts=np.load(ROOT/'text/counts.npy')
    docs=np.load(ROOT/source/'eval.npy')
    vocab=tok.get_vocab()
    word=classify(vocab)
    ids={vocab['Ġ'+w] for w in NOUNS if 'Ġ'+w in vocab and groups[vocab['Ġ'+w]]>=2}
    assert len(ids)>5
    seen=previous(docs,len(groups))
    tail=groups[docs[:,1:]]>=2
    with np.load(store) as f:z=dict(f)
    isgood=z['raw_top']==docs[:,1:]
    orig=z['base_top']==docs[:,1:]
    win=(isgood&~orig);lost=(~isgood&orig)
    categories={}
    for key,mask in dict(all=tail|~tail,tail=tail,tail_seen=tail&seen,tail_new=tail&~seen).items():
        categories[key]=dict(n=int(mask.sum()),joint_only=int(win[mask].sum()),vocab_only=int(lost[mask].sum()))
    def clip(row,t):
        return tok.decode(row[max(0,t-10):t+1].tolist()).strip(' \n\t\ufffd')
    def sample(row,i,j):
        y=int(row[j+1]);l=z['raw_loss'][i,j];g=float(z['memory_prior'][i,j])
        p0=math.exp(-z['base_loss'][i,j]);mem=float(z['memory_y'][i,j])
        p=math.exp(-l)
        fixed=math.exp(-z['fixed_loss'][i,j])
        assert abs(p-((1-g)*p0+g*mem))<2.e-6
        assert abs(fixed-((1-g)*p0+g*mem/math.e)/(1-g+g/math.e))<5e-6
        tops={k:tok.decode([int(z[k+'_top'][i,j])]) for k in ['raw','base','fixed']}
        return dict(doc=i,query=j,target=y,word=tok.decode([y]),prefix=clip(row,j),prior=g,
                    vocab=p0,memory=mem,raw=p,fixed=fixed,tops=tops,train=int(counts[y]))
    pairs={'win':[],'loss':[]}
    for i,row in enumerate(docs):
        ids_in_row=set(row.tolist()).intersection(ids)
        if not ids_in_row:continue
        valid={s for s,e,_ in words(row.tolist(),word) if e==s+1}
        for ty in sorted(ids_in_row):
            positions=np.flatnonzero(row==ty)
            if len(positions)<2:continue
            a,b=map(int,positions[:2])
            if a not in valid or b not in valid or b-a<4:continue
            k='win' if win[i,b-1] else 'loss' if lost[i,b-1] else ''
            if not k:continue
            item=[sample(row,i,j-1) for j in (a,b)]
            if any(len(u['prefix'])<14 for u in item):continue
            assert item[0]['memory']==0
            pairs[k].append(item)
    print('available',list(map(len,pairs.values())),categories)
    return dict(key=name,stage=stage,pairs=pairs,flips=categories)

def showcase(stage):
    data=find(stage,2709,'risk_all_10_gridpast1')
    out=ROOT/(stage+'_illustrations');out.mkdir()
    save(out/'options.json',data)
    shutil.copy(HERE/'scenarios.py',out/'scenarios.py')
    seal(out,dict(purpose='select illustrative wins and mistakes, not estimate prevalence'))

if __name__=='__main__':showcase(sys.argv[1])

