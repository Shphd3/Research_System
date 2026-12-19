"""Conservative word-spans with training frequencies using the actual byte-BPE.
Only spans with a recoverable boundary and a literal leading space are scored.
No decoded corpus text is stored. Invoked on EVAL after model selection is locked.
"""
import re,sys
from collections import Counter
from util import *

def classify(vocab):
    start=['']*len(vocab)
    continuation=['']*len(vocab)
    boundary=[False]*len(vocab)
    for s,i in vocab.items():
        if re.fullmatch('Ġ[A-Za-z]+',s):start[i]=s[1:]
        if re.fullmatch('[A-Za-z]+',s):continuation[i]=s
        boundary[i]=s.startswith(('Ġ','Ċ','ĉ','č')) or s[0] in '.,:;?!()[]{}"/'
    return start,continuation,boundary

def words(row,lex):
    initial,extra,boundary=lex
    # The final token has no visible evidence of a right boundary, even if it
    # happens to be a standalone BPE symbol in the tokenizer.
    for a in range(1,len(row)-1):
        word=initial[row[a]]
        if not word:continue
        b=a+1
        while b<len(row) and extra[row[b]]:
            word+=extra[row[b]]
            b+=1
        if b<len(row) and boundary[row[b]]:yield a,b,word

def build(split):
    home=ROOT/'text'
    v=json.load(open(home/'tokenizer.json'))['model']['vocab']
    lex=classify(v)
    train=np.load(home/'train.npy',mmap_mode='r')
    counts=Counter()
    for row in train:
        counts.update(w for _,_,w in words(row.tolist(),lex))
    print('Training word spans',sum(counts.values()),len(counts),flush=True)
    data=np.load(home/f'{split}.npy',mmap_mode='r')
    docs=[]
    for i,row in enumerate(data):
        seen=set()
        for a,b,word in words(row.tolist(),lex):
            docs.append([i,a-1,b-1,counts[word],word in seen])
            seen.add(word)
    spans=np.asarray(docs,dtype=np.int32)
    folder=ROOT/('corpus_words_'+split)
    folder.mkdir()
    np.save(folder/'spans.npy',spans)
    shutil.copy(HERE/'word_features.py',folder/'word_features.py')
    bins=np.bincount(np.searchsorted([0,10,100],spans[:,3]),minlength=4)
    print('counts',bins,flush=True)
    seal(folder,dict(parent=sha(home/'manifest.json'),partition=split,rows=len(data),
         training_spans=sum(counts.values()),training_types=len(counts),word_spans=len(spans),
         columns=['doc','prediction_start','prediction_end_exclusive','train_count','previous_scored_occurrence'],
         categories=bins.tolist()))
if __name__=='__main__':build(sys.argv[1])

