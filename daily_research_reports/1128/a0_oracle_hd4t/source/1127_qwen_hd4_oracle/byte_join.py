from pathlib import Path
import json,os,hashlib
import numpy as np
from tokenizers import Tokenizer
P=Path(__file__).resolve().parent
ST=Path('/data/share/Qwen3-0.6B-Base/tokenizer.json')
TT=Path(os.environ.get('QWEN_TEACHER_DIR','/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base'))/'tokenizer.json'
class ByteJoin:
    def __init__(self):
        self.t=Tokenizer.from_file(str(TT))
        letters=list(range(33,127))+list(range(161,173))+list(range(174,256));missing=[i for i in range(256) if i not in letters]
        rev=dict(zip(map(chr,letters+[i+256 for i in range(len(missing))]),letters+missing))
        def vocab(path):
            spec=json.load(path.open());raw={i:bytes(rev[c] for c in s) for s,i in spec['model']['vocab'].items()};return raw
        self.student=vocab(ST);self.teacher=vocab(TT)
    def join(self,sequence):
        pieces=[];seq=np.asarray(sequence);cuts=np.flatnonzero([int(i) not in self.student for i in seq]);last=0
        for end in [*cuts,len(seq)]:
            if end>last:
                src=[self.student[int(i)] for i in seq[last:end]];bb=b''.join(src)
                # Packed sequence cuts may start/end inside one UTF-8 character.
                start=0;stop=len(bb)
                try:rawtext=bb.decode()
                except UnicodeDecodeError:
                    while start<min(4,len(bb)) and (bb[start]&0xc0)==0x80:start+=1
                    try:rawtext=bb[start:].decode()
                    except UnicodeDecodeError as exc:
                        if exc.reason!='unexpected end of data' or exc.end!=len(bb)-start:raise
                        stop=start+exc.start;rawtext=bb[start:stop].decode()
                if rawtext:
                    ids=self.t.encode(rawtext,add_special_tokens=False).ids
                    vs=[self.teacher.get(i) for i in ids]
                    if any(x is None for x in vs):
                        # Preserve literal strings that match the teacher's added-token vocabulary.
                        vs=[v if v is not None else self.t.id_to_token(i).encode() for i,v in zip(ids,vs)]
                    if b''.join(vs)!=bb[start:stop]: raise ValueError('non-identical reconstructed bytes')
                    te=start+np.cumsum(list(map(len,vs)));se=np.cumsum(list(map(len,src)))
                    ii=np.searchsorted(te,se);valid=(ii<len(te))&(te[ii.clip(max=len(te)-1)]==se)&(np.r_[0,se[:-1]]>=start)
                    pieces.append((ids,last+np.flatnonzero(valid),ii[valid]))
            last=int(end)+1
        return pieces
def audit():
    from glob import glob
    path=sorted(glob('/data/250010109/training_data_views/dclm_pair_v1/train/**/*.bin',recursive=True))[0]
    raw=np.memmap(path,mode='r',dtype='uint32')
    # All four reference ranks sampled from the first update, fixed before alignment.
    sample=np.concatenate([np.arange(25)+512*k for k in range(4)])
    rows=[];join=ByteJoin()
    for idx in sample:
        s=raw[idx*2048:(idx+1)*2048];p=join.join(s);m=sum(len(x[1]) for x in p)
        rows.append(dict(sample=int(idx),matched=m,positions=len(s),segments=len(p)))
    total=sum(i['matched'] for i in rows);rec=dict(samples=len(rows),total=len(rows)*2048,matched=total,rate=total/(len(rows)*2048),source=path,rows=rows)
    (P/'train_alignment.json').write_text(json.dumps(rec,indent=2));print(total,rec['total'],rec['rate'])
if __name__=='__main__':audit()
