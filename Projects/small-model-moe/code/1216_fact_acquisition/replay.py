"""Independent CPU replay. Only the original dev prompts. No train/confirm/alternate prompts."""
import os,sys,json,time,importlib.util
from pathlib import Path
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import torch
torch.set_num_threads(7)
find=importlib.util.find_spec
importlib.util.find_spec=lambda name,*a,**k:None if name.split('.')[0] in ['torchvision','librosa','torchaudio','accelerate','flash_attn','apex'] else find(name,*a,**k)
import transformers
from transformers import Qwen3ForCausalLM,AutoTokenizer
V=Path(os.environ['V']);out=Path(os.environ['A10'])
p=Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
print('start',torch.__version__,transformers.__version__,flush=True)
tok=AutoTokenizer.from_pretrained(p,local_files_only=True,padding_side='left')
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
args={'dtype' if transformers.__version__.startswith('5') else 'torch_dtype':torch.float32}
m=Qwen3ForCausalLM.from_pretrained(p,local_files_only=True,attn_implementation='sdpa',**args).cpu().eval().requires_grad_(False)
print('loaded',tok.pad_token_id,m.config.eos_token_id,flush=True)
old=json.load(open(V/'roles.json'))['old']['fit']
items=[(r['fact'],'old',r['question']+'\nAnswer:') for r in old]
for r in map(json.loads,open(V/'facts.jsonl')):
    if r['seed'] not in (1216101,1216102):continue
    items.extend([(r['fact'],'A',f"The {r['year']} film {r['title']} was directed by"),(r['fact'],'B',f"Who directed the {r['year']} film {r['title']}?\nAnswer:"),(r['fact'],'prefix',r['sentence'][:r['span'][0]].rstrip())])
with torch.inference_mode(),(out/'native.jsonl').open('w') as f:
    for i in range(0,len(items),72):
        batch=items[i:i+72];tick=time.monotonic()
        x=tok([a[2] for a in batch],padding=True,add_special_tokens=False,return_tensors='pt')
        # Keep EOS text. Compare the answer only to the first EOS. No recycling of other prompts.
        z=m.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,max_new_tokens=16,do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id)
        for (fid,k,prompt),ids in zip(batch,z[:,x.input_ids.shape[1]:].tolist()):
            text=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            print(json.dumps(dict(fact=fid,form=k,generated=text,ids=ids),ensure_ascii=False),file=f)
        f.flush()
        print(i,len(batch),time.monotonic()-tick,flush=True)
(out/'native.done').write_text(json.dumps(dict(n=len(items),torch=torch.__version__,transformers=transformers.__version__,mode='cpu fp32 HF generate')))
