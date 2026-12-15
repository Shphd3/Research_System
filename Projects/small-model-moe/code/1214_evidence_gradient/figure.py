"""Pack the local interactive diagram from the checked CSVs. No network requests."""
from panel import OUT,HERE
import csv,json,sys
from pathlib import Path

def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def cols(r,keys):return [round(float(r[k]),9) for k in keys.split()]
def pack(model,l):
    root=OUT/'results'/model;measure=root/f'L{l}';audit=OUT/'audit'/model
    s={}
    s['name']=('Qwen3-8B' if model=='qwen8' else 'Qwen3-0.6B')+'-Base  L'+str(l)
    s['case']={r['kind']+str(r['order']):cols(r,'gap new_gap nll') for r in read(root/'paired.csv') if r['fact']=='4037342'}
    s['one']={r['block']+r['reference']:cols(r,'original_sq projected_sq kappa') for r in read(measure/'examples.csv') if r['kind']=='qa'}
    s['pass']={r['role']+r['kind']:[int(r['success_both_orders']),int(r['facts'])] for r in read(root/'behavior.csv') if r['selection']=='selected' and r['subset']=='any' and r['relation']=='all'}
    s['curve']={r['block']+r['reference']+r['rank']:cols(r,'kappa author director genre screenwriter coverage') for r in read(measure/'overlap.csv') if r['reference'] in ['hot_qa','hot_copy','wiki_text','cold_qa_128','cold_copy_128']}
    s['weights']={r['block']+r['relation']:cols(r,'prior_weight mean_grad_sq denominator_share') for r in read(audit/'composition.csv') if int(r['layer'])==l and r['reference']=='hot_qa'}
    s['boot']={r['block']:cols(r,'diff p025 p975 positive_trials') for r in read(audit/'refit.csv') if int(r['layer'])==l}
    return s
if __name__=='__main__':
    data=[pack('qwen8',28),pack('qwen8',24),pack('qwen06',19)]
    dst=Path(sys.argv[1]);dst.mkdir(exist_ok=True,parents=True)
    (dst/'overlap.html').write_text((HERE/'figure.template.html').read_text().replace('__MEASURES__',json.dumps(data,ensure_ascii=False,separators=(',',':'))))
