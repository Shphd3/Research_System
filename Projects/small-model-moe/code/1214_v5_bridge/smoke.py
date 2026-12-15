from paired import *
from static import capture_readout,variants
if __name__=='__main__':
    seed()
    for name in sys.argv[2:]:
        r,idx,tab=flowset(name)
        model=FrozenLM(CONFIG,CONFIG['checkpoints'][name])
        for k in CONFIG['checkpoints'][name]['layers']:
            d=WORK/sys.argv[1]/name/f'L{k}'
            e=Native(name,k,r[:706],model)
            setup_smoke(e,d)
            y,z,test=capture_readout(model,[k],[r[0],r[315]],True)
            note('margin error',test)
            dump(d/'margin_check.json',test)
            del e
        del model;gc.collect();torch.cuda.empty_cache()
