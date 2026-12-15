from analysis import *
def run():
    cases=frame('case_metrics');t=frame('layer_trajectories');p=frame('module_patches')
    met=[]
    def put(model,corpus,group,field,vs,fam):
        met.append(dict(zip(('model','corpus','group','metric','estimate','ci_low','ci_high','n','families'),[model,corpus,group,field,*boots(vs,fam)])))
    for m in BASE:
        prec=frame('fp32_readout_'+m)
        for src in ('proof','natural'):
            g=cases[(cases.model==m)&(cases.corpus==src)&cases.actual_wrong].merge(prec[prec.corpus==src],on=['id','family','corpus','model'],suffixes=('','_prec'))
            for subset,df in [('all_errors',g),('both_bf16_cutoffs',g[(abs(g.screen_orig-g.screen_flip)>=.25)&g.eligible]),('fp32_eligible',g[abs(g.orig_prec-g.flip_prec)>=.25])]+[(f'mode_{mode}',g[g['mode']==mode]) for mode in g['mode'].unique()]:
                for k in ('old','old_vs_random','new','new_vs_random','ov','ov_vs_random','sensitivity_prec'):
                    if k in df:put(m,src,subset,k,df[k],df.family)
            # Family-paired historic/new differences wherever both have eligible wrong cases.
            if src=='proof':
                old=pd.read_csv(OLD/'joint_head_raw.csv')
                u=old[(old.model==m)&(old.group=='wrong')].dropna(subset=['core_recovery']).groupby('family').core_recovery.mean()
                v=g.dropna(subset=['old']).groupby('family').old.mean()
                d=(v-u).dropna();put(m,src,'shared_historical_families','r3_minus_r2_old',d,d.index)
    write('robustness',met)
    rows=[]
    for (model,src),tt in t.groupby(['model','corpus']):
        ids=cases[(cases.model==model)&(cases.corpus==src)&cases.actual_wrong].id
        tt=tt[tt.id.isin(ids)]
        z=tt.groupby('layer').mean(numeric_only=True)
        if not len(z):continue
        lastneg=0
        for _,g in tt.groupby('id'):
            if g.lens_orig.iloc[-1]<0 and any(g.lens_orig.iloc[:-1]>0):lastneg+=1
        pen=z.iloc[len(z)//2:]
        which=min([(pen[k].min(),int(pen[k].idxmin()),k) for k in ('attn_orig','mlp_orig')])
        sig=min([(pen[k].min(),int(pen[k].idxmin()),k) for k in ('premise_attn','premise_mlp')])
        minlayer=int(pen.premise_lens_change.idxmin())
        pp=p[(p.model==model)&(p.corpus==src)&p.id.isin(ids)]
        maxp=None
        if len(pp):
            v=pp.groupby(['layer','module']).vs_random.mean().dropna()
            if len(v):maxp=[int(v.idxmax()[0]),v.idxmax()[1],float(v.max())]
        rows.append(dict(model=model,corpus=src,count=len(ids),initial_positive_then_wrong=lastneg,mean_lens_first=z.lens_orig.iloc[0],mean_lens_last=z.lens_orig.iloc[-1],largest_downstream_loss_layer=int(pen.lens_change.idxmin()),largest_downstream_loss=float(pen.lens_change.min()),negative_write_layer=which[1],negative_write_module=which[2],negative_write=which[0],flip_signal_drop_layer=minlayer,flip_signal_drop=pen.premise_lens_change.loc[minlayer],flip_write_layer=sig[1],flip_write_module=sig[2],flip_write_value=sig[0],highest_patch_excess=json.dumps(maxp)))
    write('localization',rows)
if __name__=='__main__':run()
