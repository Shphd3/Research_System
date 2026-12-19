"""Final cross-table audits. Run after creating all scientific archives."""
from measure import *
def repeat(stage,attempt='r01'):
    f=OUT/f'e05_{stage}_{attempt}'
    a=pd.read_csv(f/'p2.csv');b=pd.read_csv(f/'p3.csv')
    top=pd.read_csv(f/'p3_replay.csv')
    assert np.allclose(b.target_only,top.rule)
    assert np.allclose(b.wait,top.joint)
    for k,table in [('p2',a),('p3',b)]:
        curve=pd.read_csv(f/f'{k}_curves.csv')
        curves=curve[curve.epoch>=3].groupby(['world','arm','rate'],sort=True).ever.agg(['count','sum']).reset_index()
        ref=table.merge(curves,on=['world','arm','rate'],validate='one_to_one')
        assert (ref['count']==62).all()
        assert np.allclose(3+ref['count']-ref['sum'],ref.wait)
        assert len(ref)==len(table)
        assert np.allclose(table.ever*42+table.censored,42)
        assert (table.stable<=table.ever).all()
    print('risk set wait identities OK',stage,len(a),len(b))
if __name__=='__main__':repeat(*sys.argv[1:])
