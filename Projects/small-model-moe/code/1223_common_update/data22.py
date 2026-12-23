from sources import *
from prepare import digest,tok,web
import csv,itertools
W=Path(os.environ['XW']);E=Path(os.environ['XE'])
def basic(t,i,j):
    items=[
    [f'a vector with {j} entries',f'a space of dimension {j}',f'the rank of a {j} by {j} array',f'a linear map into R^{j}',f'an identity operator on R^{j}',f'a system of {j} linear equations',f'the columns of a {j} by 2 array',f'{j} linearly independent vectors'],
    [f'a root at x = {j}',f'a term of degree {j}',f'the factor (x + {j})',f'a monic expression of degree {j}',f'the coefficient of x^{j}',f'a zero of multiplicity {j}',f'the leading power x^{j}',f'a quadratic with constant {j}'],
    [f'a sequence tending to {j}',f'a right hand approach to {j}',f'continuity at x = {j}',f'a horizontal asymptote y = {j}',f'convergence toward {j}',f'a removable singularity at {j}',f'a left hand approach to {j}',f'a jump at x = {j}'],
    [f'an antiderivative of x^{j}',f'the area under y = {j}',f'a definite integral up to {j}',f'a primitive of {j}x',f'a change of variable u = {j}x',f'the area from zero to {j}',f'a constant of integration equal to {j}',f'a Riemann sum with {j} intervals'],
    [f'a spring constant of {j} N/m',f'a vibrating mass of {j} kg',f'a normal mode at {j} Hz',f'a pendulum of length {j} m',f'a restoring force of {j} N',f'{j} masses linked by springs',f'an oscillation period of {j} s',f'a displacement amplitude of {j} cm'],
    [f'a flywheel of mass {j} kg',f'a torque of {j} Nm',f'a disk of radius {j} m',f'an angular speed of {j} rad/s',f'a rotational inertia of {j} kg m^2',f'a lever arm of {j} m',f'a wheel turning at {j} rpm',f'a spinning rod of length {j} m'],
    [f'a point charge of {j} nC',f'an electric potential of {j} V',f'a static electric field of {j} V/m',f'a charged sphere of radius {j} cm',f'an electric dipole of length {j} cm',f'a capacitor of {j} nF',f'{j} stationary charges',f'an attractive Coulomb force of {j} N'],
    [f'a coil with {j} turns',f'a magnetic flux of {j} Wb',f'an induced voltage of {j} V',f'a magnetic field of {j} T',f'a rotating loop of area {j} m^2',f'a solenoid of {j} turns',f'a changing flux of {j} Wb/s',f'an inductor of {j} H']]
    s=items[t][i];return ['Give an example involving '+s+'.','How would you describe '+s+'?']
def combo(t,g,i,b):
    # Four contexts × four settings × two counterfactuals per topic.
    a=2+i; c=1+g;u=2+b; v=a+b; m=a+3; q=3+g
    if t==0:
        n=m+g
        return [f'A linear map from dimension {n} to dimension {q} has rank {u}. Find its nullity.',f'The image of a map from R^{n} to R^{q} has dimension {u}. How many dimensions are in the kernel?'],n-u
    if t==1:
        return [f'A monic polynomial has degree {m+g}. Divide out the factor (x - {q})^{u}. What degree remains?',f'The highest power is {m+g}. Removing {u} copies of the linear factor x - {q} leaves a quotient of what degree?'],m+g-u
    if t==2:
        return [f'As x tends to {q}, what does {a}x + {u} approach?',f'Find the limiting value of {u} + {a} times t as t approaches {q}.'],a*q+u
    if t==3:
        return [f'Find the area under the constant function y = {a} from x = {c} to x = {c+u}.',f'Accumulate the constant rate {a} between times {c} and {c+u}. What is the definite integral?'],a*u
    if t==4:
        return [f'Two masses of {a} kg each have outer springs of stiffness {a*u} N/m and a middle spring of stiffness {c} N/m. Find the squared angular frequency for in-phase motion.',f'Two identical {a} kg carts joined by a {c} N/m spring move together. Each cart has a {a*u} N/m spring to a wall. What is the symmetric mode angular frequency squared?'],u
    if t==5:
        return [f'A flywheel starts at {c} rad/s with rotational inertia {a}. A constant torque of {a*u} is applied in SI units. Find the angular acceleration.',f'A net moment of {a*u} Nm acts on a disk of moment of inertia {a} kg m^2 spinning at {c} rad/s. What is its angular acceleration in rad/s^2?'],u
    if t==6:
        return [f'A charge of {u} C crosses a potential difference of {a} V over {c} m in a static electric field. Find the magnitude of the work in joules.',f'What is the absolute energy change in J when a {u} coulomb particle moves {c} metres through a voltage drop of {a} volts?'],a*u
    return [f'The magnetic flux per turn in a coil of {a} turns increases by {c*u} Wb in {c} s. Find the magnitude of the average induced emf in volts.',f'Over {c} seconds the flux through each of {a} loops changes by {c*u} webers. What is the absolute mean voltage?'],a*u
def generate():
    data=[]
    def add(split,j,t,texts,**kw):
        for w,s in enumerate(texts):data.append(dict(split=split,id=j,t=t,w=w,text=s,**kw))
    for t in range(8):
        for i,j in itertools.product(range(8),range(2,10)):add('base',64*t+8*i+j-2,t,basic(t,i,j))
        for g,i in itertools.product(range(4),repeat=2):
            pair=[combo(t,g,i,b) for b in range(2)]
            for b,(texts,ans) in enumerate(pair):
                j=t*32+g*8+i*2+b
                add('new',j,t,texts,y=ans,z=pair[1-b][1])
    for a in readset('questions'):
        data.append(dict(split=a['fold'],id=a['fam'],t=a['leaf'],w=a['style'],text=a['stem']))
    for split,n in zip(['base','fit','new','hold'],[512,256,256,256]):
        ds=[v for v in data if v['split']==split]
        assert len(ds)==n*2==len(set((a['id'],a['w']) for a in ds))
    # Exact duplicates are prohibited within and across splits.
    import collections
    dup=[s for s,count in collections.Counter(a['text'] for a in data).items() if count>1]
    print('duplicates',len(dup),dup[:2]);assert not dup
    (E/'items.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in data))
def pages():
    seen=set()
    for path in [G.parent/'1222_stage_write/index.csv',G.parent/'1223_write_mechanism/index.csv',G.parent/'1223_write_mechanism/spectrum_index.csv',Path(os.environ['EV_OUT'])/'documents_index.csv']:
        seen.update(a['prefix'] for a in csv.DictReader(open(path)))
    rows=[];xs=[]
    for i,s in web(269):
        if i<24000:continue
        x=tok.encode(s[:1802],add_special_tokens=False).ids[:129];h=digest(x)
        if len(x)<129 or h in seen:continue
        rows.append((i,h));seen.add(h);xs.append(x)
        if len(xs)==512:break
    assert len(xs)==512
    np.save(W/'pages.npy',np.asarray(xs,dtype='int32'))
    (E/'pages.csv').write_text('row,prefix\n'+''.join(f'{i},{h}\n' for i,h in rows))
def manifest():
    old=json.load(open(G/'assets.json'))
    assets=[z for z in old['assets'] if z['id'] in ('hrj_gpt2_tokenizer_1219','h21_questions','h21_base_61036','h21_src_base')]
    assert len(assets)==4
    for z in assets:assert sha(Path(z['locations'][0]['path']))==z['identity']['file_sha256']
    for key,p in [('items',E/'items.jsonl'),('pages',W/'pages.npy'),('freq',TOP/'1220_pair/d384/input/tok_bucket.npy')]:
        h=sha(p)
        if key=='freq':assert h==json.load(open(ck('base',61036).parent/'config.json'))['data_sha256'][p.name]
        assets.append(dict(id='h22_'+key,title_cn=key,category='dataset',payload_status='SOURCE_FILES_PRESENT',identity={'file_sha256':h},locations=[dict(path=str(p),expected='file')]))
    path=E/'assets.json';path.write_text(json.dumps(dict(schema_version=1,projects=[],assets=assets),indent=2))
    subprocess.run(['python','tools/check_assets.py','--catalog',str(path),'--strict']+sum([['--asset',v['id']] for v in assets],[]),check=True)
if __name__=='__main__':generate();pages();manifest()
