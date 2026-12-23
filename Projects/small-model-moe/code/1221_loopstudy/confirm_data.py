"""Build disjoint S6 controlled replication. No model output in this step."""
from pathlib import Path
import sys
p=Path(__file__).with_name('news_data.py')
src=p.read_text().split('news_iter=')[0]
exec(src)
seen.update(key(x) for file in o.glob('data_*.npz') if file.stem.split('_')[1] in ['fit','dev','test','long'] for x in np.load(file)['ids'])
news_iter=iter(enumerate(news[8605:],8605))
info=[];labs=[]
body=p.read_text().split('    for d,stream in ',1)[1].split("write(l/'documents.csv'")[0]
job='for split,n,shard,sz in [("extra",1024,276,145),("far",256,277,529)]:\n    for d,stream in '+body
exec(job)
write(l/'confirm_documents.csv',info)
write(o/'confirm_index.csv',labs)
