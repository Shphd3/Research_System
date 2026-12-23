"""Read live pod tails, no writes to jobs."""
import re
from pathlib import Path
from datetime import datetime,timezone
r=Path('/data/250010109/MoE_Router/experiments')
for arm,job in zip(('base','unet2','nomix'),('om-6s6pdxbf','om-h3rkfn8v','om-0commqeq')):
    root=r/('1220_nomix' if arm=='nomix' else '1220_pair')/'d384'
    path,=list((root/'acp_receipts/pod').glob('*'+arm+'*.log'))
    rows=re.findall(r'^'+arm+r' (\d+) loss=([^ ]+) sec=([^ ]+).*$',path.read_bytes().replace(b'\x00',b'').decode(errors='replace'),re.M)
    print(datetime.now(timezone.utc).isoformat(),job,arm,rows[-2:],path)
