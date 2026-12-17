"""Diagnostic only. Count clips, never use display samples for physical areas."""
from pathlib import Path
import numpy as np,json
root=Path(__file__).parent
rows=[]
for v in json.loads((root/'selection.json').read_text())['videos']:
    with np.load(root/(v['event_id']+'.npz')) as d:
        z=np.stack([d[f'z{i}'] for i in range(6)])
        ir=np.stack([d[f'ir{i}'] for i in range(6)])
    assert z.shape==(6,480,480) and ir.shape==(6,96,96)
    change=np.ptp(ir,axis=0).repeat(5,0).repeat(5,1)
    span=np.ptp(z,axis=0)
    row={'id':v['event_id']}
    for t in (40,50):
        all6=((z>=t)&(z<=95)).all(axis=0)
        for key,sel in [('persistent',all6),('near',all6&(span<=1)),('exact',all6&(span==0))]:
            row[key+str(t)]=bool(sel.any())
            row[key+str(t)+'_ir10']=bool((sel&(change>=10)).any())
    row['high_all']=bool((z>95).all(axis=0).any())
    rows.append(row)
totals={k:sum(r[k] for r in rows) for k in rows[0] if k!='id'}
print(totals)
(root/'persistence.json').write_text(json.dumps(dict(totals=totals,windows=rows),indent=2))
