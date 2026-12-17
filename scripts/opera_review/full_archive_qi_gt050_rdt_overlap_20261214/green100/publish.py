from pathlib import Path
import json
from PIL import Image
root=Path(__file__).parent
vs=json.loads((root/'selection.json').read_text())['videos']
cases=[]
for i,v in enumerate(vs,1):
    e=v['source_event'];d=root/f'{i:03}'
    assert (root.parent/'render/videos'/(v['event_id']+'.mp4')).is_file()
    rows=json.loads((d/'verified.json').read_text())
    for j in range(6):
        for k in ['ir','wv','ref','z']:Image.open(d/f'{j}{k}.png').verify()
    cases.append(dict(id=v['event_id'],area=v['crop_metrics']['intersection_area']['max'],loc=f"{e['latitude']:.2f}° N · {abs(e['longitude']):.2f}° "+('E' if e['longitude']>=0 else 'W'),rows=rows))
assert len(set(v['id'] for v in cases))==100
(root/'cases.js').write_text('const cases='+json.dumps(cases)+';',encoding='utf8')
r=[x for c in cases for x in c['rows']]
print(len(r),sum(x[3]>0 for x in r),sum(any(x[3] for x in c['rows']) for c in cases),sum(x[5]>0 for x in r),min(x[1] for x in r if x[4]),max(x[2] for x in r if x[4]),cases[-1]['area'],[i for i,c in enumerate(cases,1) if any(x[2] and x[2]>128 for x in c['rows'])])
