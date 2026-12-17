from pathlib import Path
import numpy as np,json,sys,subprocess
from PIL import Image,ImageDraw,ImageFont
import cartopy.io.shapereader as shp
from pyproj import Transformer
out=Path(__file__).parent/'full_archive_qi_gt050_rdt_overlap_20261214/green100'
vs=json.loads((out/'selection.json').read_text())['videos']
T=Transformer.from_crs(4326,'+proj=geos +lon_0=9.5 +h=35785831 +a=6378169 +rf=295.488065897014 +units=m +no_defs',always_xy=True)
coast=[]
for geom in shp.Reader(shp.natural_earth('50m','physical','coastline')).geometries():
    for part in getattr(geom,'geoms',[geom]):
        a,b,c,d=part.bounds
        if c< -21 or a>41 or d<29 or b>61:continue
        x,y=T.transform(*part.xy);coast.append(np.c_[x,y])
colors=['#3b82f6','#fae014','#ff8800','#eb0055','#00b050']
keys=['rdt1','rdt2','rdt3','rdt4','radar']
stops=[-32,0,20,40,60,95,327.5]
greens=[[218,255,214],[151,248,158],[63,237,108],[0,185,69],[0,102,43],[0,53,28],[0,20,7]]
def color(a,x,p):
    return np.stack([np.interp(a,x,k) for k in zip(*p)],axis=-1).round().astype('uint8')
def scale(a):return Image.fromarray(a).resize((480,480),Image.Resampling.NEAREST)
f=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17);bold=ImageFont.truetype('C:/Windows/Fonts/seguisb.ttf',21)
def render(n,v):
    eid=v['event_id'];folder=out/f'{n:03}';folder.mkdir(exist_ok=True)
    if (folder/'verified.json').exists():return
    rows=json.loads((out/(eid+'.json')).read_text())
    with np.load(out/(eid+'.npz')) as file:d={k:file[k] for k in file.files}
    x0,x1,y0,y1=d['ce'];lines=[]
    for p in coast:
        if p[:,0].max()<x0 or p[:,0].min()>x1 or p[:,1].min()>y1 or p[:,1].max()<y0:continue
        a=(p-[x0,y1])*[480/(x1-x0),480/(y0-y1)]
        for seg in np.split(a,np.where(~np.isfinite(a).all(axis=1))[0]):
            seg=seg[np.isfinite(seg).all(axis=1)]
            if len(seg)>1:lines.append(seg.flatten().tolist())
    def context(im):
        draw=ImageDraw.Draw(im,'RGBA')
        for line in lines:draw.line(line,(60,70,83,165),1)
    frames=[];stats=[]
    for i,row in enumerate(rows):
        ir=d[f'ir{i}'];wv=d[f'wv{i}'];z=d[f'z{i}'];ok=np.isfinite(z)
        assert ok.sum()==row['samples'] and np.isfinite(ir+wv).all()
        assert not ok.any() or (z[ok].min()>=-32 and z[ok].max()<=327.5)
        grey=scale(color(ir,[200,270],[[255]*3,[0]*3]));context(grey)
        btd=scale(color(wv-ir,[-5,0,5],[[33,102,172],[255]*3,[178,24,43]]));context(btd)
        overlay=Image.fromarray(color(np.nan_to_num(z),stops,greens));overlay.putalpha(Image.fromarray(ok.astype('uint8')*255))
        compare=btd.copy();draw=ImageDraw.Draw(compare)
        for key,c in zip(keys,colors):
            k=f'{key}{i}';start=0
            for end in d[k+'o']:
                if end-start>=2:draw.line(d[k][start:end].flatten().tolist(),c,2)
                start=end
        for key,img in [('ir',grey),('wv',btd),('z',overlay),('ref',compare)]:img.save(folder/f'{i}{key}.png',compress_level=2)
        im=Image.new('RGB',(1496,638),'#f5f8fa');dr=ImageDraw.Draw(im)
        def label(x,y,s,font=f,c='#19334a'):dr.text((x,y),s,font=font,fill=c)
        label(14,6,f"{n:03}   /   {eid}      ·      "+row['time'][:16].replace('T',' ')+' UTC',bold)
        blend=Image.blend(grey,Image.alpha_composite(grey.convert('RGBA'),overlay).convert('RGB'),.32)
        for x,title,img in zip([12,508,1004],['IR 10.8   ·   200–270 K','IR 10.8  +  OPERA   ·   QI > 0,5   ·   α 0,32','WV 6.2 − IR 10.8   ·   contorni RDT e radar'],[grey,blend,compare]):
            label(x,39,title);im.paste(img,(x,68))
        label(12,556,'Freddo                                         Caldo')
        label(508,556,'Riflettività OPERA   ·   dBZ   ·   scala a tratti')
        label(1004,556,'−5 K                                0                              +5 K')
        for x,limits,pal in [(12,[200,270],[[255]*3,[0]*3]),(508,stops,greens),(1004,[-5,0,5],[[33,102,172],[255]*3,[178,24,43]])]:
            bar=color(np.linspace(0,len(limits)-1,470),range(len(limits)),pal)
            im.paste(Image.fromarray(np.tile(bar[None],(10,1,1))),(x,584))
        for j,s in enumerate(stops):label(508+j*71,599,str(s))
        label(12,600,'Nessuna soglia di intensità nel pannello centrale')
        for j,(s,c) in enumerate(zip(['Fredda','Sviluppo','Matura/dec.','OT','Radar'],colors)):
            x=[1004,1096,1196,1320,1385][j];dr.rectangle((x,606,x+11,617),fill=c);label(x+15,599,s)
        if i==0:im.save(folder/'preview.png')
        frames.append(im.tobytes());stats.append([row['time'],row['lo'],row['hi'],int((z>95).sum()),row['samples'],row['weak']])
    path=folder/'video.mp4'
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1496x638','-r','2','-i','-','-c:v','libx264','-threads','2','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],input=b''.join(frames),check=True)
    test=subprocess.check_output(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','framemd5','-'])
    assert len([l for l in test.splitlines() if not l.startswith(b'#')])==6
    (folder/'verified.json').write_text(json.dumps(stats))
    print(n,flush=True)
if __name__=='__main__':
    for n,v in enumerate(vs,1):
        if n%2==int(sys.argv[1]) and (out/(v['event_id']+'.npz')).exists():render(n,v)
