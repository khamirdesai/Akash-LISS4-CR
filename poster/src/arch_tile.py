import os, sys, json, numpy as np, torch, cv2
"""Run the released cascade on one benchmark tile and write the images of the architecture figure.
Usage: python arch_tile.py 1306 bench_1306.npz   (npz with cloudy, target, cloud_opacity, radar, terrain)"""
NPZ=os.path.abspath(sys.argv[2]) if len(sys.argv)>2 else None
HERE=os.path.dirname(os.path.abspath(__file__)); APP=os.path.join(HERE,"..","..","demo","space"); sys.path.insert(0, APP); os.chdir(APP)
import app as A, liss4_min as M
from PIL import Image
S=A.S; i=int(sys.argv[1]); out=os.path.join(HERE,"img2")
d=np.load(NPZ if NPZ else os.path.join(A.EX,f"bench_{i}.npz"))
T=lambda k: torch.from_numpy(np.ascontiguousarray(d[k],np.float32))[None]
x,sar,dem,y=T("cloudy"),T("radar"),T("terrain"),T("target"); cm=T("cloud_opacity")[:,None]
with torch.no_grad(): s1=A.AC.reconstruct(A.STAGE1,x,sar,dem,cm)
s1n=s1[0].numpy(); cp=d["cloud_opacity"].astype(np.float32)
with torch.no_grad(): dh=M.apply_dehaze(A.STAGE2,s1n,cp=cp,device="cpu")
fin=M.level_match(dh,cp)
ps=lambda a: S.psnr(torch.from_numpy(np.ascontiguousarray(a,np.float32))[None],y).item()
cl=(cp>0.5).astype(np.uint8); dist=cv2.distanceTransform(cl,cv2.DIST_L2,5)
trust=np.where(cl==0,0,np.where(dist>128,2,1))
lohi=A.stretch_from(d["target"])
def up(a,name):
    Image.fromarray(a).resize((768,768),Image.LANCZOS).save(f"{out}/arch_{name}.jpg",quality=94)
up(A.to_rgb(d["cloudy"],A.stretch_from(d["cloudy"])),"cloudy"); up(A.to_rgb(d["target"],lohi),"target"); up(A.to_rgb(s1n,lohi),"stage1"); up(A.to_rgb(fin,lohi),"final")
def sar_rgb(vv):   # as the paper / demo/build_assets.py: Sentinel-1 VV as grey, 2-98 % stretch
    lo,hi=np.percentile(vv,2),np.percentile(vv,98); g=(np.clip((vv-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8); return np.dstack([g,g,g])
def dem_rgb(elev,shade):   # as the paper: hypsometric colour modulated by hillshade
    import matplotlib; matplotlib.use("Agg"); from matplotlib import colormaps
    lo,hi=np.percentile(elev,1),np.percentile(elev,99.5)
    c=colormaps["terrain"](0.25+0.75*np.clip((elev-lo)/max(hi-lo,1e-6),0,1))[...,:3]
    return (np.clip(c*(0.35+0.85*np.clip(shade,0,1)[...,None]),0,1)*255).astype(np.uint8)
up(sar_rgb(d["radar"][0]),"radar"); up(dem_rgb(d["terrain"][0],d["terrain"][1]),"hillshade"); up(A.gray(cp,0,1),"gate")
tm=np.zeros((256,256,3),np.uint8); tm[trust==0]=(233,230,238); tm[trust==1]=(91,45,158); tm[trust==2]=(184,50,74); up(tm,"trust")
r=dict(tile=i,stage1=round(ps(s1n),2),dehaze=round(ps(dh),2),final=round(ps(fin),2),observed=float((trust==0).mean()),recon=float((trust==1).mean()),extra=float((trust==2).mean()))
print(json.dumps(r)); json.dump(r,open(f"{out}/arch.json","w"))
