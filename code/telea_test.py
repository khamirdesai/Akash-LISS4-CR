import numpy as np, cv2, json, sys, os
sys.path.insert(0,"hfdl/05_isro_experiments/experiments")
import torch; torch.set_num_threads(1)
import crlib_sota as S, r35_core as R35
X=np.load("testset/cloudy.npy",mmap_mode="r");Y=np.load("testset/target.npy",mmap_mode="r");M=np.load("testset/cloudmask.npy",mmap_mode="r")
meta=json.load(open("testset/meta.json")); ids=[m['i'] for m in meta if m['regime']=='ordinary'][:20]
for mode in ["f32","u16"]:
    ps=[];dt=[]
    for i in ids:
        x=np.asarray(X[i],np.float32); cp=np.asarray(M[i],np.float32); m=cv2.dilate((cp>0.5).astype(np.uint8),np.ones((3,3),np.uint8))
        if mode=="f32": out=np.stack([cv2.inpaint(b,m,5,cv2.INPAINT_TELEA) for b in x])
        else: out=np.stack([cv2.inpaint((np.clip(b,0,1)*65535).astype(np.uint16),m,5,cv2.INPAINT_TELEA).astype(np.float32)/65535 for b in x])
        xt=torch.from_numpy(x)[None]; o=R35.composite(torch.from_numpy(out)[None].clamp(0,1),xt,torch.from_numpy(cp)[None,None],use_head=False)[0]
        y=torch.from_numpy(np.asarray(Y[i],np.float32))[None]
        ps.append(float(S.psnr(o,y))); dt.append(float(R35.detail_ratio(o,y).mean()))
    print(mode, np.mean(ps).round(2), np.median(dt).round(2), 'raw range', out.min(), out.max())
