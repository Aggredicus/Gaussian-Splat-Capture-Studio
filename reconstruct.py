"""CPU multiview geometry and Gaussian initialization. Not neural 3DGS training."""
import cv2 as cv
import numpy as np
from pathlib import Path
import json
from scipy.spatial import cKDTree
from scipy.optimize import least_squares


def sample_video(path, count=28, maxdim=960):
    cap=cv.VideoCapture(str(path)); n=int(cap.get(cv.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv.CAP_PROP_FPS)
    if n<3: raise ValueError('Video must have at least three readable frames.')
    frames=[]; indices=[]
    for ix in np.unique(np.linspace(0,n-1,min(n,count)).astype(int)):
        cap.set(cv.CAP_PROP_POS_FRAMES,int(ix)); ok,im=cap.read()
        if not ok: continue
        h,w=im.shape[:2]; s=min(1,maxdim/max(h,w)); im=cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA) if s<1 else im
        if frames and np.mean(cv.absdiff(im,frames[-1]))<1.1: continue
        frames.append(im); indices.append(int(ix))
    cap.release()
    if len(frames)<3: raise ValueError('Too little camera movement or unreadable video.')
    return frames, indices, fps


def project(K,R,t,X):
    q=X@R.T+t.reshape(1,3); v=q@K.T; return v[:,:2]/np.maximum(v[:,2:3],1e-8),q[:,2]


def triang(K,pa,pb,a,b):
    Ra,ta=pa; Rb,tb=pb
    X=cv.triangulatePoints(K@np.column_stack((Ra,ta)),K@np.column_stack((Rb,tb)),a.T,b.T).T
    X=X[:,:3]/np.where(abs(X[:,3:4])>1e-10,X[:,3:4],np.nan)
    ua,za=project(K,Ra,ta,X); ub,zb=project(K,Rb,tb,X)
    Ca=-Ra.T@ta; Cb=-Rb.T@tb
    va=X-Ca; vb=X-Cb
    cos=np.sum(va*vb,axis=1)/np.maximum(np.linalg.norm(va,axis=1)*np.linalg.norm(vb,axis=1),1e-9)
    angle=np.arccos(np.clip(cos,-1,1))*180/np.pi
    good=np.isfinite(X).all(1)&(za>0)&(zb>0)&(np.linalg.norm(ua-a,axis=1)<2.5)&(np.linalg.norm(ub-b,axis=1)<2.5)&(angle>0.8)&(angle<65)
    return X,good,angle


def match(desc1,desc2):
    if desc1 is None or desc2 is None or min(len(desc1),len(desc2))<2: return np.empty((0,2),int)
    matcher=cv.BFMatcher(cv.NORM_L2)
    m=matcher.knnMatch(desc1,desc2,k=2); rev=matcher.knnMatch(desc2,desc1,k=2)
    r={a.queryIdx:a.trainIdx for pair in rev if len(pair)==2 for a,b in [pair] if a.distance<.78*b.distance}
    return np.array([(a.queryIdx,a.trainIdx) for pair in m if len(pair)==2 for a,b in [pair] if a.distance<.78*b.distance and r.get(a.trainIdx)==a.queryIdx],int).reshape(-1,2)


def estimate(frames,fov,log):
    h,w=frames[0].shape[:2]; f=(w/2)/np.tan(np.deg2rad(fov/2)) if fov else .95*max(w,h)
    K=np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]],float)
    sift=cv.SIFT_create(nfeatures=4200,contrastThreshold=.018); features=[]; desc=[]
    for im in frames:
        k,d=sift.detectAndCompute(cv.cvtColor(im,cv.COLOR_BGR2GRAY),None); features.append(np.array([p.pt for p in k],np.float32).reshape(-1,2)); desc.append(d)
    pairs={}; candidates=[]; N=len(frames)
    # Adjacent and skip-frame matches; longer edges help initialize and close short loops.
    for i in range(N):
        for j in range(i+1,min(N,i+5)):
            m=match(desc[i],desc[j]);
            if len(m)<24: continue
            a=features[i][m[:,0]]; b=features[j][m[:,1]]
            E,mask=cv.findEssentialMat(a,b,K,method=cv.RANSAC,prob=.999,threshold=1.3)
            if E is None or E.shape!=(3,3): continue
            m=m[mask.ravel()!=0]; a=features[i][m[:,0]]; b=features[j][m[:,1]]
            if len(m)<20: continue
            pairs[i,j]=m
            _,R,t,posemask=cv.recoverPose(E,a,b,K); t=t.ravel()
            X,good,angle=triang(K,(np.eye(3),np.zeros(3)),(R,t),a,b)
            good &=posemask.ravel()!=0
            if good.sum()<25: continue
            med=np.median(angle[good]); score=good.sum()*min(med/4,1)*min(1,20/med)
            candidates.append((score,i,j,R,t,m[good],X[good],med))
    if not candidates: raise ValueError('Could not find reliable 3D parallax. Use original overlapping footage of a stationary scene, not a screen recording or a camera rotating in place.')
    _,i,j,R,t,m,X,med=max(candidates,key=lambda c:c[0]); poses={i:(np.eye(3),np.zeros(3)),j:(R,t)}
    landmarks=list(X); obs={i:{int(a):k for k,(a,b) in enumerate(m)},j:{int(b):k for k,(a,b) in enumerate(m)}}
    log(f'Initialized frames {i+1}/{j+1}: {len(X)} landmarks; median triangulation angle {med:.1f}°')
    def edges(a,b):
        if a<b: return pairs.get((a,b),np.empty((0,2),int))
        return pairs.get((b,a),np.empty((0,2),int))[:,::-1]
    while True:
        choices=[]
        for k in range(N):
            if k in poses: continue
            votes={}
            for p in poses:
                for u,v in edges(p,k):
                    if u in obs[p]: votes.setdefault(int(v),[]).append(obs[p][u])
            corr=[]; used=set()
            for v,ls in votes.items():
                ids,cts=np.unique(ls,return_counts=True); idx=int(ids[np.argmax(cts)])
                if idx not in used: corr.append((v,idx)); used.add(idx)
            if len(corr)>=12: choices.append((len(corr),k,corr))
        if not choices: break
        added=False
        for _,k,corr in sorted(choices,reverse=True):
            fi,li=np.array(corr).T; pts=np.asarray(landmarks)[li]; uv=features[k][fi]
            ok,rv,tv,inl=cv.solvePnPRansac(pts,uv,K,None,iterationsCount=300,reprojectionError=3.0,confidence=.999,flags=cv.SOLVEPNP_EPNP)
            if not ok or inl is None or len(inl)<12 or len(inl)<.25*len(corr): continue
            inl=inl.ravel(); rv,tv=cv.solvePnPRefineLM(pts[inl],uv[inl],K,None,rv,tv); Rk=cv.Rodrigues(rv)[0]; tk=tv.ravel()
            poses[k]=(Rk,tk); obs[k]={int(fi[z]):int(li[z]) for z in inl}; added=True
            for p in sorted(poses,key=lambda p:abs(k-p)):
                if p==k: continue
                mm=edges(p,k)
                if not len(mm): continue
                # Propagate known tracks only if they reproject accurately in the new view.
                for u,v in mm:
                    if u in obs[p] and v not in obs[k]:
                        ix=obs[p][u]; uv1,z=project(K,Rk,tk,np.asarray(landmarks[ix]).reshape(1,3))
                        if z[0]>0 and np.linalg.norm(uv1[0]-features[k][v])<3: obs[k][int(v)]=ix
                    elif v in obs[k] and u not in obs[p]:
                        ix=obs[k][v]; uv1,z=project(K,*poses[p],np.asarray(landmarks[ix]).reshape(1,3))
                        if z[0]>0 and np.linalg.norm(uv1[0]-features[p][u])<3: obs[p][int(u)]=ix
                mm=np.array([(u,v) for u,v in mm if u not in obs[p] and v not in obs[k]],int).reshape(-1,2)
                if len(mm)==0: continue
                xx,good,_=triang(K,poses[p],poses[k],features[p][mm[:,0]],features[k][mm[:,1]])
                for (u,v),x in zip(mm[good],xx[good]):
                    ix=len(landmarks); landmarks.append(x); obs[p][int(u)]=ix; obs[k][int(v)]=ix
            log(f'Aligned frame {k+1}/{N}: {len(inl)} pose inliers, {len(landmarks)} landmarks')
            break
        if not added: break
    if len(poses)<max(3,int(N*.40)): raise ValueError(f'Only {len(poses)} of {N} frames aligned. Need more overlap, texture, and translation.')
    X=np.asarray(landmarks); rgb=np.zeros((len(X),3)); counts=np.zeros(len(X)); errs=[]
    for p in poses:
        fi=np.array(list(obs[p]),int); li=np.array(list(obs[p].values()),int); uv=features[p][fi]; pred,z=project(K,*poses[p],X[li]); err=np.linalg.norm(pred-uv,axis=1); good=(err<4)&(z>0); errs.extend(err[good].tolist()); uv=np.rint(uv[good]).astype(int); li=li[good]
        np.add.at(rgb,li,frames[p][np.clip(uv[:,1],0,h-1),np.clip(uv[:,0],0,w-1),::-1]); np.add.at(counts,li,1)
    ok=counts>=2; X=X[ok]; rgb=rgb[ok]/counts[ok,None];
    if len(X)<50: raise ValueError('Too few consistent 3D landmarks.')
    center=np.median(X,axis=0); radius=np.linalg.norm(X-center,axis=1); keep=radius<np.percentile(radius,97)*1.4; X=X[keep]; rgb=rgb[keep]
    return K,poses,X,rgb,float(np.median(errs))


def dense_pair(im1,im2,K,pa,pb,sparse,limit=18000):
    h,w=im1.shape[:2]; Ra,ta=pa; Rb,tb=pb; R=Rb@Ra.T; t=tb-R@ta; baseline=np.linalg.norm(t)
    if baseline<1e-4: return None
    r1,r2,p1,p2,Q,_,_=cv.stereoRectify(K,None,K,None,(w,h),R,t,flags=cv.CALIB_ZERO_DISPARITY,alpha=0)
    if abs(p2[1,3])>abs(p2[0,3]) or abs(p2[0,3])<1e-5: return None
    map1=cv.initUndistortRectifyMap(K,None,r1,p1,(w,h),cv.CV_32FC1); map2=cv.initUndistortRectifyMap(K,None,r2,p2,(w,h),cv.CV_32FC1)
    a=cv.remap(im1,*map1,cv.INTER_LINEAR); b=cv.remap(im2,*map2,cv.INTER_LINEAR)
    g1=cv.cvtColor(a,cv.COLOR_BGR2GRAY); g2=cv.cvtColor(b,cv.COLOR_BGR2GRAY)
    q=(sparse@Ra.T+ta)@r1.T; z=q[:,2]; z=z[z>0]
    if len(z)<20:return None
    ds=-p2[0,3]/z; lo=max(-w//3,int(np.percentile(ds,5))-12); hi=min(w//3,int(np.percentile(ds,95))+12)
    if hi<=lo:return None
    nd=int(np.ceil((hi-lo+1)/16)*16); nd=min(nd, max(16,(w//3)//16*16));
    if nd<16:return None
    def disparity(x,y,m):
        return cv.StereoSGBM_create(minDisparity=m,numDisparities=nd,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=12,speckleWindowSize=80,speckleRange=2,mode=cv.STEREO_SGBM_MODE_SGBM_3WAY).compute(x,y).astype(np.float32)/16
    d=disparity(g1,g2,lo); dr=disparity(g2,g1,-lo-nd+1)
    yy,xx=np.indices(d.shape); xr=np.rint(xx-d).astype(int); valid=(d>lo-.5)&(xr>=0)&(xr<w)&(np.abs(d+dr[yy,np.clip(xr,0,w-1)])<1.5)
    valid &= (cv.Laplacian(g1,cv.CV_32F,ksize=3)**2>25)&(map1[0]>=1)&(map1[0]<w-1)&(map1[1]>=1)&(map1[1]<h-1)
    XYZ=cv.reprojectImageTo3D(d,Q); valid &= np.isfinite(XYZ).all(2)&(XYZ[:,:,2]>np.percentile(z,2)*.65)&(XYZ[:,:,2]<np.percentile(z,98)*1.4)
    ids=np.flatnonzero(valid); 
    if len(ids)<50:return None
    if len(ids)>limit: ids=ids[np.linspace(0,len(ids)-1,limit).astype(int)]
    P=XYZ.reshape(-1,3)[ids]; world=(P@r1-ta)@Ra; color=a.reshape(-1,3)[ids,::-1]; return world,color


def write_ply(path,X,rgb,gaussian=False):
    X=np.asarray(X,np.float32); rgb=np.clip(rgb,0,255).astype(np.uint8); n=len(X)
    if gaussian:
        names=['x','y','z','nx','ny','nz','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']; arr=np.zeros((n,len(names)),np.float32); arr[:,:3]=X; arr[:,6:9]=(rgb/255.-.5)/.28209479177387814; arr[:,9]=1.4
        d=cKDTree(X).query(X,k=2)[0][:,1]; scale=np.clip(d*.65,max(np.percentile(d,20)*.5,1e-5),max(np.percentile(d,90)*1.5,2e-5)); arr[:,10:13]=np.log(scale[:,None]); arr[:,13]=1
        props=''.join('property float '+k+'\n' for k in names); body=arr.astype('<f4').tobytes()
    else:
        a=np.empty(n,dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]);
        for i,k in enumerate(['x','y','z']):a[k]=X[:,i]
        for i,k in enumerate(['red','green','blue']):a[k]=rgb[:,i]
        props='property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n'; body=a.tobytes()
    path.write_bytes(f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{props}end_header\n'.encode()+body)


def reconstruct(video,out,preset='balanced',fov=None,log=print,stage=lambda *_:None):
    cv.setNumThreads(2); cv.setRNGSeed(42); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    count,dim,paircount={'draft':(14,640,5),'balanced':(24,850,10),'detail':(36,1100,16)}[preset]
    stage('aligning','Extracting overlapping frames and estimating camera poses'); frames,ids,fps=sample_video(video,count,dim); log(f'Extracted {len(frames)} frames ({frames[0].shape[1]} × {frames[0].shape[0]})')
    K,poses,X,rgb,error=estimate(frames,fov,log); sparse_n=len(X)
    stage('training','Reconstructing dense stereo geometry and initializing Gaussians'); clouds=[X]; colors=[rgb]; pairs=[]; keys=sorted(poses)
    for i,a in enumerate(keys):
        for b in keys[i+1:i+3]:
            Ca=-poses[a][0].T@poses[a][1]; Cb=-poses[b][0].T@poses[b][1]; base=np.linalg.norm(Ca-Cb); dist=np.median(np.linalg.norm(X-Ca,axis=1)); ratio=base/max(dist,1e-6)
            if .025<ratio<.38: pairs.append((abs(ratio-.11),a,b))
    for _,a,b in sorted(pairs)[:paircount]:
        try: res=dense_pair(frames[a],frames[b],K,poses[a],poses[b],X)
        except cv.error as e: log(f'Stereo pair skipped: {e}'); continue
        if res is not None: clouds.append(res[0]); colors.append(res[1]); log(f'Stereo {a+1}/{b+1}: {len(res[0])} consistent pixels')
    P=np.concatenate(clouds); C=np.concatenate(colors); center=np.median(X,axis=0); extent=np.percentile(np.linalg.norm(X-center,axis=1),95); mask=np.linalg.norm(P-center,axis=1)<extent*1.5; P=P[mask]; C=C[mask]
    voxel=max(extent/230,1e-6); keys=np.floor((P-center)/voxel).astype(np.int64); _,inv=np.unique(keys,axis=0,return_inverse=True); cnt=np.bincount(inv); P=np.column_stack([np.bincount(inv,weights=P[:,k])/cnt for k in range(3)]); C=np.column_stack([np.bincount(inv,weights=C[:,k])/cnt for k in range(3)])
    stage('exporting','Writing point cloud, Gaussian PLY and camera metadata'); write_ply(out/'cloud.ply',P,C); write_ply(out/'scene.ply',P,C,True)
    cameras={'intrinsics':K.tolist(),'width':frames[0].shape[1],'height':frames[0].shape[0],'convention':'OpenCV world-to-camera, arbitrary scale','frames':[{'frame_index':ids[k],'seconds':ids[k]/fps if fps>0 else None,'R':r.tolist(),'t':t.tolist()} for k,(r,t) in sorted(poses.items())]}; (out/'source-camera-poses.json').write_text(json.dumps(cameras,indent=2));
    stats={'frames_sampled':len(frames),'frames_aligned':len(poses),'sparse_points':sparse_n,'stereo_points_before_fusion':sum(map(len,clouds[1:])),'points':len(P),'median_sparse_reprojection_px':error,'intrinsics_assumed':True,'method':'SIFT + essential matrix + PnP + stereo SGBM + Gaussian initialization','photometric_gaussian_training':False}; log(json.dumps(stats)); return stats
