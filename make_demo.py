"""Synthetic multiview test fixture, not real camera footage."""
import cv2 as cv, numpy as np
from pathlib import Path

def generate(path):
 rng=np.random.default_rng(31); w,h=640,480; f=600.; K=np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
 planes=[]
 def plane(points,i):
  im=np.zeros((512,512,3),np.uint8); base=np.array([[145,100,55],[80,130,180],[70,145,85],[120,100,145],[105,110,125],[65,100,65]][i%6]); im[:]=base
  for n in range(1800):
   x,y=rng.integers(0,512,2); color=tuple(map(int,np.clip(base+rng.integers(-65,66,3),0,255))); cv.circle(im,(int(x),int(y)),int(rng.integers(2,14)),color,-1)
  for n in range(20):
   x,y=rng.integers(20,475,2); cv.putText(im,str(n),(int(x),int(y)),cv.FONT_HERSHEY_SIMPLEX,.6,(240,230,220),1,cv.LINE_AA)
  planes.append((np.array(points,float),im))
 plane([[-3,-2,7],[3,-2,7],[3,1.6,7],[-3,1.6,7]],4)
 plane([[-4,1.6,2],[4,1.6,2],[4,1.6,8],[-4,1.6,8]],5)
 def block(x0,x1,y0,y1,z0,z1,i):
  plane([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0]],i)
  plane([[x0,y0,z1],[x0,y0,z0],[x0,y1,z0],[x0,y1,z1]],i+1)
  plane([[x1,y0,z0],[x1,y0,z1],[x1,y1,z1],[x1,y1,z0]],i+2)
  plane([[x0,y0,z1],[x1,y0,z1],[x1,y0,z0],[x0,y0,z0]],i+3)
 block(-1.65,-.35,-.45,1.6,4.3,5.3,0); block(.25,1.35,.15,1.6,3.6,4.5,2)
 writer=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*'mp4v'),12,(w,h)); src=np.array([[0,0],[511,0],[511,511],[0,511]],np.float32); yy,xx=np.indices((h,w)); rays0=np.stack([(xx-K[0,2])/f,(yy-K[1,2])/f,np.ones((h,w))],axis=-1)
 for x in np.linspace(-.85,.85,24):
  C=np.array([x,-.08,0.]); forward=np.array([-.10*x,0,1]); forward/=np.linalg.norm(forward); right=np.cross([0,1,0],forward); right/=np.linalg.norm(right); down=np.cross(forward,right); R=np.stack([right,down,forward]); canvas=np.full((h,w,3),28,np.uint8); depth=np.full((h,w),np.inf); rays=rays0@R
  for P,tex in planes:
   q=(P-C)@R.T; uv=q@K.T; uv=(uv[:,:2]/uv[:,2:]).astype(np.float32); H=cv.getPerspectiveTransform(src,uv); warped=cv.warpPerspective(tex,H,(w,h)); mask=cv.warpPerspective(np.full((512,512),255,np.uint8),H,(w,h),flags=cv.INTER_NEAREST)>0; normal=np.cross(P[1]-P[0],P[3]-P[0]); denom=rays@normal; z=np.divide((P[0]-C)@normal,denom,out=np.full((h,w),np.inf),where=abs(denom)>1e-8); take=mask&(z>0)&(z<depth); canvas[take]=warped[take]; depth[take]=z[take]
  writer.write(canvas)
 writer.release()
if __name__=='__main__':
 import sys; generate(Path(sys.argv[1]))
