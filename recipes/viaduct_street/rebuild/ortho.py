"""true-scale ground photo in route coordinates, 4 cm/px, rows = s (southwards down), columns = lat -34..34 (west left ... seen from above with south down the west is right -> stored with lat growing to the RIGHT, i.e. a mirror-free map when s runs UP).
 python tools/ortho.py k ...   chunk k covers s = -60+40k .. +40;  work/ortho/o_k.jpg"""
import sys, numpy as np, cv2; sys.path.insert(0,"tools"); import lib, route as r
R=.04; L0,L1=-34,34; K=5; NM,C,A=lib.frames(); M=np.load("work/masks.npy",mmap_mode="r"); G=np.load("work/gref.npy"); HM=np.load("work/ghm.npz"); 
from scipy import ndimage as ndi
def zmap(s0,n,m):
    """height for the projection: fine map where dense, else the coarse reference"""
    s=s0+(np.arange(n)+.5)*R; l=L0+(np.arange(m)+.5)*R; g=ndi.map_coordinates(G,[np.repeat((s+90-.5)[:,None],m,1),np.repeat(((l+50)/.5-.5)[None],n,0)],order=1,mode="nearest"); return s,l,g
def chunk(k):
    s0=-60+40*k; n,m=int(40/R),int((L1-L0)/R); s,l,Z=zmap(s0,n,m); SS,LL=np.meshgrid(s,l,indexing="ij"); XY=r.P(SS,LL); P=np.dstack([XY,Z]); cs,cl=r.inv(C); F=np.where((cs>s0-13)&(cs<s0+53)&(np.abs(cl)<36))[0]; F=F[::2] if len(F)>90 else F
    B=np.full((K,n,m),1e9,np.float32); I=np.zeros((K,n,m,3),np.uint8); D=13.
    for f in F:
        a,b=max(0,int((cs[f]-D-s0)/R)),min(n,int((cs[f]+D-s0)/R)); c,d=max(0,int((cl[f]-D-L0)/R)),min(m,int((cl[f]+D-L0)/R)); 
        if b-a<5 or d-c<5: continue
        V=P[a:b,c:d]-C[f]; dist=np.linalg.norm(V[...,:2],axis=-1); w=np.where(dist<D,dist+np.where(dist<1.6,20,0),1e8).astype(np.float32); v=V@A[f].T; nn=np.linalg.norm(v,axis=-1); lon=np.arctan2(v[...,0],v[...,2]); lat=np.arcsin(np.clip(-v[...,1]/nn,-1,1)); mx=((lon/(2*np.pi)+.5)*960).astype(int)%960; my=((.5-lat/np.pi)*480).astype(int).clip(0,479); w[np.asarray(M[f])[my,mx]<250]=1e8
        im=lib.sample(int(f),V.astype(np.float32))
        for q in range(K):                      # insertion into the sorted list
            t=w<B[q,a:b,c:d]; tb=B[q,a:b,c:d].copy(); ti=I[q,a:b,c:d].copy(); B[q,a:b,c:d]=np.where(t,w,tb); I[q,a:b,c:d]=np.where(t[...,None],im,ti); w=np.where(t,tb,w); im=np.where(t[...,None],ti,im)
    Y=I.astype(np.float32).mean(-1); Y[B>1e7]=np.nan; o=np.argsort(np.where(np.isnan(Y),1e6,Y),axis=0); cnt=(B<1e7).sum(0); pick=np.take_along_axis(o,(np.clip(cnt,1,K)//2)[None],0)[0]; out=np.take_along_axis(I,pick[None,...,None],0)[0]; out[cnt==0]=0
    cv2.imwrite("work/ortho/o_%02d.jpg"%k,out[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,92]); print(k,len(F),flush=True)
if __name__=="__main__":
    for k in sys.argv[1:]: chunk(int(k))
