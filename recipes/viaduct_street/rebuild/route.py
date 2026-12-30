"""route: smooth centre line, s southwards from P0 (s=0), lat positive to the EAST side (pier u direction).  P(s,lat), inv(xy)"""
import json, os, numpy as np
_d=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","route.json")
def build():
    from scipy.interpolate import make_smoothing_spline, CubicHermiteSpline
    F=json.load(open("data/pierframes.json")); mid=dict(P0=-.52,P1=-1.07,P2=-.12,P3=-1.,P4=-3.9,P5=-3.07,P6=.05,P7=0,P8=.52,P9=.54,P10=-2.6,P11=-5.0,P12=-5.6); pts=[]; tan=[]
    for n,m in mid.items(): t=np.radians(F[n]["ang"]); c=np.array(F[n]["c"]); u=np.array([np.cos(t),np.sin(t)]); pts.append(c+u*m); tan.append([np.sin(t),-np.cos(t)])
    pts=np.array(pts); tan=np.array(tan); L=np.r_[0,np.cumsum(np.hypot(*np.diff(pts,axis=0).T))]
    # least squares cubic B-spline using positions (weight 1) and tangents (weight 25 m)
    from scipy.interpolate import BSpline; kn=np.r_[[L[0]-60]*4,np.arange(L[0]+30,L[-1]-20,85.),[L[-1]+110]*4]; nb=len(kn)-4; B=BSpline(kn,np.eye(nb),3); A=np.vstack([B(L),30*B(L,1),.0*B(L)]); X=[]
    reg=np.linspace(kn[0],kn[-1],80); A=np.vstack([B(L),30*B(L,1),200*B(reg,2)]); 
    for k in (0,1): X.append(np.linalg.lstsq(A,np.r_[pts[:,k],30*tan[:,k],0*reg],rcond=None)[0])
    q=np.linspace(kn[0],kn[-1],4001); c=np.c_[B(q)@X[0],B(q)@X[1]]; d=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; s0=np.interp(0,q,d); S=np.arange(-58,d[-1]-s0,1.); xy=np.c_[np.interp(S+s0,d,c[:,0]),np.interp(S+s0,d,c[:,1])]
    json.dump(dict(s0=-58.,ds=1.,xy=np.round(xy,4).tolist()),open(_d,"w")); print("route",S[0],S[-1]); print("residual at piers",np.round(np.hypot(*(np.c_[np.interp(np.interp(L,q,d)-s0,S,xy[:,0]),np.interp(np.interp(L,q,d)-s0,S,xy[:,1])]-pts).T),2)); print("s of piers",dict(zip(mid,np.round(np.interp(L,q,d)-s0,1))))
if os.path.exists(_d):
    _r=json.load(open(_d)); XY=np.array(_r["xy"]); S0,DS=_r["s0"],_r["ds"]; S=S0+DS*np.arange(len(XY)); T=np.gradient(XY,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
def ctr(s): s=np.asarray(s,float); return np.stack([np.interp(s,S,XY[:,0]),np.interp(s,S,XY[:,1])],-1)
def tang(s): s=np.asarray(s,float); t=np.stack([np.interp(s,S,T[:,0]),np.interp(s,S,T[:,1])],-1); return t/np.linalg.norm(t,axis=-1,keepdims=True)
def P(s,lat): c,t=ctr(s),tang(s); lat=np.asarray(lat,float)[...,None]; return c+lat*np.stack([-t[...,1],t[...,0]],-1)     # east = left of travel when going south
def inv(p):
    p=np.atleast_2d(np.asarray(p,float))[:,:2]; from numpy import argmin; s=np.empty(len(p))
    for i in range(0,len(p),200000): q=p[i:i+200000]; s[i:i+200000]=S[np.argmin(((q[:,None]-XY[None,::8])**2).sum(-1),1)*8] if len(q)<5000 else _near(q)
    for _ in range(8): c,t=ctr(s),tang(s); s=np.clip(s+((p-c)*t).sum(1),S[0]-200,S[-1]+200)
    c,t=ctr(s),tang(s); d=p-c; return s,-d[:,0]*t[:,1]+d[:,1]*t[:,0]
def _near(q):
    try: from scipy.spatial import cKDTree; return S[cKDTree(XY).query(q)[1]]
    except ImportError: return np.concatenate([S[np.argmin(((e[:,None]-XY[None,::8])**2).sum(-1),1)*8] for e in np.array_split(q,len(q)//4000+1)])
if __name__=="__main__": build()
