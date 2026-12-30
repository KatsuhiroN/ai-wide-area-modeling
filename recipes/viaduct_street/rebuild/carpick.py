"""parked vehicles from wheel contacts read in photos (tools/gridview.py) -> data/cars.json.  Ground height from the measured fields"""
import sys,json,numpy as np; sys.path.insert(0,"tools"); import lib,route as r
f=np.load("work/fields.npz"); FL={k:f[k] for k in ("road","walkW","walkE","med","isl")}; S0,LW,Rz=float(f["S0"]),float(f["LW"]),float(f["Rz"]); FL["lot"]=np.load("work/lotz2.npy"); LM=f["lotmask"]
def gz(p):
    s,l=r.inv(np.array([p])); s,l=float(s[0]),float(l[0]); u=int(np.clip((s-S0)/Rz,0,FL["road"].shape[0]-1)); v=int(np.clip((l+LW)/Rz,0,FL["road"].shape[1]-1))
    if LM[u,v]: return float(FL["lot"][u,v])
    for n in (("walkE",) if l>0 else ("walkW",))+("lot","road"):
        z=FL[n][u,v]
        if np.isfinite(z): return float(z)
    return .3
def hit(view,px,W=1000,H=560):
    a=list(map(float,view.split(":"))); C,v=lib.ray(int(a[0]),*a[1:],px[0],px[1],W,H); z=.3
    for _ in range(12): t=(z-C[2])/v[2] if v[2]<-.004 else 60; p=C[:2]+v[:2]*min(t,110); z=.5*z+.5*gz(p)
    return p,C[:2],gz(p)
WD=dict(hatch=1.7,prius=1.76,wagon=1.73,taxi=1.7,suv=1.85,van=1.75,alph=1.85,kbox=1.55,keisuv=1.55,hiace=1.7,kvan=1.48,mini=1.41,sedan=1.81,cman=1.82,suv2=1.85); WB=dict(hatch=2.53,prius=2.7,wagon=2.67,taxi=2.785,cman=2.67,suv2=2.69,suv=2.69,van=2.85,alph=2.99,kbox=2.5,keisuv=2.5,hiace=2.57,kvan=2.43,mini=2.04,sedan=2.75)
OUT=[]
def put(k,c,p,h,z=None): s,l=r.inv(np.array([p])); OUT.append(dict(kind=k,col=c,x=round(float(p[0]),3),y=round(float(p[1]),3),h=round(float(h)%360,1),z=z)); return "%s %s s %.1f lat %.1f h %.0f"%(k,c,s[0],l[0],h%360)
def two(view,k,c,F,B,W=1000,H=560,snap=None):
    a,C,_=hit(view,F,W,H); b,_,_=hit(view,B,W,H); d=a-b; L=np.hypot(*d); d/=L; m=(a+b)/2; n=np.array([-d[1],d[0]]); n=n if n@(m-C)>0 else -n; w=WD.get(k,2.3); m=m+n*w/2; off={"mini":0}.get(k,-.05); h=np.degrees(np.arctan2(*d)); print(put(k,c,m+d*off,h if snap is None else snap),"| wheelbase %.2f (%.2f) dist %.0f"%(L,WB.get(k,0),np.hypot(*(m-C))))
def one(view,k,c,P,h,back=0.0,W=1000,H=560):
    """contact point + heading; back = distance from the contact towards the middle of the car along the line of sight"""
    a,C,_=hit(view,P,W,H); v=(a-C)/np.hypot(*(a-C)); print(put(k,c,a+v*back,h),"dist %.0f"%np.hypot(*(a-C))); return a
def line(view,P,Q,n,h,kinds,cols,back=2.2,dz=None):
    a,C,_=hit(view,P); b,_,_=hit(view,Q); d=np.array([np.sin(np.radians(h)),np.cos(np.radians(h))]); print("line %.1f m"%np.hypot(*(a-b)))
    for i in range(n): p=a+(b-a)*i/max(1,n-1); print("  ",put(kinds[i%len(kinds)],cols[i%len(cols)],p-d*back,h+(i*37%5-2)*.6))
def sl(k,c,s,l,h,z=None): print(put(k,c,r.P(s,l),h,z))
def hs(s,back=False): t=r.tang(s); return float(np.degrees(np.arctan2(*t)))+(180 if back else 0)
exec(open("data/cars_in.py",encoding="utf-8").read()); 
import greenway as gw_; o_,h_=gw_.AX["W"]; h_=np.radians(h_); T_=np.array([np.sin(h_),np.cos(h_)]); N_=np.array([T_[1],-T_[0]])
def ingw(c): q=np.array([c["x"],c["y"]])-o_; return -21<q@T_<128 and -14.5<q@N_<8.8
drop=[c for c in OUT if ingw(c)]; OUT[:]=[c for c in OUT if not ingw(c)]; print("dropped (inside the green way)",[(c["kind"],c["col"]) for c in drop]); json.dump(OUT,open("data/cars.json","w"),indent=0); print(len(OUT))
