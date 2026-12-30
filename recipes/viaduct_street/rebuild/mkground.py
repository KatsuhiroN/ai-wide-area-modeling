"""ground plan + height map -> meshes: work/ground.npz  (per layer: V (x,y,z), UV (s,lat), T triangles, material name)"""
import sys,json,time,numpy as np,cv2; sys.path.insert(0,"tools"); import shapely as sh, mapbox_earcut as ec, gplan as gp, route as r; from shapely.geometry import Polygon,LineString,box; from shapely.ops import unary_union; from scipy import ndimage as ndi; from gmap import spline
t0=time.time(); S0,S1,LW=-110,850,60; KS={k:np.array(v) for k,v in gp.KS.items()}; ex=lambda p,q:np.c_[np.interp(t_:=np.arange(p[1],q[1],.25*np.sign(q[1]-p[1])),*(np.sort(np.array([p[1],q[1]])),np.array([p[0],q[0]])[np.argsort([p[1],q[1]])])),t_]
KS["E1"]=np.vstack([KS["E1"],ex((200.76,36.4),(200.82,59.95))]); KS["E2"]=np.vstack([ex((210.62,59.95),(210.6,36.3)),KS["E2"]]); HW=np.load("work/ghm.npz"); HZ,HN=HW["Z"],HW["N"]
def norm_out(c,closed=False):
    """unit normal pointing into the block / median"""
    d=(np.roll(c,-1,0)-np.roll(c,1,0)) if closed else np.gradient(c,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; return np.c_[d[:,1],-d[:,0]]
def ext(c,sgn):
    """extend both ends along their tangents to lat = +-60"""
    a=c[0]+(c[0]-c[4])*((sgn*LW-c[0,1])/(c[0,1]-c[4,1])); b=c[-1]+(c[-1]-c[-5])*((sgn*LW-c[-1,1])/(c[-1,1]-c[-5,1])); return np.vstack([[np.clip(a[0],S0,S1),sgn*LW],c,[np.clip(b[0],S0,S1),sgn*LW]])
def shp(p): q=Polygon(p); return q if q.is_valid else q.buffer(0)
KW,GW=.18,.42; BL,NO={},{}; road=box(S0,-LW,S1,LW); walk=[]; lots=[]; 
for k,c in KS.items():
    if k[0]=="M":
        a=np.sum(c[:,0]*np.roll(c[:,1],-1)-np.roll(c[:,0],-1)*c[:,1]); n=norm_out(c,True)*(-1 if a>0 else 1); NO[k]=n; BL[k]=shp(c+n*.2); road=road-shp(c-n*.30); continue
    g=-1 if k[0]=="W" else 1; n=norm_out(c)*(1 if g<0 else -1); NO[k]=n; ex_=(lambda q,g_:q) if k=="E3" else ext; road=road-shp(ex_(c-n*GW,g)); b=shp(ex_(c+n*KW,g)); pl=np.array(gp.PL[k]); out=shp(np.vstack([[pl[0,0]-45,g*LW],pl,[pl[-1,0]+45,g*LW]])) if k!="E5" else shp(np.vstack([[540,g*LW],pl,[800,g*LW]])); BL[k]=(b-out).buffer(0); lots.append((b&out).buffer(0)); walk.append(BL[k])
print("blocks",round(time.time()-t0,1))
# ---- height fields on 0.25 m cells
Rz=.25; ns,nl=int((S1-S0)/Rz),int(2*LW/Rz); 
def rast(P,buf=0):
    m=np.zeros((ns,nl),np.uint8); P=P.buffer(buf) if buf else P
    for q in getattr(P,"geoms",[P]):
        if q.is_empty: continue
        f=lambda c:np.round(np.c_[(np.array(c)[:,1]+LW)/Rz,(np.array(c)[:,0]-S0)/Rz]*16).astype(np.int32); t=np.zeros_like(m); cv2.fillPoly(t,[f(q.exterior.coords)],1,cv2.LINE_8,4); [cv2.fillPoly(t,[f(i.coords)],0,cv2.LINE_8,4) for i in q.interiors]; m|=t
    return m>0
h5=np.full((int((S1-S0)/.05),int(2*LW/.05)),np.nan,np.float32); o=int((-90-S0)/.05); o2=int((LW-50)/.05); h5[o:o+HZ.shape[0],o2:o2+HZ.shape[1]]=np.where(HN>1,HZ,np.nan)[:h5.shape[0]-o]; b=h5.reshape(ns,5,nl,5).transpose(0,2,1,3).reshape(ns,nl,25); 
import warnings; warnings.simplefilter("ignore"); cnt=np.isfinite(b).sum(2); b=np.sort(b,axis=2); H25=np.take_along_axis(b,np.maximum((cnt*.4).astype(int),0)[...,None],2)[...,0]; H25[cnt<5]=np.nan
PJ=json.load(open("data/pierframes.json")); PM=np.zeros((ns,nl),bool)
for v in json.load(open("data/piers.json")).items():
    pass
def field(P,sig,shrink=-.15,med=5,keep=None):
    m=rast(P,shrink); Z=np.where(m,H25,np.nan) if keep is None else np.where(m&keep,H25,np.nan)
    if med: # robust: remove residuals from a wide median
        M=nblur(Z,8); Z=np.where(np.abs(Z-M)<.22,Z,np.nan); M=nblur(Z,3); Z=np.where(np.abs(Z-M)<.07,Z,np.nan)
    a=nblur(Z,sig); f=nblur(Z,8); f=np.where(np.isnan(a),f,a); g=nblur(Z,40); f=np.where(np.isnan(f),g,f); i=ndi.distance_transform_edt(np.isnan(f),return_distances=False,return_indices=True); return f[tuple(i)]
def nblur(Z,s): ok=np.isfinite(Z); a=cv2.GaussianBlur(np.where(ok,Z,0).astype(np.float32),(0,0),s); w=cv2.GaussianBlur(ok.astype(np.float32),(0,0),s); return np.where(w>.04,a/np.maximum(w,1e-6),np.nan)
piers=[]
D=json.load(open("data/piers.json"))
for f_ in ((0,-13.0,-9.3),):pass
FP=[(-2,2.3,-12.8,-9.2),(-3,7.6,9.4,13),(59,70,-13,-9.2),(59,64.5,9.4,13),(121,126,-13,-9.2),(121,126.3,9.4,13),(174,180.3,-13,-9.2),(174,182,9.4,13),(231.5,236.4,-13,-9.2),(231,236.4,16,22),(282.8,288,-13.6,-9.2),(282.8,288,17.8,24),(333,339,-16,-11.5),(332,339,12,16.2),(398.7,404.7,-16.2,-11.8),(398.7,404.7,11.4,15.8),(467.2,473.5,-15.6,-10.8),(467.2,473.5,9.5,13.3),(537.1,543.8,-13.6,-9.2),(537,543.4,9.3,13),(607,613,-13.5,-9.2),(608,614,10,13.6)]
for a in FP: PM|=rast(box(a[0],a[2],a[1],a[3]))
keep=~PM; FL=dict(road=field(road,2.2,keep=keep),walkW=field(unary_union([BL[k] for k in BL if k[0]=="W"]),2.2,keep=keep),walkE=field(unary_union([BL[k] for k in BL if k[0]=="E"]),2.2,keep=keep),lot=field(unary_union(lots),4,med=5,keep=keep)); FL['lot'][:]=np.load('work/lotz2.npy'); isl=[(-15.1,-11.25),(184.45,188.45),(224.45,228.55)]; Mall=unary_union([BL["M1"],BL["M2"]]); ISL=unary_union([box(a,-3,b_,3) for a,b_ in isl])&Mall; MED=Mall-ISL; FL["med"]=field(MED,1.6,shrink=-.05); FL["isl"]=field(ISL,1.6,shrink=-.05)
# side street east: the cloud ends at lat 50; the line markings and the kerbs seen from frames 212 and 1240 give the slope beyond
_s=S0+(np.arange(ns)+.5)*Rz; _l=-LW+(np.arange(nl)+.5)*Rz; _w=((_s>188)&(_s<224)).astype(float)[:,None]*np.clip((_l-34)/6,0,1)[None]; _z=np.interp(_l,[34,39,44,49,54,59.5],[.04,.12,.21,.30,.40,.49])[None]
for k_,o_ in (("road",0.),("walkE",.05)): FL[k_]=FL[k_]*(1-_w)+(_z+o_)*_w
_w=np.clip((-30-_s)/8,0,1)[:,None]*np.clip((_l-7)/6,0,1)[None]; _w=_w*_w*(3-2*_w); FL["road"]=FL["road"]*(1-_w)+1.02*_w; _w=np.clip((-24-_s)/3,0,1)[:,None]*np.clip((_l-24)/4,0,1)[None]; FL["walkE"]=FL["walkE"]*(1-_w)+1.05*_w; FL["road"]=FL["road"]*(1-_w)+.98*_w      # north-east arm: flat
def Z(f,sl): sl=np.asarray(sl); return ndi.map_coordinates(FL[f],[(sl[...,0]-S0)/Rz-.5,(sl[...,1]+LW)/Rz-.5],order=1,mode="nearest")
print("fields",round(time.time()-t0,1)); print("road z @ s 0,200,400,600 lat5",Z("road",[(0,5),(200,5),(400,5),(600,5)]).round(2),"walkE",Z("walkE",[(0,12),(200,18),(400,12),(600,14)]).round(2))
exec(open('tools/mkjunction.py',encoding='utf-8').read())
# ---- cells and triangulation
gs=np.unique(np.r_[np.arange(S0,S1+.1,1.),np.arange(188,224.1,.5)]); gl=np.r_[np.arange(-60,-46,2.),np.arange(-46,-28,1.),np.arange(-28,32.1,.5),np.arange(33,60.1,1.)]; A,B=np.meshgrid(gs[:-1],gl[:-1],indexing="ij"); A1,B1=np.meshgrid(gs[1:],gl[1:],indexing="ij"); CELL=sh.box(A.ravel(),B.ravel(),A1.ravel(),B1.ravel()); TREE=sh.STRtree(CELL); OUT={}
def add(name,V,T,UV,mat):
    OUT.setdefault(name,[mat,[],[],[],0]); q=OUT[name]; q[1].append(V); q[2].append(np.asarray(T)+q[4]); q[3].append(UV); q[4]+=len(V)
SLAB=[box(a,-61,a+10.,61) for a in np.arange(S0,S1,10.)]
def emit(name,mat,P,fld,dz=0.):
    P=P.buffer(0)
    if P.is_empty: return
    a,_,b,_=P.bounds; q=[]
    for x in SLAB:
        if x.bounds[2]>a and x.bounds[0]<b: g=P&x; q+=[h for h in getattr(g,"geoms",[g]) if h.geom_type=="Polygon"]
    P=sh.MultiPolygon(q)
    for g in getattr(P,"geoms",[P]):
        if g.geom_type!="Polygon" or g.area<1e-4: continue
        i=TREE.query(g,predicate="intersects"); sh.prepare(g); ins=sh.contains_properly(g,CELL[i]); I=i[ins]; 
        if len(I):
            a,b=A.ravel()[I],B.ravel()[I]; a1,b1=A1.ravel()[I],B1.ravel()[I]; sl=np.stack([np.c_[a,b],np.c_[a1,b],np.c_[a1,b1],np.c_[a,b1]],1).reshape(-1,2); k=np.arange(len(I))[:,None]*4; put(name,mat,sl,np.r_[k+[0,1,2],k+[0,2,3]],fld,dz)
        X=sh.intersection(CELL[i[~ins]],g); sls=[]; ts=[]; n=0
        for x in X:
            for q in getattr(x,"geoms",[x]):
                if q.geom_type!="Polygon" or q.area<1e-5: continue
                R=[np.array(q.exterior.coords)[:-1]]+[np.array(h.coords)[:-1] for h in q.interiors]; v=np.vstack(R); t=ec.triangulate_float64(v,np.cumsum([len(z) for z in R])).reshape(-1,3); sls.append(v); ts.append(t.astype(int)+n); n+=len(v)
        if sls: put(name,mat,np.vstack(sls),np.vstack(ts),fld,dz)
def put(name,mat,sl,t,fld,dz):
    p=r.P(sl[:,0],sl[:,1]); z=Z(fld,sl)+dz; v=np.c_[p,z]; a=v[t]; nz=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])[:,2]; t=np.where((nz<0)[:,None],t[:,::-1],t); add(name,v,t[np.abs(nz)>1e-9],sl,mat)
def sweep(name,mat,c,n,prof,closed,u0=0.):
    """prof: list of (offset array/scalar, z array) rings; UV = (arc length, running width)"""
    m=len(c); L=np.r_[0,np.cumsum(np.hypot(*np.diff(np.vstack([c,c[:1]]) if closed else c,axis=0).T))][:m]; R=[]; U=[]; w=0; pv=None
    for o_,z in prof:
        q=c+n*np.broadcast_to(o_,(m,))[:,None]; v=np.c_[r.P(q[:,0],q[:,1]),np.broadcast_to(z,(m,))]; w+=0 if pv is None else np.median(np.linalg.norm(v-pv,axis=1)); pv=v; R.append(v); U.append(np.c_[L+u0,np.full(m,w)])
    V=np.vstack(R); U=np.vstack(U); T=[]; j=np.arange(m if closed else m-1); j1=(j+1)%m
    for a in range(len(prof)-1): p,q=a*m,(a+1)*m; T+=[np.c_[p+j,p+j1,q+j1],np.c_[p+j,q+j1,q+j]]
    T=np.vstack(T); add(name,V,T,U,mat)
def ghmz(p,o_=0): return ndi.map_coordinates(np.nan_to_num(h5,nan=-99),[(p[...,0]-S0)/.05-.5,(p[...,1]+LW)/.05-.5],order=0)
KZ={}
_ss=S0+(np.arange(FL['med'].shape[0])+.5)*Rz; _rd=ndi.gaussian_filter(np.where(np.isfinite(FL['road']),FL['road'],np.nanmean(FL['road'])),3); _lm=np.interp(_ss,[640,653,690,700],[.42,.17,.17,.42])[:,None]; _m=((_ss>640)&(_ss<700))[:,None]; _ll=-LW+(np.arange(FL['lot'].shape[1])+.5)*Rz; _tg=np.interp(_ss,[518,520,522,528.6,533,534],[2.11,2.04,1.94,1.79,1.66,1.54])[:,None]+np.clip(-_ll-24,0,8)[None]*.03; _q=((_ss>520)&(_ss<534))[:,None]&((_ll<-15)&(_ll>-31))[None]; FL['lot']=np.where(_q,np.minimum(FL['lot'],_tg),FL['lot']); np.save('work/lotz2.npy',FL['lot'].astype(np.float32)); FL['med']=np.where(_m,np.clip(FL['med'],_rd+.10,_rd+_lm),FL['med'])
for k,c in KS.items():
    n=NO[k]; cl=k[0]=="M"; zr=Z("road",c-n*.45); q=np.stack([ghmz(c+n*e) for e in (.04,.08,.12,.16)],1); q[(q<zr[:,None]-.1)|(q>zr[:,None]+(.5 if cl else .24))]=np.nan; h=np.nanpercentile(q,65,axis=1)-zr; md="wrap" if cl else "nearest"; bad=np.isnan(h); hh=np.where(bad,np.nan,h); x=np.arange(len(h)); hh=np.interp(x,x[~bad],h[~bad]); hh=ndi.median_filter(hh,11,mode=md); hh=ndi.gaussian_filter1d(hh,1.2,mode=md); hh=np.clip(hh,.015,.42 if cl else .17); zk=zr+hh; KZ[k]=zk
    if cl: zin=np.where(ISL.buffer(.01).covers if False else np.array([any(a<=s<=b_ for a,b_ in isl) for s in c[:,0]]),Z("isl",c+n*.3),Z("med",c+n*.3)); hv=zin-zr; zk=np.maximum(np.minimum(zk,zin+.03),zin-.02); ot=.2
    else: zin=Z("walk"+k[0],c+n*.3); zk=np.maximum(zk,zin+.005); ot=KW
    zf=zk
    if k=="E3": fl=(c[:,0]>408.6)&(c[:,1]>14.); zf=np.where(fl,zr+.015,zk); zk=np.where(fl,np.maximum(zin+.004,zr+.018),zk)      # flush front of the gravel lot (frame 366)
    sweep("kerb_med" if cl else "kerb","kerb",c,n,[(-.0,zr-.12),(0,zf-.02),(.02,zf),(ot-.015,zk),(ot,zk-.012),(ot,zin-.12)],cl); gw=.30 if cl else GW; ze=Z("road",c-n*gw); sweep("gutter","gutter_med" if cl else "gutter",c,n,[(-gw,ze),(-gw*.5,(ze+zr)/2-.010),(0,zr-.022)],cl); print(k,"kerb height med %.3f min %.3f max %.3f"%(np.median(zk-zr),(zk-zr).min(),(zk-zr).max()),"missing %.0f%%"%(100*bad.mean()))
np.savez("work/kerbz.npz",**{k:np.c_[KS[k],KZ[k],NO[k]] for k in KS})
# ---- surfaces
W_=unary_union([BL[k] for k in BL if k[0]=="W"]); E_=unary_union([BL[k] for k in BL if k[0]=="E"]); green=unary_union([shp(g) for g in gp.GREEN])&road; emit("road","asph_road",road-green,"road"); emit("road_green","asph_green",green,"road")
pat={}; 
for m,p in gp.PATCH: pat.setdefault(m,[]).append(shp(p))
pat={m:unary_union(v) for m,v in pat.items()}; pat["brick_mix"]=(pat["brick_mix"]-unary_union([v for m,v in pat.items() if m!="brick_mix"])).buffer(0) if "brick_mix" in pat else Polygon(); allp=unary_union(list(pat.values())); BR=(box(597,-6,S1,LW)|box(624,-LW,S1,-6)|shp([(619,8),(619,30),(600,30),(600,8)]))
for nm,bl,f in (("walkW",W_,"walkW"),("walkE",E_,"walkE")):
    b=bl-allp; brick=b&BR; emit("walk","asph_walk",b-brick,f); emit("brick","brick",brick,f)
    for m,p in pat.items(): emit("patch_"+m,m,p&bl,f); 
Lall=unary_union(lots); used=allp; emit("patch_lot_","asph_yard",Polygon(),"lot")
import greenway as gw_; HOLES=unary_union([shp(np.column_stack(r.inv(gw_.hole(k)))) for k in ("W","E")])
for m,p in pat.items(): emit("patch_"+m,m,(p&Lall)-HOLES,"lot" if m in ("asph_drive","soil_grass","conc_lot","conc_drain") else "walkE")
import greenway as gw_; HOLES=unary_union([shp(np.column_stack(r.inv(gw_.hole(k)))) for k in ("W","E")]); HOLES=HOLES|shp(gw_.MOUTH); used=unary_union([allp,HOLES])
gw_.fields(FL,S0,LW,Rz)
for k_,(m_,p_,f_) in gw_.PARTS.items(): emit("ter_"+k_,m_,shp(p_),f_)
for m,p in gp.LOT: q=(shp(p)&Lall)-used; emit("lot_"+m,m,q,"lot"); used=used|shp(p)
emit("lot_soil_grass","soil_grass",(Lall-used).buffer(-.001),"lot"); emit("median","median",MED,"med"); emit("island","asph_walk",ISL,"isl")
# steps between the flush island and the raised median
for a,b_ in isl:
    for s_,o_ in ((a,-.01),(b_,.01)):
        l=np.arange(-1.85,1.86,.25); c=np.c_[np.full(len(l),s_),l]; p=r.P(c[:,0]+o_*0,c[:,1]); z1=Z("isl",c)-.05; z2=Z("med",np.c_[c[:,0]+np.sign(o_)*.6,c[:,1]]); V=np.r_[np.c_[p,z1],np.c_[p,z2]]; j=np.arange(len(l)-1); m=len(l); add("kerb_med",V,np.r_[np.c_[j,j+1,m+j+1],np.c_[j,m+j+1,m+j]],np.r_[np.c_[l,l*0],np.c_[l,l*0+.25]],"kerb")
# edging along the property line
for k,pl in gp.PL.items():
    pl=np.array(pl,float); d=np.r_[0,np.cumsum(np.hypot(*np.diff(pl,axis=0).T))]; t=np.unique(np.r_[np.arange(0,d[-1],1.),d]); c=np.c_[np.interp(t,d,pl[:,0]),np.interp(t,d,pl[:,1])]; n=norm_out(c)*(1 if k[0]=="W" else -1); z=Z("walk"+k[0],c-n*.1); f_=getattr(gp,"FLUSH",{}).get(k,1e9); q_=c[:,0]>f_
    if q_.sum()>1: sweep("edging_f","kerb",c[q_],n[q_],[(-.045,z[q_]-.05),(-.04,z[q_]+.004),(.04,z[q_]+.004),(.045,z[q_]-.05)],False); q_=~q_; c,n,z=c[q_],n[q_],z[q_]
    sweep("edging","kerb",c,n,[(-.06,z-.08),(-.06,z+.006),(-.05,z+.012),(.05,z+.012),(.06,z+.006),(.06,z-.1)],False)
print("surfaces",round(time.time()-t0,1))
exec(open("tools/mkpaint.py",encoding="utf-8").read()); layers(); print("junction",round(time.time()-t0,1))
np.savez_compressed("work/ground.npz",names=np.array(list(OUT)),mats=np.array([OUT[k][0] for k in OUT]),**{"V_"+k:np.vstack(q[1]).astype(np.float32) for k,q in OUT.items()},**{"T_"+k:np.vstack(q[2]).astype(np.int32) for k,q in OUT.items()},**{"U_"+k:np.vstack(q[3]).astype(np.float32) for k,q in OUT.items()}); _s,_l=np.meshgrid(S0+(np.arange(FL["lot"].shape[0])+.5)*Rz,-LW+(np.arange(FL["lot"].shape[1])+.5)*Rz,indexing="ij"); LM=sh.contains_xy(Lall,_s,_l); np.savez("work/fields.npz",S0=S0,LW=LW,Rz=Rz,lotmask=LM,**FL)
# class of the surface at every 10 cm (1 carriageway up to the kerb face, 2 west walks, 3 east walks, 4 medians): street.gz picks its height field with it
def fillc(I,P,v):
    for g in getattr(P,"geoms",[P]):
        if g.is_empty or g.geom_type!="Polygon": continue
        M=np.zeros(I.shape,np.uint8); q=lambda c:np.round((np.array(c.coords)[:,::-1]+[LW,-S0])*160-8).astype(np.int32); a=q(g.exterior); cv2.fillPoly(M,[a],1,shift=4); [cv2.fillPoly(M,[q(h)],0,shift=4) for h in g.interiors]; I[M>0]=v
CL=np.zeros((int(round((S1-S0)*10)),int(round(2*LW*10))),np.uint8)
for v,P in ((2,unary_union([BL[k] for k in BL if k[0]=="W"]).buffer(.25)),(3,unary_union([BL[k] for k in BL if k[0]=="E"]).buffer(.25)),(4,MED.buffer(.25)),(1,road.buffer(.40)),(0,ISL.buffer(.25))): fillc(CL,P,v)
np.save("work/gcls.npy",CL)
for k,q in OUT.items(): print("%-18s %-11s V %7d"%(k,q[0],q[4]),end=" | ")
print("done",round(time.time()-t0,1))
