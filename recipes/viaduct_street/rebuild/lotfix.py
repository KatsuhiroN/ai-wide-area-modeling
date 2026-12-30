"""true heights of the east lots (tools/lotz.py keeps every lot close to the walk): mown bank + car park s -14..192 and lawn + vegetable garden s 326..392 -> work/lotz2.npy
bank profile and car park level: work/lz_check.py profiles of the corrected cloud; garden: tools/gardenz.py"""
import numpy as np; from scipy import ndimage as ndi; from scipy.interpolate import griddata
o=np.load("work/lotz_v1.npy").astype(float); f=np.load("work/fields.npz"); S0,LW,Rz=float(f["S0"]),float(f["LW"]),float(f["Rz"]); s=S0+(np.arange(o.shape[0])+.5)*Rz; l=-LW+(np.arange(o.shape[1])+.5)*Rz
E={}; exec(open("data/ground_in.py",encoding="utf-8").read(),E); PL=E["PL"]; F=np.full(len(s),np.nan)
for k in PL:
    if k[0]=="E": p=np.array(PL[k],float); y=np.interp(s,p[:,0],p[:,1],left=np.nan,right=np.nan); F=np.where(np.isfinite(y),y,F)
F=np.interp(s,s[np.isfinite(F)],F[np.isfinite(F)]); FB=np.interp(s,[-14,-9,0,30,40,60,78,100,120,140,150,160,170,180,186,190,200],[19.1,19.2,19.4,19.4,19.2,19.4,19.2,19.2,19.3,19.5,19.6,19.8,20.0,20.3,20.8,21.3,22.5]); k_=s<205; F=np.where(k_,FB,F)     # foot of the bank
w=np.array([np.interp(19.0,l,o[i]) if True else 0 for i in range(len(s))]); b=ndi.gaussian_filter1d(np.array([o[i,int((F[i]-.4+LW)/Rz)] for i in range(len(s))]),8)
st=lambda x,a,b_: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b_-a),0,1)); L,S=np.meshgrid(l,s); D=L-F[:,None]
# level of the car park at l 28 along s, slope 4.3 % towards the building
T=np.interp(s,[-14,0,10,20,30,40,60,80,100,120,140,160,180,192],[1.05,1.08,1.12,1.42,1.40,1.32,1.27,1.26,1.18,1.27,1.50,1.42,1.30,1.2])
bank=b[:,None]+np.interp(D,[0,.5,1.0,2.0,3.0,4.0,5.2,8.5],[0,.03,.16,.50,.79,.99,1.0,1.0])*np.where(D>5.2,1,1); top=T[:,None]+np.clip(L-28.0,0,24)*.043; k=st(D,2.6,6.0); Z=bank*(1-k)+np.maximum(top,b[:,None]+.4)*k; low=(s>78.8)&(s<99.2)
Z[low]=np.where((D>.95)&(D<3.0),np.maximum(Z,(b[:,None]+np.interp(D,[.95,3.0],[.42,.85])))[...],Z)[low]
W=(st(s,-24,-8)*(1-st(s,187,198)))[:,None]*(D>0); o=o*(1-W)+Z*W
# lawn and garden
g=np.load("work/garden.npz"); G=g["G"]; gs,gl,R=float(g["S0"]),float(g["L0"]),float(g["R"]); H=ndi.map_coordinates(ndi.gaussian_filter(G,1.2),[(S-gs)/R-.5,(L-gl)/R-.5],order=1,mode="nearest")
FN=np.array([(354.9,20.6),(356.4,23.8),(362.2,30.3),(367.2,33.7),(383.0,47.0),(392,56)]); lf=np.interp(s,FN[:,0],FN[:,1],left=20.,right=60.); lawn=np.interp(D,[0,.6,1.6,2.6,4.0,7,14,40],[0,.05,.42,.85,1.18,1.36,1.6,2.2])+b[:,None]
sL=np.where((S<353)|(L>lf[:,None]),1.,0.); sL=ndi.gaussian_filter(sL,1.6); Hz=np.where(L>46,np.minimum(H,2.4),H); Z=lawn*sL+Hz*(1-sL); W=(st(s,300,330)*(1-st(s,386,392)))[:,None]*(D>0)*np.where(S>353,(1-st(L,50,58)),1); W=np.where((S>368)&(L<30),0,W); W=ndi.gaussian_filter(W,1.0)*(D>0); o=o*(1-W)+Z*W
# yard and car park of the white warehouse: nearly level, 1 m above the walk
T=np.interp(s,[290,300,316,330,344,349.5,352],[2.00,2.10,2.12,2.08,2.03,1.95,1.80]); Z=np.broadcast_to(T[:,None],o.shape); W=(st(s,288,297)*(1-st(s,349.5,354)))[:,None]*st(L,np.interp(s,[290,300,330,343,352],[27.0,24.8,23.2,21.6,24.5])[:,None],np.interp(s,[290,300,330,343,352],[28.4,26.2,24.4,22.8,26.0])[:,None]); o=o*(1-W)+Z*W
# lawn bank at the white warehouse, measured in the cloud (15th percentile per 0.6 m): level strip to l 20.8, then 1.1 m up within 3.6 m
SB=[296,302,308,314,320,326,344,349,353]; LB=[18.6,19.5,20.1,20.7,21.3,21.9,22.5,23.1,23.7,24.3,24.9,25.8,27.0]
TB=[[.76,.80,.80,.79,.77,.76,.78,.86,1.10,1.40,1.65,1.85,2.0],[.75,.80,.80,.80,.80,.85,.90,1.05,1.35,1.58,1.75,1.95,2.08],[.80,.85,.86,.88,.92,1.02,1.12,1.28,1.45,1.62,1.75,1.95,2.10],[.80,.86,.90,.95,1.05,1.14,1.28,1.46,1.68,1.85,1.97,2.08,2.12],[.79,.81,.84,.90,1.0,1.15,1.35,1.60,1.83,1.98,2.08,2.10,2.12],[.79,.79,.79,.82,.92,1.08,1.34,1.62,1.86,2.0,2.08,2.09,2.09],[.71,.71,.72,.75,.86,1.08,1.35,1.63,1.90,2.02,2.04,2.03,2.03],[.69,.70,.70,.74,.88,1.04,1.25,1.45,1.65,1.85,2.0,2.02,2.0],[.66,.70,.76,.82,.86,.90,.98,1.10,1.26,1.45,1.62,1.85,2.0]]
from scipy.interpolate import RegularGridInterpolator as RG
Z=RG((SB,LB),np.array(TB),bounds_error=False,fill_value=None)(np.stack([np.clip(S,296,353),np.clip(L,18.6,27.0)],-1)); W=(st(s,292,298)*(1-st(s,351,354.5)))[:,None]*(D>-.6)*(1-st(L,25.6,27.0)); W=np.where((S>350)&(L>lf[:,None]-.3),0,W); o=o*(1-W)+Z*W
# the first 1.8 m behind the property lines start at the level of the walk (no step) where the cloud shows none
FW=np.full(len(s),np.nan)
for k in PL:
    if k[0]=="W": p=np.array(PL[k],float); y=np.interp(s,p[:,0],p[:,1],left=np.nan,right=np.nan); FW=np.where(np.isfinite(y),y,FW)
ok=np.isfinite(FW); FW=np.interp(s,s[ok],FW[ok])
for F_,g,fld,R_ in ((np.where(k_,np.interp(s,[-28.0,-25.9,-24.6,-18.51,-12.75,-11.51,-7.62,-3.55,-1.0,187,192,196,200],[60,40,27.75,23.18,18.56,17.9,17.08,16.22,16.2,16.2,20.5,23.1,26]),F),1,"walkE",((-24,192,.6),(194,222,1.6),(300,352,.5),(352,428,2.6),(464,488,1.6))),(FW,-1,"walkW",((-24,-2,2.0),(14,40,1.6),(184,200,1.8),(300,326,1.2),(366,376,1.4),(400,415,2.0),(436,452,1.6),(624,690,2.2)))):
    j=np.clip(((F_-g*.35+LW)/Rz).astype(int),0,o.shape[1]-1); w0=f[fld][np.arange(len(s)),j]; w0=ndi.gaussian_filter1d(w0,2); j2=np.clip(((F_+g*.35+LW)/Rz).astype(int),0,o.shape[1]-1); l0=ndi.gaussian_filter1d(o[np.arange(len(s)),j2],2); dz=np.nan_to_num(w0-l0+.012); dd=g*(L-F_[:,None])
    for a,b_,wd in R_: m=(st(s,a-1.5,a+1.5)*(1-st(s,b_-1.5,b_+1.5)))[:,None]; o=o+dz[:,None]*m*(1-st(dd,.15,wd))*(dd>-.6)
# north corner: lawn 1.03 at the walk, 1.2 behind it, drive and site level .95 (lamps and pillars triangulated from photos 20..46), rises to the car park between s 18 and 34
lwE=np.interp(S,[-28.0,-25.9,-24.6,-18.51,-12.75,-9,-3,40],[60,40,27.75,23.18,18.56,19.3,19.5,19.4]); dE=L-lwE; bk=np.interp(S,[-12,0,10,20,32],[.16,.30,.48,.72,1.0]); base=np.where(S<-12.75,1.03,b[:,None]); dl=np.interp(S,[-20,-14,-11,-2,3,8,16,24],[33.8,31.6,30.5,30.1,30.1,29.0,28.8,28.6]); zl=base+np.where(S<-9,.19*st(dE,0,2.2),0)
hold=np.where(S<-9,zl,np.minimum(o,base+bk*np.interp(D,[0,.5,1,2,3,4,5.2],[0,.03,.16,.50,.79,.99,1.0]))); hold=hold*(1-st(L,dl-2.6,dl))+.95*st(L,dl-2.6,dl); W=(1-st(S,18,34))*(dE>-.25); o=o*(1-W)+hold*W
# containers, rented car park, driveway (cloud 5 % heights) and the concrete pocket in front of the pylon yard
wl=np.interp(s,[429.8,462.5],[18.18,16.75]); SB=[428,431,440,443,446.5,461.5,463,465,467.5,470.5]; LB=[17,18,19,20,22,25,30,60]
TB=[[.66,.66,.66,.67,.69,.75,.8,.9],[.68,.70,.72,.74,.80,.85,.9,.95],[.85,.95,.95,.95,1.0,1.0,1.1,1.2],[1.3]*8,[1.98]*6+[2.0,2.1],[2.0,2.0,1.99,1.98,2.0,2.04,2.1,2.25],[1.0,1.10,1.30,1.55,1.88,2.02,2.1,2.25],[1.0,1.08,1.26,1.40,1.80,1.96,2.1,2.25],[1.0,1.12,1.28,1.43,1.74,1.93,2.1,2.25],[1.0,1.14,1.30,1.46,1.90,2.0,2.1,2.25]]
Z=RG((SB,LB),np.array(TB),bounds_error=False,fill_value=None)(np.stack([np.clip(S,428,470.5),np.clip(L,17,60)],-1)); W=(st(s,427.5,430)*(1-(s>470.4)))[:,None]*np.where(S<462.6,L>wl[:,None]+.02,L>16.6); e8=16.5+(S-467.6)*(21.8-16.5)/2.8; W=np.where((S>467.6)&(L<e8),0,W); o=o*(1-W)+Z*W
i0=np.clip(((wl-.55+LW)/Rz).astype(int),0,o.shape[1]-1); jw=np.arange(len(s)); w0=ndi.gaussian_filter1d(np.nan_to_num(f["walkE"][jw,i0],nan=1.0),2); m=(S>429)&(S<462.6)&(L<=wl[:,None]+.02)&(L>14); o=np.where(m,w0[:,None],o)
pk=(S>467.6)&(L<e8+.12)&(L<21.8-(S-470.4)*(21.8-16.25)/9.9+.38)&(S<480.9); o=np.where(pk,1.0+np.clip(L-16,0,6)*.018,o)
# pylon yard, drive beside it, car park behind the picket wall s 488..572 (level 2.0, falling to 1.3 at the gate)
e9=np.interp(s,[470.4,480.3,483.5],[21.9,16.35,16.25]); m=(S>470.4)&(S<483.55)&(L>e9[:,None]+.38)&(L<42); o=np.where(m,2.10,o)
Z=RG(([17.,18,19,20,22,25,60],),np.array([1.02,1.12,1.27,1.42,1.72,2.0,2.1]),bounds_error=False,fill_value=None)(np.clip(L,17,60)[...,None]); m=(S>=483.55)&(S<488.45)&(L>16.6); o=np.where(m&(L>26-0*S)|m&(S>=483.55),Z,o); m=(S>=470.4)&(S<483.55)&(L>=42); o=np.where(m,2.1,o)
T=np.interp(s,[488.4,492,545,552,560,570,573.5],[1.95,2.0,1.98,1.85,1.60,1.32,1.28]); W=((s>=488.45)*(1-st(s,571.5,574)))[:,None]*(L>16.35)*(1-st(L,46,56)); o=o*(1-W)+T[:,None]*W
# grass bank south of the side street, s 213..246: foot at the walk, 2.1 m high within 5 m, the drive of the second warehouse behind it (cloud medians per 1 m and rays from frames 212, 216, 222)
wz=np.interp(L,[24,34,39,44,49,54,60],[.02,.03,.10,.20,.29,.40,.50]); hn=wz+np.interp(S-213.05,[0,.3,1,2,3,4,5,7],[.0,.06,.48,1.08,1.55,1.95,2.12,2.15]); lw=np.interp(S,[213,222,230,246],[25.1,24.5,24.0,24.0]); base=np.interp(S,[213,217,229,235,246],[.05,.20,.36,.80,.95]); hw=base+np.interp(L-lw,[0,1,2,3,4,5,6],[.0,.20,.50,1.02,1.58,1.92,2.05])
z=-np.log(np.exp(-hn*4)+np.exp(-hw*4)+np.exp(-2.18*4))/4; back=np.maximum(st(S,218.0,220.5)*st(L,29.6,32.2),0); z=z*(1-back)+1.68*back; e=st(L,53.2,56.2); z=z*(1-e)+(wz+np.clip(S-213,0,8)*.10)*e
o=np.where((S>213.0)&(S<246)&(L>lw)&(L<60),z,o); zn=wz+.05+np.clip(198-S,0,6)*.03; W=st(S,184.5,192.5)*(S<198.2)*st(L,27,31); o=o*(1-W)+zn*W
# west side s 385..560: gravel lot, coin car park, containers (cloud medians), lorry yard on its retaining wall (wheels triangulated: 2.12), car park with the kei van 1.5
g_=RG(([384.,392,400,408,416,424,432,440,448,456,460],[-60.,-34,-30,-26,-22,-19.6]),np.array([[.75]*6,[.72]*6,[.95,.95,.92,.88,.80,.78],[1.1,1.1,1.08,1.06,1.0,.80],[1.2,1.2,1.18,1.12,1.02,.84],[1.3,1.3,1.25,1.2,1.05,.86],[1.32,1.32,1.28,1.24,1.12,.92],[1.32,1.32,1.28,1.22,1.12,.96],[1.25,1.25,1.2,1.14,1.05,.98],[1.1,1.1,1.1,1.06,1.02,.98],[1.05]*6]),bounds_error=False,fill_value=None)
Z=g_(np.stack([np.clip(S,384,460),np.clip(L,-60,-19.6)],-1)); lw_=np.interp(S,[385.3,396,410],[-19.6,-31.4,-46]); W=((S>385.3)&(S<459.6)&(L<-19.55)&((L>lw_)|(S>400))).astype(float); o=o*(1-W)+Z*W
wl=np.interp(S,[476.9,480.5,488.4,505,560],[-29.75,-26.2,-17.75,-16.85,-16.78]); m=(S>476.8)&(S<530.4)&(L<wl)&(L>-62); Ty=np.interp(S,[477,488,493,500,505,510,517,521,526,530.4],[2.10,2.12,2.27,2.34,2.34,2.24,2.12,2.08,2.02,2.0]); o=np.where(m,Ty+(2.12-Ty)*np.clip((wl-L-2)/9,0,1),o); m=(S>=530.4)&(S<545.6)&(L<wl)&(L>-62); o=np.where(m,1.48+np.clip(wl-L,0,20)*.02,o); m=(S>=545.6)&(S<548)&(L<wl)&(L>-40); o=np.where(m,1.20,o)
# concrete yard s 551..617: cloud 20th percentiles, rises from the street (1.2..1.65) to the low wall behind (1.65..1.8); ground behind the wall half a metre higher
wb=np.interp(S,[550.2,558,567.4,570,580,590,600,610,615.2,617],[-23.1,-30.7,-38.95,-38.8,-35.95,-33.0,-30.9,-26.65,-24.3,-23.7]); zf=np.interp(S,[550,558,566,574,582,590,598,606,612,618],[1.18,1.20,1.25,1.29,1.36,1.42,1.49,1.56,1.62,1.68]); zb=np.interp(S,[550,558,567,612,618],[1.45,1.64,1.75,1.80,1.80])
m=(S>551.0)&(S<616.9)&(L<-16.2)&(L>=wb-.05); o=np.where(m,zf+(zb-zf)*np.clip((-17-L)/(-17-wb+1e-6),0,1),o); wp=np.interp(S,[586,592.8,621.8,622.5],[-64.,-55.76,-17.4,-16.5]); m=(S>551.0)&(S<617.2)&(L<wb-.05)&(L>wb-.42); o=np.where(m,zb,o); m=(S>547.5)&(S<616.9)&(L<=wb-.42)&(L>-75)&~((S>586)&(L<wp)); o=np.where(m,2.20+np.clip(wb-L-.8,0,1.2)*.06-np.clip(wb-L-2.0,0,1)*.10,o)
# forecourt of the white warehouse s 234..292: level 1.97 behind the retaining wall, path at the foot .45...65, grass banks north and south of the wall (cloud s 240..288, photos 234, 240, 250, 264, 272)
lw=np.interp(S,[230,238,250,260,268,273.8,275.2],[24.6,25.3,25.4,25.7,25.9,26.4,27.6]); zf=np.interp(S,[232,240,248,256,264,272,280,290],[.50,.42,.42,.46,.50,.50,.62,.78]); deck=1.68+.29*st(S,234,241); zs=zf+np.interp(L-np.interp(S,[273.8,284,292],[26.3,26.75,26.9]),[0,.25,1.8,3.7],[.0,.06,.80,1.97-.55]); zs=np.minimum(zs,1.97)
fr=o*(1-st(L,20.0,23.4))+zf*st(L,20.0,23.4); bankN=np.clip(st(S,236.2,240.2),0,1); Z=np.where(L>lw+.10,deck,fr*bankN+o*(1-bankN)*(S<240.3)+np.where(S>=240.3,fr*(1-bankN),0)); Z=np.where((S>273.8)&(L>=26.0),zs,np.where(S>273.8,fr,Z)); W=(st(S,234.5,236.8)*(1-st(S,288.5,294.5)))*(L>19.8)*(1-st(L,56,60)); o=o*(1-W)+Z*W
# street east of the crossing: lots go under the surfaces of blender/crossst.py
import sys; sys.path[:0]=["blender","tools"]; import route as R_; import re as _re
src=open("blender/crossst.py",encoding="utf-8").read(); g_={"np":np}; exec(src[src.index("O = np.array"):src.index("def S(")].replace("HD = math","#"),g_); XY=R_.P(S.ravel(),L.ravel()) ; t_,o_=g_["to"](XY); t_=t_.reshape(S.shape); o_=o_.reshape(S.shape); m=g_["reach"](t_,o_)&(L>0); o=np.where(m,np.minimum(o,g_["zg"](t_,o_)-.14),o)
TOE=np.array([(356.4, 21.9), (357.4, 22.15), (358.6, 22.45), (359.7, 22.55), (360.3, 22.42), (361.0, 22.02), (361.6, 21.98), (362.2, 22.03), (362.8, 22.2), (363.4, 22.6), (364.3, 23.6), (365.0, 24.7), (365.7, 25.5), (366.4, 25.6), (367.2, 25.05), (367.9, 24.6), (368.8, 24.15), (370.0, 23.7), (371.3, 23.5)]); lt=np.interp(S,TOE[:,0],TOE[:,1]); g0=np.interp(S,[356,358,359.5,367,368.5,371.5],[.86,.78,.68,.68,.76,.90]); W=st(S,355.6,357.5)*(1-st(S,370,372))*st(L,lt-2.6,lt-.5)*(L<lt+3.6); o=o*(1-W)+(g0-.25*(L>lt+.25))*W      # gravel dips to the foot of the first bank
m=(t_>7.6)&(t_<14.6)&(o_<-3.3)&(o_>-30); o=np.where(m,.62+.21*np.clip((-o_-4)/19,0,1),o)      # gravel drive beside the garden, flat up to the hut
ge=np.interp(L,[10.7,15.73,19.9,24.1,30],[670.6,673.9,676.7,679.4,683.3]); m=(S>ge-.5)&(S<684)&(L>9)&(L<30); o=np.where(m,1.74+.06*st(S,674,681),o); m=(S>665.8)&(S<=672)&(L>6.0)&(L<12.6); o=np.where(m,1.71,o)      # corner at the greenway (photos 583, 590)
np.save("work/lotz2.npy",o.astype(np.float32))
for a in (0,40,90,120,160,180,300,330,345,358,365,375,385): i=int((a-S0)/Rz); print(a,"F %.1f"%F[i],np.round([o[i,int((x+LW)/Rz)] for x in (19.5,20.5,21.5,22.5,24,26,28,32,40,48)],2))
