# executed inside mkground.py: paint, tactile paving, covers
MK=np.vstack([cv2.imread("work/ortho/m_%02d.png"%k,0) for k in range(21)]).astype(np.float32)/255; J=json.load(open("data/glyphs.json")); roadz=road.buffer(-.02)
def band(pl,w,sp=False): return LineString(spline(pl,step=1.) if sp else pl).buffer(w/2,cap_style=2,join_style=2)
def runs(v,th,ax,mn,pitch=None):
    on=np.r_[False,v>th,False]; a=np.where(on[1:]&~on[:-1])[0]; b=np.where(~on[1:]&on[:-1])[0]; return [(ax[i],ax[min(j,len(ax)-1)]) for i,j in zip(a,b) if ax[min(j,len(ax)-1)]-ax[i]>=mn]
paint=[]; print_=[]
# edge lines: offset from the kerbs
for k in KS:
    c,n=KS[k],NO[k]; L=c-n*.505
    if k[0]=="M": L=c-n*.42
    cut=[box(-15.4,-14,-11.0,14),box(184.3,-14,188.6,14),box(224.3,-14,228.6,14),box(197,-19.2,214.5,-14.6),box(197,13.3,214.5,18.0),box(714,-60,745,-3),box(707,-60,730,-41.5),box(744,-8,800,61)]; g=(Polygon(L).exterior if k[0]=="M" else LineString(L)).buffer(.075,cap_style=2)
    if k=="M1": g=g&(box(-16.6,-9,-15.2,9)|box(0,-9,28,0)|box(149,0,181,9)|box(188.4,-9,192,9)|box(-18,-9,-14.8,9))
    if k=="M2": g=g&(box(221,-9,224.5,9)|box(300,0,495,9)|box(392,-9,604,0)|box(610,-60,712,60))
    for x in cut: g=g-x
    paint.append(g)
for w,pl in gp.LINE: paint.append(band(pl,w))
for d in gp.DASH:
    w,on,off,s,pl=d
    if not pl: continue
    pl=np.array(pl,float)
    while s<pl[-1,0]-1:
        q=np.linspace(s,s+on,9); paint.append(band(np.c_[q,np.interp(q,pl[:,0],pl[:,1])],w)); s+=on+off
for l_,a_,n_ in ((18.75,392.45,5),(14.85,391.1,5),(17.85,422.0,7),(14.2,424.2,6)):                        # dashes across the two mouths of the side road
    for i_ in range(n_): paint.append(band([(a_+1.0*i_,l_-.02*i_),(a_+1.0*i_+.5,l_-.02*i_-.01)],.15))
for i_ in range(10): paint.append(band([(621.9+.96*i_,-10.96-.098*i_),(622.4+.96*i_,-11.01-.098*i_)],.15))                       # mouth of the lane at s 626 (frames 854-864)
for i_ in range(5): paint.append(band([(623.35+.97*i_,-14.90-.13*i_),(623.85+.97*i_,-14.97-.13*i_)],.15))
LB=[(633.7,-.1),(639.4,-1.05),(647.4,-3.0),(653,-5.1),(658,-6.8),(664,-8.9),(673,-11.9),(682,-15.4),(690,-19.2),(697.7,-23.1),(708,-28.3),(713,-30.9)]; LC=[(613.4,5.7),(620,5.05),(626,4.35),(631.4,3.6),(640,2.2),(650.3,.15),(654.9,-1.15),(665,-5.3),(676,-9.5),(684,-13.0),(691,-16.3),(699.4,-20.4),(708,-24.9),(714.5,-28.2)]
paint+= [band(LB,.15,True),band(LC,.15,True),band([(711.6,-33.3),(716.6,-23.2)],.45)]
# stop line at the south, dashes at the merging lane 598-604
paint.append(band([(598,5.65),(601,6.15),(604,6.95)],.15))
# zebra bands: stripes placed one by one from the paint mask
KZB=dict(Z1=1.05,Z2=1.1,Z3=1.05,Z4=.95,Z5=1.25)
for nm,z in gp.ZEB.items():
    k=KZB[nm]; Lp,Rp=np.array(z["L"],float),np.array(z["R"],float); s=np.arange(max(Lp[0,0],Rp[0,0]),min(Lp[-1,0],Rp[-1,0]),.04); L=np.interp(s,*Lp.T); R_=np.interp(s,*Rp.T); fr=np.linspace(.1,.9,17); X=L[:,None]+(R_-L)[:,None]*fr; I=((s[:,None]+60)/.04).astype(int).clip(0,len(MK)-1).repeat(17,1); V=MK[I,((X+34)/.04).astype(int)]; t=s[:,None]-k*X; a=np.arange(t.min(),t.max(),.04); wt=np.repeat(((R_-L)>.35)[:,None],17,1); i=((t-a[0])/.04).astype(int).clip(0,len(a)-1); num=np.bincount(i[wt],V[wt],len(a)); den=np.bincount(i[wt],None,len(a)); pr=ndi.gaussian_filter1d(num/np.maximum(den,1),2); rr=[((p+q)/2) for p,q in runs(pr,.42,a,.3) if q-p<1.0]
    c0=np.array(rr); P0=2.04; idx=np.round((c0-c0[0])/P0).astype(int) if len(c0) else []; g=np.arange(idx.max()+1); m=np.interp(g,idx,c0); m=np.r_[np.arange(m[0]-P0,490.5,-P0)[::-1],m] if nm=="Z5" else m; inner=shp(np.vstack([Lp,Rp[::-1]])); st=[shp([(t0-.33+k*-6,-6),(t0+.33+k*-6,-6),(t0+.33+k*8,8),(t0-.33+k*8,8)]) for t0 in m]; paint.append(unary_union(st)&inner); O=(Lp if z["out"]=="L" else Rp); paint.append(band(O,.15)); print_.append((nm,len(m),len(c0)))
print("zebra stripes (placed, seen)",print_)
# crosswalks: stripe positions from the mean profile
def cross(s0,s1,l0,l1,ax):
    q=MK[int((s0+60)/.04):int((s1+60)/.04),int((l0+34)/.04):int((l1+34)/.04)]; v=q.mean(0 if ax=="s" else 1); x=(l0 if ax=="s" else s0)+np.arange(len(v))*.04; rr=[(a+b)/2 for a,b in runs(ndi.gaussian_filter1d(v,1.5),.3,x,.22)]; rr=np.array(rr); 
    if len(rr)<3: return []
    p=np.median(np.diff(rr)); p=p if .7<p<1.2 else .9; i=np.round((rr-np.median(rr))/p); A_=np.polyfit(i,rr,1);
    if ax=='s': A_=np.array([.9,np.angle(np.mean(np.exp(2j*np.pi*rr/.9)))/(2*np.pi)*.9]); A_[1]+=.9*np.round((np.median(rr)-A_[1])/.9)
    g=np.arange(np.ceil((x[0]+.1-A_[1])/A_[0]),np.floor((x[-1]-.1-A_[1])/A_[0])+1); c=A_[1]+A_[0]*g; print("cross",s0,l0,"pitch %.3f"%A_[0],len(c)); return [box(s0+.12,u-.225,s1-.12,u+.225) if ax=="s" else box(u-.225,l0+.05,u+.225,l1-.05) for u in c]
for a in ((-15.1,-11.2,-11.4,-2.55,"s"),(-15.1,-11.2,2.45,10.1,"s"),(184.5,188.4,-9.2,-2.4,"s"),(184.5,188.4,2.4,9.0,"s"),(224.5,228.5,-9.2,-2.4,"s"),(224.5,228.5,2.4,9.0,"s"),(197.6,214.2,-18.85,-14.9,"l"),(197.6,213.6,13.65,17.6,"l")): paint+=[x for x in cross(*a)]
# south crosswalks (slanted): quads
def slant(a,b,c,d,n):
    a,b,c,d=map(np.array,(a,b,c,d)); return [shp([a+(b-a)*(i/n),a+(b-a)*((i+.5)/n),d+(c-d)*((i+.5)/n),d+(c-d)*(i/n)]) for i in range(n)]
paint+=JPAINT
nolot=[k for k in J if k[:3] not in("tac","lot","dis","bik")]; gly=[]
for k in nolot:
    for a in J[k]:
        q=Polygon(a[0],[h for h in a[1:]]); q=q if q.is_valid else q.buffer(0); 
        if q.area>.03 and not (k.startswith("arrS_7") and False): gly.append(q)
for k,ds in (("arrL1",-21.9),("arrS1",-21.9)): gly+=[sh.affinity.translate(Polygon(a[0]),ds,0) for a in J[k] if Polygon(a[0]).area>.2]
P=unary_union([p.buffer(0) for p in paint]); G=unary_union(gly); allw=(P|G.buffer(.0))&road.buffer(-.01); allw=allw.simplify(.004); wz_=shp([(706,-61),(851,-61),(851,61),(706,61)]); emit("paint_white","paint_white",allw-wz_,"road",.004); emit("paint_worn","paint_worn",allw&wz_,"road",.004)
# lots: traced bays; panels
gl2=[]; red=unary_union([shp(x) for x in gp.RED])
for k in J:
    if k[:3] in("lot","dis"):
        for a in J[k]:
            q=Polygon(a[0],a[1:]); q=q if q.is_valid else q.buffer(0); 
            if q.area>.05: gl2.append(q)
gl2=unary_union(gl2)&Lall; grass=unary_union([shp(p) for m,p in gp.LOT if m in("lawn","soil_grass")]).buffer(.4); emit("paint_lot","paint_white",(gl2-grass).simplify(.01),"lot",.006); emit("paint_red","paint_red",(red&Lall)-gl2,"lot",.004)
# blue guide dashes along LB / LC
bl=[]
for pl,off in ((LB,.42),(LC,-.42),(LC,.42)):
    c=spline(pl,step=.25); c=c[(c[:,0]>682)&(c[:,0]<712)]; d=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; n=norm_out(c)
    for a in np.arange(.5,d[-1]-1,2.27): t=np.linspace(a,a+.9,4); q=np.c_[np.interp(t,d,c[:,0]),np.interp(t,d,c[:,1])]+off*.62*np.c_[np.interp(t,d,n[:,0]),np.interp(t,d,n[:,1])]; bl.append(band(q,.3))
emit("paint_redw","paint_redw",tosl(JR2.buffer(0))-allw,"road",.004); emit("paint_blue","paint_blue",unary_union(bl)-allw,"road",.004); emit("paint_bluew","paint_bluew",tosl(JB2.buffer(0))-allw,"road",.004)
# bicycle pictogram traced once, placed at every spot (s,lat, facing)
bk=[Polygon(a[0],a[1:]) for a in J["bike2"] if Polygon(a[0]).centroid.x>452.7]
emit("paint_walkE","paint_white",unary_union([band(pl_,w_) for w_,pl_ in gp.WLINE]),"walkE",.006)
from shapely.geometry import LineString as _LS,Point as _PT; from shapely import affinity as _af
_ln=lambda *P: _LS(P).buffer(.026,cap_style=2)
_g=unary_union([_PT(-.36,0).buffer(.23).difference(_PT(-.36,0).buffer(.18)),_PT(.36,0).buffer(.23).difference(_PT(.36,0).buffer(.18)),_ln((-.36,0),(-.17,.31),(.21,.31),(.05,0),(-.36,0)),_ln((.05,0),(-.19,.40)),_ln((-.29,.40),(-.10,.40)),_ln((.36,0),(.17,.43),(.32,.47))])
_g=_af.rotate(_g,90,origin=(0,0))
for s_,l_ in ((637.40,-13.80),): emit("paint_bikew","paint_white",_af.translate(_af.scale(_g,1.05,1.05,origin=(0,0)),s_-.12,l_),"walkW",.006)
emit("paint_bikew2","paint_white",_af.translate(_af.scale(_af.rotate(_g,180,origin=(0,0)),.76,.76,origin=(0,0)),453.12,-16.46),"walkW",.006)

# tactile paving on the 0.3 m grid
tiles=set(); T3=.3
def fill(a,b,c,d): [tiles.add((i,j)) for i in range(round(a/T3),round(b/T3)) for j in range(round(c/T3),round(d/T3))]
for a in gp.TAC: fill(*a)
for k,(a,b,c,d,w) in gp.RING.items():
    if "n" in w: fill(a,a+.6,c,d)
    if "s" in w: fill(b-.6,b,c,d)
    if "w" in w: fill(a,b,c,c+.6)
    if "e" in w: fill(a,b,d-.6,d)
for k,a,b in gp.STAIR:
    c,n=KS[k],NO[k]; ln=LineString(c); blk=BL[k]
    for i in range(int(a/T3),int(b/T3)+1):
        lo,hi=(c[:,1].min(),c[:,1].max())
        for j in range(int(max(lo-1,-24)/T3),int(min(hi+1,24)/T3)+1):
            p=sh.Point((i+.5)*T3,(j+.5)*T3)
            if .42<ln.distance(p)<.98 and blk.contains(p) and not (k=="W5" and i*T3>615 and j*T3<-14.2) and not (k=="E3" and j*T3<14.3): tiles.add((i,j))
TT=unary_union([box(i*T3+.004,j*T3+.004,(i+1)*T3-.004,(j+1)*T3-.004) for i,j in tiles]); kb=unary_union([LineString(KS[k]).buffer(.2) for k in KS if k[0]!="M"]); emit("tactile","tactile",(TT&W_)-kb,"walkW",.006); emit("tactile","tactile",(TT&E_)-kb,"walkE",.006); emit("tactile","tactile",TT&ISL,"isl",.006); print("tiles",len(tiles))
# covers
FL["lidf"]=None                                                                                     # covers are flat: a plane is fitted to the surface under each
def lidfield(s,l,a,b_,f):
    if FL["lidf"] is None: FL["lidf"]=FL[f].astype(float).copy()
    i=slice(int((s-a-.4-S0)/Rz),int((s+a+.4-S0)/Rz)+2); j=slice(int((l-b_-.4+LW)/Rz),int((l+b_+.4+LW)/Rz)+2); x=S0+(np.arange(i.start,i.stop)+.5)*Rz-s; y=-LW+(np.arange(j.start,j.stop)+.5)*Rz-l; X,Y=np.meshgrid(x,y,indexing="ij"); F=FL[f][i,j]; m=(np.abs(X)<a+.08)&(np.abs(Y)<b_+.08)&np.isfinite(F); c=np.linalg.lstsq(np.c_[X[m],Y[m],np.ones(m.sum())],F[m],rcond=None)[0]; r_=F[m]-np.c_[X[m],Y[m],np.ones(m.sum())]@c; FL["lidf"][i,j]=X*c[0]+Y*c[1]+c[2]+min(float(np.percentile(r_,97)),.02)
for s,l,rad,st in gp.LID:
    p=sh.Point(s,l); f="med" if abs(l)<2.2 and s<330 else "walkW" if W_.contains(p) else "walkE" if E_.contains(p) or pat["asph_walk"].contains(p) else "road" if road.contains(p) else "lot"; m=("lid_iron","lid_ring","lid_pale","lid_ring")[st]; lidfield(s,l,rad,rad,f); f="lidf"; (emit("lid"+str(st),m,p.buffer(rad,24),f,.007) if st not in (1,3) else (emit("lid1",m,p.buffer(rad+.02,32).difference(p.buffer(rad-.045,32)),f,.007),emit("lid%df"%st,"lid_fill" if st==1 else "lid_dark",p.buffer(rad-.045,32),f,.006)))
for s,l,a,b_ in gp.LIDSQ:
    p=sh.Point(s,l); f="walkW" if W_.contains(p) else "walkE" if E_.contains(p) or pat["asph_walk"].contains(p) else "lot"; lidfield(s,l,a/2,b_/2,f); f="lidf"; emit("lidsq","lid_sq",box(s-a/2,l-b_/2,s+a/2,l+b_/2),f,.007)
print("paint",round(time.time()-t0,1))
