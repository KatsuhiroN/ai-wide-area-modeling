"""clearance of the tyres in their wheel houses over the whole film: python chase/clearance.py [anim]; worst depth of tyre points under the outer skin (F0 < 0 = inside)"""
import sys, types, numpy as np; sys.modules["openvdb"]=types.ModuleType("openvdb"); sys.path[:0]=["chase","tools"]
D=np.load(sys.argv[1] if len(sys.argv)>1 else "chase/anim.npz"); T=D["T"]; m=np.flatnonzero((T>-2)&(T<34))[::3]
import gt, pc, cars_dim as CD
for n in ("hero","pc1","pc2"):
    M=gt if n=="hero" else pc; Wh=CD.W["hero" if n=="hero" else "police"]
    for ax,(xw,yw,R,w) in enumerate(Wh):
        th=np.radians(np.arange(20,161,10)); q=np.array([(-.5,.965),(-.40,1),(-.2,1),(0,1),(.2,1),(.40,1),(.5,.965)])     # tread and shoulders
        P=np.array([(R*k*np.cos(a),s*w,R*k*np.sin(a)) for a in th for s,k in q]); best=(9,);  side=(9,)
        for i in m:
            st=np.radians(D[n+"__st"][i]) if ax==0 else 0.; c,s_=np.cos(-st),np.sin(-st)
            for sg in (1,-1):
                X=np.stack([xw+P[:,0]*c-P[:,1]*s_*1, sg*yw+P[:,0]*s_+P[:,1]*c, R+P[:,2]],1)
                bp,br,he=(float(D[n+"__"+k][i]) for k in ("bp","br","he")); a,b=np.radians(-bp),np.radians(-br)      # body = Rz(0) Ry(a) Rx(b), offset he
                Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); Rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]); B=(X-[0,0,he])@(Ry@Rx)
                f=M.F0(B[:,0],B[:,1],B[:,2]); w_=M.well(B[:,0],np.abs(B[:,1]),B[:,2]); k=np.argmax(f*(w_>-.002)-9*(w_<=-.002)); up=B[:,2]>R+.30; z=f[up]
                if z.size and -z.max()<best[0]: best=(-z.max(),T[i],np.round(B[up][z.argmax()],3))
                o=w_>.0
                if o.any() and (-f[o].max())<side[0]: side=(-f[o].max(),T[i],np.round(B[o][f[o].argmax()],3))
        print(n,"axle",ax,"top of tyre under the skin by %.3f m at t %.2f %s"%best,"| cuts the panel outside the opening: %s"%(("%.3f at t %.2f %s"%side) if len(side)>1 else "never touches"))
