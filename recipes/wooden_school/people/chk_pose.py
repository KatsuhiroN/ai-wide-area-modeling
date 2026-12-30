import sys,numpy as np, people as PP, human as h
from human import unit
def report(c,r,M):
    P=r.fk(); f=lambda b:P[b]; ang=lambda a,b:np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1)))
    for sd in 'LR':
        S,E,W=f('upperarm01.'+sd),f('lowerarm01.'+sd),f('wrist.'+sd); u,l=E-S,W-E; q=sd.lower(); T=r.D['spine01']; loc=T.T@unit(u); hd=r.D['wrist.'+sd]@unit(r.J[q+'-hand-3']-r.J[q+'-hand'])
        f2,f5=r.head['finger2-1.'+sd],r.head['finger5-1.'+sd]; pn=unit(np.cross(r.J[q+'-hand-3']-r.J[q+'-hand'],f5-f2))*(1 if sd=='R' else -1); palm=r.D['wrist.'+sd]@pn; th=unit(r.D['wrist.'+sd]@(r.head['finger1-1.'+sd]-r.head['finger5-1.'+sd]))
        w=lambda v:(M[:3,:3]@v).round(2)
        print(sd,'elbow bend %.0f'%ang(u,l),'upper arm in the chest frame (left,back,up)',loc.round(2),'wrist bend %.0f'%ang(l,hd),'forearm roll %.0f'%r.tw[sd],'| palm(body)',palm.round(2),'thumb side(body)',th.round(2),'finger dir world',w(hd),flush=True)
c=PP.Char('t1','point'); M=c.place(); a=np.radians(PP.CAST['t1']['yaw']); print('faces (world)',(M[:3,:3]@[0,-1,0]).round(2),'shoulders',(M@np.r_[c.base.fk()['upperarm01.R'],1]).round(2),(M@np.r_[c.base.fk()['upperarm01.L'],1]).round(2)); print('drape pose'); report(c,c.base,M)
S=(M@np.r_[c.base.fk()['upperarm01.R'],1])[:3]
for y,z in ((5.42,1.52),(5.42,1.18),(4.80,1.34),(4.46,1.52),(4.46,1.18)):
    d=np.array([30.56,y,z])-S; c.act=dict(aim=M[:3,:3].T@d,yaw=-44); r=c.pose(1.0); print('board',y,z,'distance %.2f'%np.linalg.norm(d)); report(c,r,M)
