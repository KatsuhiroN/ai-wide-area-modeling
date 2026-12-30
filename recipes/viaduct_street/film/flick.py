"""flicker of consecutive frames: neighbours moved onto each other by optical flow, what is left.   flick.py dir ext first last step out.jpg"""
import cv2,numpy as np,sys
d,e,a,b,s,o=sys.argv[1:7]; a,b,s=int(a),int(b),int(s); rd=lambda q,x,k: cv2.imread("%s/%04d.%s"%(q,k,x)).astype(np.float32); g=lambda x:cv2.cvtColor(np.clip(x,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY); D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def mot(p,q): fl=D.calc(g(p),g(q),None); Y,X=np.mgrid[:p.shape[0],:p.shape[1]].astype(np.float32); return np.abs(cv2.remap(q,X+fl[...,0],Y+fl[...,1],cv2.INTER_CUBIC)-p).mean(2)
R=[]
for q,x in ((d,e),("anim/col_photo","jpg")): m=np.mean([mot(rd(q,x,k),rd(q,x,k+1)) for k in range(a,b,s)],0); R+=[rd(q,x,(a+b)//2),cv2.applyColorMap(np.clip(m*14,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)]; print(q,"residual mean %.2f  90%% %.2f"%(m.mean(),np.percentile(m,90)))
cv2.imwrite(o,np.hstack(R),[1,90])
