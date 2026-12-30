"""The dense cloud for the tools of this folder: scripts/cloud_slice.py behind one function.  Environment: CLOUD = <prefix> of the cloud
(<prefix>_xyz.npy ...), SITE = project folder (default: current folder; output goes to work/ and views/ below it)"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
import cloud_slice
SITE = os.environ.get("SITE", os.getcwd()); _c = []
def cloud(): _c or _c.append(cloud_slice.Cloud(os.environ["CLOUD"])); return _c[0]
def box(x0, x1, y0, y1, z0=-9, z1=60, nrm=False): r = cloud().box((x0, y0, z0), (x1, y1, z1)); return r if nrm else r[:2]
def out(*p): f = os.path.join(SITE, *p); os.makedirs(os.path.dirname(f), exist_ok=True); return f
