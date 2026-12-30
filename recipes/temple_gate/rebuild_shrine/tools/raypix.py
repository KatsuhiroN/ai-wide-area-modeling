"""rays and points from pixels of look2 views: ray(f,hd,pt,fov,w,h,x,y) -> origin, direction; onz(ray,z) -> point at height z; meet(rays) -> nearest point, residuals"""
import numpy as np, look2
def ray(f, hd, pt, fov, w, h, x, y):
    F = w / 2 / np.tan(np.radians(fov / 2)); a, b = (x - w / 2) / F, (h / 2 - y) / F; p, t = np.radians(pt), np.radians(hd); fw = np.array([np.sin(t) * np.cos(p), np.cos(t) * np.cos(p), np.sin(p)]); r = np.array([np.cos(t), -np.sin(t), 0]); u = np.cross(r, fw); d = fw + a * r + b * u; return np.asarray(look2.FR[f], float), d / np.linalg.norm(d)
def onz(q, z): o, d = q; return o + d * (z - o[2]) / d[2]
def meet(Q):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in Q: M = np.eye(3) - np.outer(d, d); A += M; b += M @ o
    p = np.linalg.solve(A, b); return p, [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o))) for o, d in Q]
