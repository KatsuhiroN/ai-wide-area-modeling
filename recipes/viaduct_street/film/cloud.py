"""Pictures of the dense cloud on the GPU: nearest point wins, 2 x 2 supersampling.  Points are kept in route coordinates (s, lateral, z) and in metres of the model."""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, os.path.join(M, "tools")]
import numpy as np, torch, math, json, route as R
D = "cuda"; T_ = lambda a, t=torch.float32: torch.as_tensor(np.asarray(a), dtype=t, device=D)
class Cloud:
    def __init__(s, step=1, s0=-150, s1=900):
        X = np.load(M + "/work/corr_xyz.npy", mmap_mode="r"); C = np.load(M + "/work/corr_rgb.npy", mmap_mode="r"); I = np.load(M + "/work/corr_idx.npy"); a, b = int(I[int(s0) + 150]), int(I[min(int(s1) + 150, len(I) - 1)]); s.r = torch.from_numpy(np.array(X[a:b:step])).to(D); s.c = torch.from_numpy(np.array(C[a:b:step])).to(D); k = torch.floor(s.r[:, 0]).long() + 200; s.st = torch.searchsorted(k, torch.arange(0, 1200, device=D)).cpu().numpy(); s.rnd = torch.rand(len(s.r), device=D, generator=torch.Generator(D).manual_seed(3)); s.P = torch.empty_like(s.r)
        for q in range(0, len(s.r), 8_000_000): s.P[q:q + 8_000_000] = s.world(s.r[q:q + 8_000_000])
    def world(s, r):
        """route -> model coordinates"""
        XY, TG = T_(R.XY), T_(R.T); u = ((r[:, 0] - R.S0) / R.DS); i = u.floor().long().clamp(0, len(XY) - 2); t = (u - i)[:, None]; c = XY[i] * (1 - t) + XY[i + 1] * t; g = TG[i] * (1 - t.clamp(0, 1)) + TG[i + 1] * t.clamp(0, 1); g = g / g.norm(dim=1, keepdim=True); return torch.stack([c[:, 0] - r[:, 1] * g[:, 1], c[:, 1] + r[:, 1] * g[:, 0], r[:, 2]], 1)
    def birth(s, C, r=20.0):
        """running number of the photograph near which a point lies (first one within r metres, else the nearest one)"""
        cs, cl = R.inv(C[:, :2]); cs, cl = T_(cs), T_(cl); S = torch.arange(-150, 901, 2.0, device=D); L = torch.arange(-60, 61, 2.0, device=D); G = torch.stack(torch.meshgrid(S, L, indexing="ij"), -1); d = torch.hypot(G[..., 0, None] - cs, (G[..., 1, None] - cl)); n = torch.arange(len(cs), device=D).float(); a = torch.where(d < r, n, torch.full_like(d, 1e9)).amin(-1); b = d.argmin(-1).float() + (d.amin(-1) - r).clamp(min=0) * .9; F = torch.where(a < 1e8, a + d.amin(-1) * .4, b); i = ((s.r[:, 0] + 150) / 2).round().long().clamp(0, len(S) - 1); j = ((s.r[:, 1] + 60) / 2).round().long().clamp(0, len(L) - 1); s.b = (F[i, j] + 14 * s.rnd ** 2).to(torch.float32); del i, j; torch.cuda.empty_cache()
    def draw(s, loc, at, hfov, W=1920, HH=1080, ss=2, ortho=None, r0=.012, gain=1.0, P=None, rng=None, alpha=None, now=None, age=10.0, glow=(255, 150, 40), bg=(9, 11, 14), far=None, roll=0.0, rmax=5, z0=.25, sel=None, up=None, zbuf=None, tint=None):
        """ortho = picture width in metres; rng = stations (s0, s1); alpha(route points) -> brightness 0..1; now = photograph reached; far = distance at which points fade; zbuf (HH, W) = depth of something solid in front"""
        P = s.P if P is None else P; loc, at = T_(loc), T_(at); f = at - loc; f = f / f.norm(); u0 = T_((0, 0, 1.) if up is None else up); r = torch.linalg.cross(f, u0); r = r / r.norm(); u = torch.linalg.cross(r, f)
        if roll: a = math.radians(roll); r, u = r * math.cos(a) + u * math.sin(a), u * math.cos(a) - r * math.sin(a)
        w, h = W * ss, HH * ss; F = w / 2 / math.tan(math.radians(hfov) / 2) if not ortho else w / ortho; best = torch.full((w * h,), 2 ** 62, dtype=torch.int64, device=D); a, b = (0, len(P)) if rng is None else (int(s.st[int(max(0, rng[0] + 200))]), int(s.st[int(min(1199, rng[1] + 200))])); step = 6_000_000
        for q in range(a, b, step):
            v = P[q:min(q + step, b)] - loc; z = v @ f; k = z > z0
            if now is not None: k &= s.b[q:min(q + step, b)] <= now
            if sel is not None: k &= sel[q:min(q + step, b)]
            i = k.nonzero()[:, 0]; v, z = v[i], z[i]; g = F / z if not ortho else torch.full_like(z, F); X, Y = w / 2 + (v @ r) * g, h / 2 - (v @ u) * g; k = (X > -4) & (X < w + 4) & (Y > -4) & (Y < h + 4); i, z, X, Y, g = i[k] + q, z[k], X[k], Y[k], g[k]; R_ = (r0 * g).clamp(.5, rmax)
            off = sorted((math.hypot(dx, dy), dx, dy) for dx in range(-rmax, rmax + 1) for dy in range(-rmax, rmax + 1) if dx * dx + dy * dy <= rmax * rmax + 5); xl, yl, code, last = X.long(), Y.long(), ((z * 1000).long() << 32) | i, -1; fx, fy = X, Y
            for d_, dx, dy in off:                                                                                        # fewer and fewer points: only the near ones cover the outer pixels
                if d_ * .95 > last and d_ > 0:
                    m = (R_ > d_ * .95).nonzero()[:, 0]; last = d_ * .95
                    if not len(m): break
                    R_, fx, fy, code = R_[m], fx[m], fy[m], code[m]
                xi, yi = (fx + dx).long(), (fy + dy).long(); o = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h); best.scatter_reduce_(0, yi[o] * w + xi[o], code[o], "amin")
        hit = best < 2 ** 62; zz = (best >> 32).float() / 1000
        if zbuf is not None: hit &= zz < torch.nn.functional.interpolate(zbuf[None, None], scale_factor=ss, mode="nearest")[0, 0].reshape(-1)
        i = (best & 0xffffffff)[hit]; c = (s.c[i].float() / 255) ** 2.2 * gain
        if tint is not None: c = c * (1 - tint[1]) + T_(tint[0]) * tint[1]
        if far: c = c * torch.exp(-zz[hit] / far)[:, None]
        if alpha is not None: c = c * alpha(s.r[i], P[i])[:, None]
        if now is not None: a_ = torch.exp(-(now - s.b[i]).clamp(min=0) / age)[:, None]; c = c * (1 - .7 * a_) + (T_(glow) / 255) ** 2.2 * a_ * 1.1
        B = (T_(bg) / 255) ** 2.2; I = B.expand(h * w, 3).clone(); I[hit] = c + (B * .4 if alpha is not None or far else 0); I = torch.nn.functional.avg_pool2d(I.reshape(h, w, 3).permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0); al = torch.nn.functional.avg_pool2d(hit.float().reshape(1, 1, h, w), ss)[0, 0]; return I, al
def bloom(I, k=.18, s=(6, 22), thr=.5):
    x = I.permute(2, 0, 1)[None]; b = (x - thr).clamp(min=0); o = 0
    for q in s: n = int(q * 3) | 1; g = torch.exp(-torch.arange(-n, n + 1, device=D).float() ** 2 / 2 / q / q); g = g / g.sum(); y = torch.nn.functional.conv2d(torch.nn.functional.pad(b, (n, n, 0, 0), mode="reflect"), g[None, None, None].expand(3, 1, 1, -1), groups=3); o = o + torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, n, n), mode="reflect"), g[None, None, :, None].expand(3, 1, -1, 1), groups=3)
    return I + (o[0].permute(1, 2, 0)) * k
def save(I, p, q=95):
    import cv2
    a = ((I.clamp(0, 1) ** (1 / 2.2)) * 255 + .5).to(torch.uint8).cpu().numpy()[:, :, ::-1]; t = p[:-4] + "_part.jpg"; cv2.imwrite(t, a, [1, q]); os.replace(t, p)
