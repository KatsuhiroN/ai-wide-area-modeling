"""Parts shared by the shrine buildings: layered copper eaves, barge boards, ridge with logs and crossed finials, hanging lanterns, bronze lanterns, stone railing, festoon"""
import numpy as np, math
from core import *; from temple import *; import stonework as S
STACK = [(0, 0, "cu_eave"), (.0, -.105, None), (.022, -.108, "cu_eave"), (.022, -.205, None), (.044, -.208, "cu_eave"), (.044, -.300, None), (.066, -.303, "cu_eave_lo"), (.066, -.43, None), (.15, -.435, "red_dk"), (.15, -.50, None), (.60, -.47, None)]
def stack(b, R, sl, prof=STACK, k=1.0, n=81, umin=None, umax=None, top=.0):
    """thick edge of a shingled roof: courses that step back downwards; corners meet in the mitre"""
    O, U, D, L, lim = slope_axes(sl); ln = lambda d, z: (lambda u: np.column_stack([O + U * u[:, None] + D * d, R.z(*(O + U * u[:, None]).T) + z + top]))(np.linspace(umin if umin is not None else d, umax if umax is not None else L - d, n)); m = None; P = [ln(d * k, z * k) for d, z, _ in prof]
    for i in range(len(prof) - 1):
        m = prof[i][2] or m; X = np.stack([P[i], P[i + 1]]); s = np.linspace(0, L, n); grid_surface(b, m if prof[i][2] or i == 0 or prof[i][1] != prof[i - 1][1] else m, X, np.stack([np.stack([s * 0 + prof[i][1], s], 1), np.stack([s * 0 + prof[i + 1][1], s], 1)]), flip=True)
def verge_stack(b, xv, s, ys, zf, prof=STACK, k=1.0):
    """the same layers along the sloping side edge of a roof (plane x = xv, s = outward direction)"""
    ys = np.asarray(ys, float); z = np.array([float(zf(y)) for y in ys]); t = np.r_[0, np.cumsum(np.hypot(np.diff(ys), np.diff(z)))]; m = None; fl = (s > 0) == (ys[-1] > ys[0])
    for i in range(len(prof) - 1):
        (d0, z0, m0), (d1, z1, _) = prof[i], prof[i + 1]; m = m0 or m; X = np.stack([np.column_stack([np.full(len(ys), xv - s * d0 * k), ys, z + z0 * k]), np.column_stack([np.full(len(ys), xv - s * d1 * k), ys, z + z1 * k])]); grid_surface(b, m, X, np.stack([np.stack([t * 0 + z0, t], 1), np.stack([t * 0 + z1, t], 1)]), flip=not fl)
def board(b, mat, xv, s, ys, zf, a, c, o, th, edge=None):
    """curved board in the plane x = xv - s*o between the depths a and c under the line zf"""
    ys = np.asarray(ys, float); z = np.array([float(zf(y)) for y in ys]); a_ = a if np.ndim(a) else np.full(len(ys), a); c_ = c if np.ndim(c) else np.full(len(ys), c); P = [(y, q - i) for y, q, i in zip(ys, z, a_)] + [(y, q - i) for y, q, i in zip(ys[::-1], z[::-1], c_[::-1])]; n = len(ys); 
    for i in range(n - 1): extrude(b, mat, [P[i], P[i + 1], P[2 * n - 2 - i], P[2 * n - 1 - i]], (xv - s * (o + th / 2), 0, 0), (0, 1, 0), Z, th, rnd=(.5, .5, .5), cap=True)
def boss(b, c, n, r=.07, mat="gold_leaf", petals=0):
    """gold nail cover; with petals: flat six-petalled flower with a dome in the middle (frame 556)"""
    c, n = np.asarray(c, float), unit(n)
    if not petals: lathe(b, mat, c, [(r, 0), (r, .012), (r * .80, .022), (r * .55, .024), (r * .50, .045), (r * .3, .058), (.001, .062)], 20, axis=n); return
    ex = unit(np.cross(Z, n)) if abs(n[2]) < .9 else np.array([1.0, 0, 0]); ey = np.cross(n, ex); a = np.linspace(0, 2 * np.pi, 73)[:-1]; q = r * (.70 + .32 * np.abs(np.cos(a * petals / 2)) ** .6); extrude(b, "brass_pl", np.c_[q * np.cos(a), q * np.sin(a)], c + n * .008, ex, ey, .016); lathe(b, "brass_old", c + n * .014, [(r * .40, 0), (r * .38, .010), (r * .24, .020), (.001, .024)], 18, axis=n)
def giboshi(b, c, r=.0725, mat="brass_old"):
    """cap of a newel: collar with three rings, neck, flattened ball with a small tip (frames 548 to 556)"""
    k = r / .0725; lathe(b, mat, c, [(r, -.02), (r * 1.06, -.004), (r * 1.06, .008), (r, .012), (r, .055), (r * 1.05, .058), (r * 1.05, .066), (r, .069), (r * .985, .148 * k), (r * 1.05, .152 * k), (r * 1.05, .163 * k), (r * .90, .170 * k), (r * .50, .178 * k), (r * .44, .188 * k), (r * .50, .198 * k), (r * .84, .212 * k), (r * .955, .236 * k), (r * .92, .260 * k), (r * .74, .280 * k), (r * .42, .293 * k), (r * .14, .299 * k), (r * .07, .306 * k), (.0005, .309 * k)], 28)
def gold_lantern(b, c):
    """six-sided hanging lantern of pale brass (frame 556): flat flared roof, tapered body with embossed panels, belt and closed foot; c = top of the roof"""
    c = np.asarray(c, float); a0 = math.radians(10); ring = lambda q, z: np.array([c + [math.cos(a0 + i * math.pi / 3) * q, math.sin(a0 + i * math.pi / 3) * q, z] for i in range(6)])
    def shell(q0, z0, q1, z1, m): b.add(m, np.vstack([ring(q0, z0), ring(q1, z1)]), [[i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i] for i in range(6)], np.zeros((24, 2)))
    G = "brass_old"; pr = [(.355, -.118, G), (.360, -.098, G), (.300, -.080, G), (.200, -.050, G), (.100, -.018, G), (.035, .0, G)]; [shell(q0, z0, q1, z1, m) for (q0, z0, m), (q1, z1, _) in zip(pr[:-1], pr[1:])]; b.add(G, ring(.355, -.118), [[5, 4, 3, 2, 1, 0]], np.zeros((6, 2)))
    for q0, z0, q1, z1, m in ((.225, -.118, .205, -.330, "brass_pl"), (.222, -.330, .222, -.352, G), (.215, -.352, .235, -.392, "brass_pl"), (.235, -.392, .225, -.405, G), (.225, -.405, .120, -.455, G)): shell(q1, z1, q0, z0, m)
    b.add(G, ring(.120, -.455), [[5, 4, 3, 2, 1, 0]], np.zeros((6, 2))); A, B = ring(.206, -.330), ring(.226, -.118)
    for i in range(6): j = (i + 1) % 6; bar(b, G, A[i], B[i], .020, .020, N=(1, 0, 0), ch=.003); m = (A[i] + A[j] + B[i] + B[j]) / 4; n = unit(np.cross(A[j] - A[i], B[i] - A[i])); n = n if n @ (m - c) > 0 else -n; [bar(b, G, A[i] + (B[i] - A[i]) * q, A[j] + (B[j] - A[j]) * q, .012, .012, N=Z, ch=.001) for q in (.06, .94)]; crest3(b, m + n * .001, n, .052, "brass_pl")
    lathe(b, G, c - Z * .004, [(.035, 0), (.045, .016), (.022, .030), (.030, .044), (.012, .058), (.001, .062)], 14); t = np.linspace(0, 2 * np.pi, 21); tube(b, G, [c + [math.cos(q) * .062, 0, .118 + math.sin(q) * .062] for q in t], .007, 8, cap=False); tube(b, "br_dark", [c + Z * .17, c + Z * .58], .006, 6)
def crest3(b, c, n, r=.13, mat="gold_leaf"):
    """round plate with the three-comma crest in relief"""
    c, n = np.asarray(c, float), unit(n); lathe(b, mat, c, [(r, 0), (r, .012), (r * .9, .02), (r * .86, .012), (.001, .012)], 28, axis=n); ex = unit(np.cross(Z, n)) if abs(n[2]) < .9 else np.array([1.0, 0, 0]); ey = np.cross(n, ex)
    for k in range(3): a0 = 2 * math.pi * k / 3 + .5; t = np.linspace(0, 1, 14); a = a0 + t * 2.5; rr_ = r * (.40 + .32 * t); P = [c + n * .014 + (ex * math.cos(q) + ey * math.sin(q)) * w for q, w in zip(a, rr_)]; tube(b, mat, P, np.r_[r * .22 * (1 - t[:-1] ** 1.3) + r * .02, r * .015], 8)
def ridge_box(b, xa, xb, yc, z, w=.62, h=.36, mat="cu_kasa", end="gold_leaf"):
    """ridge cover of a shrine roof: flared copper box, gilt ends"""
    p = [(-w * .62, -.16), (w * .62, -.16), (w * .5, 0), (w * .5, h * .62), (w * .60, h * .66), (w * .60, h * .80), (0, h), (-w * .60, h * .80), (-w * .60, h * .66), (-w * .5, h * .62), (-w * .5, 0)]; extrude(b, mat, p, ((xa + xb) / 2, yc, z), (0, 1, 0), Z, xb - xa)
    for x, s in ((xa, -1), (xb, 1)): q = [(y * 1.05, k * 1.05 - .005) for y, k in p[2:-1]]; extrude(b, end, q, (x + s * .02, yc, z), (0, 1, 0), Z, .05); extrude(b, "br_dark", [(y * .72, k * .72 + h * .10) for y, k in p[2:-1]], (x + s * .046, yc, z), (0, 1, 0), Z, .01)
def katsuogi(b, xs, yc, z, L=1.45, r=.13, mat="cu_dark", end="gold_leaf"):
    for x in xs:
        lathe(b, mat, (x, yc - L / 2, z), [(r * .86, 0), (r, L * .3), (r * 1.06, L * .5), (r, L * .7), (r * .86, L)], 18, axis=(0, 1, 0))
        for y, s in ((yc - L / 2, -1), (yc + L / 2, 1)): lathe(b, end, (x, y, z), [(r * .93, -.12), (r * .93, .0), (r * .85, .012), (.001, .014)], 18, axis=(0, s, 0))
def chigi(b, x, yc, z, L=2.6, ang=48, w=.17, t=.075, mat="cu_dark", end="gold_leaf", back=.5):
    a = math.radians(ang)
    for s in (-1, 1):
        d = np.array([0, s * math.cos(a), math.sin(a)]); n = np.array([0, -s * math.sin(a), math.cos(a)]); p = np.array([x + s * t * .52, yc, z]) - d * back; q = p + d * (L + back); bar(b, mat, p, q, w, t, N=(1, 0, 0), ch=.004); bar(b, end, q - d * .20, q + d * .012, w * 1.05, t * 1.12, N=(1, 0, 0), ch=.003)
        for k in (.50, .74): c = p + d * (L + back) * k; [bar(b, end, c + n * m * .028 - d * .15, c + n * m * .028 + d * .15, .010, t * 1.08, N=(1, 0, 0), ch=.001) for m in (-1, 1)]; [bar(b, end, c + d * m * .15 - n * .030, c + d * m * .15 + n * .030, .010, t * 1.08, N=(1, 0, 0), ch=.001) for m in (-1, 1)]
def hang_lantern(b, c, r=.20, h=.34, body="br_dark", roof="br_dark", pane="lamp_glass", hook=.35, gold=False, sq=True, rot=0.0):
    """hanging metal lantern: pyramid roof with a ring, box with panes, small feet; c = top of the roof"""
    c = np.asarray(c, float); N = 4 if sq else 6; a0 = math.pi / N + math.radians(rot); ring = lambda q, z, k=N: [c + np.array([math.cos(a0 + 2 * math.pi * i / k) * q, math.sin(a0 + 2 * math.pi * i / k) * q, z]) for i in range(k)]
    def shell(q0, z0, q1, z1, m, inn=False): A, B = ring(q0, z0), ring(q1, z1); V = np.array(A + B); b.add(m, V, [[i, (i + 1) % N, N + (i + 1) % N, N + i] for i in range(N)], np.zeros((4 * N, 2)))
    s2 = math.sqrt(2) if sq else 1 / math.cos(math.pi / 6); R = r * s2; H = h * .32
    for (u0, w0), (u1, w1) in zip([(1.55, 0), (1.55, .04), (1.0, .30), (.45, .72)], [(1.55, .04), (1.0, .30), (.45, .72), (.10, 1.0)]): shell(R * u0, -H * (1 - w0), R * u1, -H * (1 - w1), roof)
    b.add(roof, np.array(ring(R * 1.55, -H)), [list(range(N))[::-1]], np.zeros((N, 2))); lathe(b, roof, c - Z * .01, [(.018, 0), (.03, .025), (.012, .05), (.02, .065), (.001, .085)], 12); tube(b, body, [c + Z * .06, c + Z * hook], .006, 6)
    z0, z1 = -H - h * .62, -H + .002; k = r * .92; shell(k * s2 * .93, z0 + .03, k * s2 * .97, z1, pane); shell(k * s2 * 1.12, z0, k * s2 * 1.12, z0 + .035, body); b.add(body, np.array(ring(k * s2 * 1.12, z0)), [list(range(N))[::-1]], np.zeros((N, 2)))
    A, B = ring(k * s2 * .98, z0 + .02), ring(k * s2 * 1.02, z1)
    for i in range(N):
        j = (i + 1) % N; bar(b, body, A[i], B[i], .022, .022, N=(1, 0, 0), ch=.002); [bar(b, body, A[i] + (B[i] - A[i]) * q, A[j] + (B[j] - A[j]) * q, .012, .014, N=Z, ch=.001) for q in (.12, .5 if gold else .22, .92)]; m = (A[i] + A[j] + B[i] + B[j]) / 4; nn = unit(m - (c + Z * (m[2] - c[2]))); 
        if gold: crest3(b, m + nn * .004, nn, r * .42, "gold_kana")
        else: lathe(b, body, m + nn * .003, [(r * .34, 0), (r * .34, .006), (r * .20, .006), (r * .20, 0)], 16, axis=nn)
    for p in ring(k * s2 * 1.0, z0 - .035): bar(b, body, p, p + Z * .04, .03, .03, N=(1, 0, 0), ch=.004)
def bronze_lantern(b, c, H=2.10, mat="br_verd", low="br_verd2", dark="br_dark", rot=0.0):
    """cast bronze lantern read off frames 552 to 561 (heights above the plinth): six-sided foot with relief panels and beasts at the corners, rings, turned-down lotus, waisted shaft, lotus, six-sided tray, honeycomb fire box
    with two window frames, bell-shaped six-sided roof with rosettes, fern scrolls and bells, pierced neck, flaming jewel"""
    c = np.asarray(c, float); k = H / 2.10; A6 = [i * math.pi / 3 + math.radians(rot) for i in range(6)]; D = lambda a: np.array([math.cos(a), math.sin(a), 0.0]); L = lambda p, m=40, mt=low, **q: lathe(b, mt, c, [(r * k, z * k) for r, z in p], m, **q)
    def hexa(P, mt):
        for (r0, z0), (r1, z1) in zip(P[:-1], P[1:]): b.add(mt, np.array([c + (D(a) * r + Z * z) * k for r, z in ((r0, z0), (r1, z1)) for a in A6]), [[i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i] for i in range(6)], np.zeros((24, 2)))
    def relief(r, z, w, h, mt, i, n=9, seed=0):          # sunk panel with a curled beast: small tubes on a dark ground
        a = A6[i] + math.pi / 6; o = c + (D(a) * r * math.cos(math.pi / 6) + Z * z) * k; e = np.cross(Z, D(a)); q = np.linspace(0, 2 * np.pi, 25); rg = np.random.default_rng(seed + i); tube(b, mt, [o + (e * w / 2 * np.sign(math.cos(t)) * abs(math.cos(t)) ** .6 + Z * h / 2 * np.sign(math.sin(t)) * abs(math.sin(t)) ** .6) * k for t in q], .005 * k, 6, cap=False)
        for m in range(n): u = (m + .5) / n - .5; f = rg.uniform(0, 6.28); t = np.linspace(0, 4.6, 9); s = h * rg.uniform(.16, .26); tube(b, mt, [o + (e * (u * w * .86 + s * .9 * math.cos(f + x) * (1 - x / 7)) + Z * (s * math.sin(f + x) * (1 - x / 7) + .10 * h * math.sin(6 * u + seed)) + D(a) * .004) * k for x in t], np.linspace(.0085, .003, 9) * k, 6)
    hexa([(0, 0), (.415, 0), (.415, .022), (.385, .030), (.372, .040), (.350, .158), (.362, .166), (.362, .180), (0, .182)], "br_pale"); [relief(.366, .098, .25, .085, mat, i, 11, 3) for i in range(6)]
    for a in A6:          # beast heads on the corners of the foot
        d = D(a); e = np.cross(Z, d); o = c + (d * .372 + Z * .135) * k
        for s_, r_ in ((0, .040), (.035, .034), (.062, .022)): lathe(b, mat, o + (d * s_ + Z * (.02 - s_ * .25)) * k, [(r_ * k * math.sin(t), -r_ * k * math.cos(t)) for t in np.linspace(.02, 3.12, 8)], 12)
        [tube(b, mat, [o + (e * s * .020 + Z * .045) * k, o + (e * s * .040 + Z * .075 - d * .02) * k, o + (e * s * .035 + Z * .090 - d * .055) * k], [.010 * k, .008 * k, .003 * k], 6) for s in (-1, 1)]
    L([(.335, .180), (.335, .194), (.315, .198), (.318, .210), (.300, .214), (.302, .226), (.285, .230), (.262, .238), (.236, .246), (.236, .258), (.262, .262)], 48, mat); L([(.262, .262), (.292, .268), (.288, .282), (.262, .312), (.228, .345), (.198, .372), (.176, .388)], 96, lobes=12, lob=.055)
    for i in range(24): a = i * math.pi / 12; t = np.linspace(0, 6.6, 13); e = np.cross(Z, D(a)); s = .030 if i % 2 else .019; r0, z0 = (.262, .318) if i % 2 else (.205, .368); tube(b, low, [c + (D(a) * (r0 + .004 + (.55 if i % 2 else .4) * 0) + e * s * (1 - x / 9) * math.cos(x) + (Z * .72 - D(a) * .68) * s * (1 - x / 9) * math.sin(x)) * k for x in t], .0065 * k, 5)
    L([(.176, .388), (.182, .396), (.182, .410), (.170, .416), (.166, .424)]); L([(.160, .424), (.140, .470), (.124, .520), (.116, .565), (.118, .610), (.128, .650), (.143, .685), (.150, .694)], 96, lobes=12, lob=.028)
    for a in A6:          # long petal plates on the shaft
        for z0, z1, s in ((.44, .555, 1), (.688, .585, -1)):
            e = np.cross(Z, D(a)); R = lambda z: np.interp(z, [.424, .47, .52, .565, .61, .65, .694], [.162, .143, .127, .119, .121, .131, .152]) + .004; q = np.linspace(0, 1, 9); w = lambda x: .036 * math.sqrt(max(0, 1 - x ** 2.6)); tube(b, low, [c + (D(a) * R(z0 + (z1 - z0) * x) + e * w(x) + Z * (z0 + (z1 - z0) * x)) * k for x in q] + [c + (D(a) * R(z0 + (z1 - z0) * x) - e * w(x) + Z * (z0 + (z1 - z0) * x)) * k for x in q[::-1]], .0045 * k, 5)
    L([(.150, .694), (.168, .698), (.170, .712), (.160, .720), (.150, .724)]); L([(.150, .724), (.172, .744), (.205, .776), (.232, .812), (.246, .842), (.250, .856)], 96, lobes=16, lob=.07); hexa([(.245, .852), (.278, .858), (.300, .872), (.300, .880), (.288, .886), (.288, .962), (.302, .968), (.302, .982), (.270, .994), (.250, 1.000), (.0, 1.002)], low); [relief(.290, .924, .20, .046, low, i, 9, 20) for i in range(6)]
    R = lambda z: float(np.interp(z, [1.000, 1.03, 1.07, 1.12, 1.17, 1.22, 1.27, 1.32, 1.352], [.160, .186, .209, .224, .229, .224, .209, .184, .158])); L([(R(z) - .012, z) for z in np.linspace(1.004, 1.35, 10)], 30, dark); L([(.185, 1.000), (.190, 1.006), (.186, 1.016), (.170, 1.020)], 40); L([(.172, 1.335), (.180, 1.345), (.178, 1.358), (.0, 1.362)], 40)
    n = 50; h = 2 * math.pi * .229 / n; rows = int(.30 / (h * .87)); T = lambda i, z: c + (D(i * 2 * math.pi / n + math.radians(rot)) * R(z) + Z * z) * k; win = lambda i: (i % n) * 6 / n % 3          # the two halves carry one framed window each
    for r in range(rows):
        z = 1.028 + r * h * .87
        for i in range(n):
            w = win(i + r % 2 * .5)
            if 1.06 < w < 1.94: continue
            x = i + (r % 2) * .5; P = [(x + .5, z - h * .29), (x + .5, z + h * .29), (x, z + h * .58)]; [tube(b, low, [T(*P[a]), T(*P[a + 1])], .0036 * k, 4, cap=False) for a in (0, 1)]; tube(b, low, [T(x, z + h * .58), T(x - .5, z + h * .29)], .0036 * k, 4, cap=False)
    for i in range(6):
        a = A6[i]; tube(b, low, [c + (D(a) * (R(z) + .004) + Z * z) * k for z in np.linspace(1.012, 1.345, 11)], .0095 * k, 7)
        if i in (1, 4):
            q = lambda s, z: c + (D(a + math.radians(s)) * (R(z) + .003) + Z * z) * k; zz = np.linspace(1.045, 1.315, 9); [tube(b, low, [q(s, z) for z in zz], .0075 * k, 6) for s in (9, 30, 51)]; [tube(b, low, [q(s, z) for s in np.linspace(9, 51, 9)], .0075 * k, 6) for z in (1.045, 1.315)]; grid_surface(b, "br_lit", np.array([[c + (D(a + math.radians(s)) * (R(z) - .004) + Z * z) * k for s in np.linspace(9, 51, 9)] for z in zz])); [tube(b, low, [q(s, z) for z in zz], .003 * k, 5) for s in (16, 23, 37, 44)]; [tube(b, low, [q(s, z) for s in np.linspace(9, 51, 9)], .003 * k, 5) for z in (1.10, 1.155, 1.21, 1.265)]
    # roof: profile times the six sides, corners drawn out into tongues
    pr = [(.150, 1.366), (.300, 1.372), (.352, 1.378), (.362, 1.386), (.352, 1.400), (.318, 1.424), (.292, 1.452), (.274, 1.490), (.256, 1.535), (.232, 1.575), (.198, 1.605), (.150, 1.622), (.112, 1.632)]; M = 72; X = []
    for r, z in pr:
        f = np.clip((r - .26) / .10, 0, 1); row = []
        for m in range(M + 1): t = m / M * 2 * math.pi; u = (t % (math.pi / 3)) - math.pi / 6; hx = math.cos(math.pi / 6) / math.cos(u); hx = .5 + .5 * hx / 1.0 if r < .16 else .15 + .85 * hx; e = math.exp(-((math.pi / 6 - abs(u)) / .10) ** 2); row.append(c + (D(t + math.radians(rot)) * (r * hx + .085 * f ** 2 * e) + Z * (z + .012 * f * e - .010 * f * math.cos(3 * u))) * k)
        X.append(row)
    grid_surface(b, "br_pale", np.array(X), flip=True); [tube(b, "br_pale", [np.array(X)[j][int(round(i * M / 6)) % M] + Z * .002 for j in range(3, 12)], .008 * k, 6) for i in range(6)]
    for i in range(6):
        a = A6[i]; d = D(a); am = a + math.pi / 6; o = c + (D(am) * .272 * .97 + Z * 1.505) * k; nn = unit(D(am) + Z * .42); ey = unit(Z - nn * nn[2]); ex = np.cross(ey, nn)
        if i % 2 == 0: lathe(b, dark, o + nn * .001, [(.040 * k, 0), (.038 * k, .006), (.022 * k, .008)], 48, axis=nn, lobes=8, lob=.18); lathe(b, mat, o + nn * .006, [(.014 * k, 0), (.012 * k, .008), (.001, .010)], 12, axis=nn); tube(b, dark, [o - ey * .035 * k, o - ey * .070 * k], .004, 5)
        else: t = np.linspace(0, 2 * np.pi, 33); hh = np.c_[.0024 * 16 * np.sin(t) ** 3, .0024 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))] * k; tube(b, mat, [o + ex * x - ey * y + nn * .002 for x, y in hh], .0045 * k, 5); extrude(b, dark, hh[:-1] * .92, o + nn * .002, ex, -ey, .002)
        S1 = [(.36, 1.390), (.405, 1.392), (.445, 1.412), (.472, 1.448), (.482, 1.492), (.470, 1.532), (.440, 1.552), (.408, 1.543), (.394, 1.515), (.404, 1.490), (.428, 1.484), (.440, 1.502), (.430, 1.516)]; S2 = [(.395, 1.390), (.430, 1.384), (.468, 1.392), (.496, 1.416), (.500, 1.446), (.484, 1.462), (.466, 1.452), (.468, 1.436)]
        for Q, r0 in ((S1, .0145), (S2, .0095)): tube(b, mat, [c + (d * r + Z * z) * k for r, z in Q], np.linspace(r0, r0 * .5, len(Q)) * k, 7)
        for (r, z), s in zip(S1[2:9], (.012, .013, .014, .013, .012, .010, .008)): q = np.array([r - .438, z - 1.50]); q = q / np.linalg.norm(q); lathe(b, mat, c + (d * (r + q[0] * .014) + Z * (z + q[1] * .014)) * k, [(s * .8 * k * math.sin(t), -s * .8 * k * math.cos(t)) for t in np.linspace(.05, 3.09, 6)], 8)
        g = c + (d * .425 + Z * 1.375) * k; tube(b, dark, [g, g - Z * .048 * k], .0035, 5); [tube(b, dark, [g - Z * (.010 + .013 * j) * k + (d if j % 2 else np.cross(Z, d)) * .006 * math.cos(t) + Z * .008 * math.sin(t) for t in np.linspace(0, 2 * np.pi, 9)], .002, 4, cap=False) for j in range(3)]; lathe(b, "br_bell", g - Z * .160 * k, [(.044 * k, 0), (.046 * k, .006), (.037 * k, .018), (.031 * k, .045), (.030 * k, .075), (.026 * k, .096), (.014 * k, .108), (.007 * k, .112), (.007 * k, .120), (.0, .121)], 20); lathe(b, "br_bell", g - Z * .162 * k, [(.036 * k, .02), (.040 * k, .002), (.044 * k, .002)], 20)
    hexa([(.112, 1.630), (.128, 1.634), (.124, 1.646), (.104, 1.652), (.100, 1.728), (.112, 1.734), (.112, 1.748), (.060, 1.760), (.0, 1.762)], mat); [bar(b, dark, c + (D(A6[i] + math.pi / 6) * .0905 + Z * 1.672) * k, c + (D(A6[i] + math.pi / 6) * .0885 + Z * 1.712) * k, .060 * k, .004, N=D(A6[i] + math.pi / 6), ch=.0) for i in range(6)]
    L([(.050, 1.758), (.036, 1.775), (.036, 1.792), (.046, 1.796), (.046, 1.804), (.034, 1.810)], 24, mat); L([(.034, 1.810), (.052, 1.822), (.084, 1.838), (.106, 1.846), (.100, 1.852), (.060, 1.850), (.030, 1.852)], 48, mat, lobes=8, lob=.06); L([(.040 * 1.35 * math.sin(t), 1.912 - .040 * 1.42 * math.cos(t)) for t in np.linspace(.35, 3.13, 14)], 24, mat)
    for i in range(12):          # flames round the jewel
        a = i * math.pi / 6; d = D(a); e = np.cross(Z, d) * (1 if i % 2 else -1); z1 = 2.04 if i % 2 else 1.985; q = [(.028, 1.852, 0), (.060, 1.868, .1), (.084, 1.900, .5), (.082, 1.940, .8), (.060, 1.985, .4), (.036, z1 - .005, -.2), (.018, z1 + .055, 0)]; tube(b, mat, [c + (d * r + Z * z + e * w * .018) * k for r, z, w in q], np.array([.006, .010, .012, .011, .009, .006, .001]) * k, 6, squash=.55)
def stone_rail(b, P, z0, h=.86, mat="gr_white", posts=None, caps=(), pw=.17, plate=(), step=None, knob=None):
    """stone railing measured in frame 552: ground beam .24, low slot with stout blocks, middle beam .115, slot with small struts, round top rail; round posts with brass caps at the ends (caps = indices), square ones between; z0 number or function of the distance along the line"""
    P = [np.asarray(p, float) for p in P]; k = 0; q_ = h / .86
    for i, (p, q) in enumerate(zip(P[:-1], P[1:])):
        L = np.linalg.norm(q - p); d = np.r_[(q - p) / L, 0]; zf = z0 if callable(z0) else (lambda s, z=z0: z); W = lambda s: np.r_[p, zf(s)] + d * s; n = posts[i] if posts else max(1, int(round(L / 1.35))); st = np.linspace(0, L, n + 1)
        for a, c in zip(st[:-1], st[1:]):
            a_, c_ = a + pw * .42, c - pw * .42; bar(b, mat, W(a_) + Z * .115 * q_, W(c_) + Z * .115 * q_, .19, .25 * q_, N=Z, ch=.012, seg=9); bar(b, mat, W(a_) + Z * .492 * q_, W(c_) + Z * .492 * q_, .13, .115 * q_, N=Z, ch=.012, seg=9); tube(b, mat, [W(a_) + Z * .752 * q_, W(c_) + Z * .752 * q_], .046, 20); m = max(1, int(round((c - a) / .78)))
            for t in range(m): s = a + (c - a) * (t + .5) / m; bar(b, mat, W(s - .085) + Z * .335 * q_, W(s + .085) + Z * .335 * q_, .11, .215 * q_, N=Z, ch=.008, seg=9); s += .02; bar(b, mat, W(s - .028) + Z * .63 * q_, W(s + .028) + Z * .63 * q_, .07, .18 * q_, N=Z, ch=.006, seg=9)
        for j, s in enumerate(st):
            if i and j == 0: continue
            if k in caps: lathe(b, mat, W(s) - Z * .04, [(.118, 0), (.118, .985 * q_), (.112, .998 * q_), (.0, 1.0 * q_)], 40); giboshi(b, W(s) + Z * (.96 * q_))
            else: bar(b, mat, W(s) - Z * .04, W(s) + Z * .90 * q_, pw, pw, N=d, ch=.022, seg=9)
            k += 1
    for i, s, r in plate:
        p, q = P[i], P[i + 1]; d = np.r_[(q - p) / np.linalg.norm(q - p), 0]; n = np.cross(d, Z); c = np.r_[p, (z0 if not callable(z0) else z0(s))] + d * s + Z * h * .605; lathe(b, mat, c - n * .09, [(r * .92, 0), (r, .02), (r, .16), (r * .90, .18), (r * .84, .165), (.001, .165)], 32, axis=n)
        for t0 in range(3): a0 = 2 * math.pi * t0 / 3; t = np.linspace(0, 1, 12); a = a0 + t * 2.4; ex, ey = d, Z; tube(b, mat, [c + n * .078 + (ex * math.cos(u) + ey * math.sin(u)) * r * (.36 + .30 * w) for u, w in zip(a, t)], r * .20 * (1 - t ** 1.4) + .006, 8)
def rope(b, P, r=.035, mat="ropestraw", turns=9.0, strands=3, m=8, taper=None, n=None):
    """twisted straw rope along a polyline"""
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = n or max(24, int(s[-1] / .02)); t = np.linspace(0, s[-1], n); C = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); A = np.cross(T, [.0, .02, 1.0]); A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; B_ = np.cross(T, A); k = np.interp(t / s[-1], *(np.array(taper).T)) if taper else np.ones(n)
    for j in range(strands): a = 2 * math.pi * (t * turns / s[-1] * s[-1] / 1.0 * .55 + j / strands); tube(b, mat, C + (A * np.cos(a)[:, None] + B_ * np.sin(a)[:, None]) * (r * .52 * k)[:, None], r * .56 * k, m)
def shide(b, c, d, w=.12, h=.95, mat="shide", folds=4, flip=1):
    """zigzag paper streamer hanging from c; d = direction of the rope: strips fold back and forth, each hangs from the outer half of the one above"""
    d = unit(d); n = np.cross(d, Z); c = np.asarray(c, float); hh = h / (folds * .80 + .2); s = w * .55; x = 0.0
    for k in range(folds):
        o = c + d * x - Z * hh * k * .80 + n * .004 * k; lean = -flip * s * .62; q = [o - d * w / 2, o + d * w / 2, o + d * (w / 2 + lean) - Z * hh, o + d * (-w / 2 + lean) - Z * hh]; V = np.array(q); V[2:] += n * .012; b.add(mat, V, [[0, 1, 2, 3]], np.array([(0, 0), (w, 0), (w, hh), (0, hh)])); x += flip * s * .72
def rain_chain(b, c, z1, mat="chain_v", pitch=.10, r=.050):
    """chain of short bronze sleeves held by two straps each (frame 556)"""
    c = np.asarray(c, float); n = int((c[2] - z1) / pitch)
    for k in range(n):
        q = c - Z * (k + 1) * pitch; lathe(b, mat, q, [(r * .80, .0), (r * .92, .004), (r, pitch * .60), (r * 1.04, pitch * .64), (r * .95, pitch * .64), (r * .74, .006), (r * .5, .004)], 18); a = math.pi / 2 * (k % 2) + .4
        for s in (0, math.pi): d = np.array([math.cos(a + s), math.sin(a + s), 0]); bar(b, mat, q + d * r * .86 + Z * pitch * .55, q + d * r * .80 + Z * pitch * 1.02, .020, .006, N=d, ch=.001)
def plane_roof(b, mat, e0, e1, t1, t0, sag=.0, c=.235, step=.006, th=.10, edge="cu_eave", soffit=None, joint=.62, under=True, rafters=None, wood="hall_brown2", rw=.06, rh=.08, inset=.06, rl=1.0, gut=None, bump=None):
    """sheet roof on four corners: eave e0 -> e1, top t0 -> t1 (seen from outside: eave left to right).  sag = hollow of the slope in the middle; courses with standing joints, edge board, soffit, rafters, gutter"""
    e0, e1, t1, t0 = [np.asarray(q, float) for q in (e0, e1, t1, t0)]; L = np.linalg.norm(e1 - e0); H_ = np.linalg.norm((t0 + t1) / 2 - (e0 + e1) / 2); k = max(1, int(round(H_ / c))); n = max(2, int(L / joint) + 1)
    def at(u, w): a = e0 + (e1 - e0) * u[:, None]; t = t0 + (t1 - t0) * u[:, None]; p = a + (t - a) * w; p[:, 2] -= sag * 4 * w * (1 - w); return p + (bump(u, w) if bump else 0)
    nn = unit(np.cross(e1 - e0, t0 - e0)); X, UV = [], []
    for j in range(k):
        off = (.5 if j % 2 else 0) / n; ub = np.clip((np.arange(n + 2) / n) - off, 0, 1); ub = np.unique(ub); u = np.linspace(0, 1, max(2, n * 2)); w0, w1 = j / k, (j + 1) / k; r = [at(u, w0) - nn * .004, at(u, w0) + nn * step, at(u, w1) + nn * .0]
        for a in range(len(ub) - 1): m = (u >= ub[a] - 1e-9) & (u <= ub[a + 1] + 1e-9); uu = np.unique(np.r_[ub[a], u[m], ub[a + 1]]); q = np.stack([at(uu, w0) - nn * .004, at(uu, w0) + nn * step, at(uu, w1) + nn * .001]); uv = np.stack([np.stack([np.full(len(uu), v), uu * L], 1) for v in (w0 * H_ - .01, w0 * H_, w1 * H_)]); grid_surface(b, mat, q, uv, flip=True)
    u = np.linspace(0, 1, max(2, int(L / .5) + 1)); E = at(u, 0.0); D = unit(((t0 + t1) / 2 - (e0 + e1) / 2) * [1, 1, 0]); lo = E - Z * th + D * .03
    grid_surface(b, edge, np.stack([E + nn * step, lo]), flip=False)
    if under: T = np.stack([at(u, w) - Z * (th if w == 0 else th * .9) + (D * .03 if w == 0 else 0) for w in np.linspace(0, 1, 6)]); grid_surface(b, soffit or edge, T, flip=False)
    for q0, q1 in ((e0, t0), (e1, t1)):
        s = 0.0 if q0 is e0 else 1.0; A = np.stack([at(np.array([s]), w)[0] for w in np.linspace(0, 1, 9)]); grid_surface(b, edge, np.stack([A + nn * step, A - Z * th]), flip=s > 0)
    if rafters:
        m = int(L / rafters)
        for i in range(m): uu = np.array([(i + .5) / m]); w = min(1.0, rl / H_); p, q = at(uu, inset / H_)[0], at(uu, w)[0]; bar(b, wood, p - Z * (th + rh / 2), q - Z * (th + rh / 2), rw, rh, N=Z, ch=.002)
    if gut: gutter(b, E - D * .06 - Z * .10, gut)
def gutter(b, P, mat="cu_gutter", r=.055):
    a = np.linspace(math.pi, 2 * math.pi, 8); pr = [(r * math.cos(t), r * math.sin(t)) for t in a] + [(r * .86 * math.cos(t), r * .86 * math.sin(t)) for t in a[::-1]]; sweep(b, mat, np.asarray(P, float), pr)
def pchip(pts):
    """monotone cubic through the points"""
    x, y = np.array(pts, float).T; h = np.diff(x); d = np.diff(y) / h; m = np.zeros(len(x)); m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1): m[i] = 0 if d[i - 1] * d[i] <= 0 else (h[i - 1] + h[i]) * 3 / ((2 * h[i] + h[i - 1]) / d[i - 1] + (h[i] + 2 * h[i - 1]) / d[i])
    def f(q): q = np.clip(np.asarray(q, float), x[0], x[-1]); i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(h) - 1); t = (q - x[i]) / h[i]; return (2 * t ** 3 - 3 * t ** 2 + 1) * y[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i] + (-2 * t ** 3 + 3 * t ** 2) * y[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1]
    return f
def karahafu(b, x0, x1, yc, prof, s=1, mat="cu_roof", edge="cu_eave", th=.42, wood="hall_brown2", c=.30, n=61):
    """undulating porch gable: sheet running along x between x0 (front) and x1, profile z over |y - yc|; s = outward sign of the front along x"""
    P = pchip(prof); hw = prof[-1][0]; y = np.linspace(-hw, hw, n); z = P(np.abs(y)); m = max(1, int(abs(x1 - x0) / 1.0)); t = np.r_[0, np.cumsum(np.hypot(np.diff(y), np.diff(z)))]; k = int(t[-1] / c)
    for j in range(k):                                                                                                            # courses run up from both eaves to the crown
        a, e = t[-1] * j / k, t[-1] * (j + 1) / k; yy = np.interp([a, (a + e) / 2, e], t, y); zz = P(np.abs(yy)); up = 1 if yy[1] < 0 else -1; o = np.array([.010, .004, .0])[::up]
        for i in range(m): xa, xb = x0 + (x1 - x0) * i / m, x0 + (x1 - x0) * (i + 1) / m; X = np.stack([np.column_stack([np.full(3, x), yc + yy, zz + o]) for x in (xa, xb)]); grid_surface(b, mat, X, np.stack([np.column_stack([[a, (a + e) / 2, e], np.full(3, x)]) for x in (xa, xb)]), flip=(x1 > x0))
    lay = [(0, .0, edge), (.0, .30, edge), (.03, .305, edge), (.03, .62, edge), (.06, .625, edge), (.06, 1.0, "cu_eave_lo")]
    for i in range(len(lay) - 1): (d0, h0, mm), (d1, h1, _) = lay[i], lay[i + 1]; X = np.stack([np.column_stack([np.full(n, x0 - s * d0), yc + y * (1 - d0 / hw), z - h0 * th]), np.column_stack([np.full(n, x0 - s * d1), yc + y * (1 - d1 / hw), z - h1 * th])]); grid_surface(b, mm, X, flip=s > 0)
    X = np.stack([np.column_stack([np.full(n, x), yc + y, z - th]) for x in (x0 - s * .06, x1)]); grid_surface(b, wood, X, flip=x1 < x0)
    for e in (-1, 1): xx = np.linspace(x0, x1, 5); Y = yc + e * hw; X = np.stack([np.column_stack([xx, np.full(5, Y - e * d), np.full(5, P(hw) - h * th)]) for d, h in ((0, 0), (0, .3), (.03, .3), (.03, .62), (.06, .62), (.06, 1.0))]); grid_surface(b, edge, X, flip=(e > 0) == (x1 > x0))
    yb = np.linspace(-hw + .12, hw - .12, n); board(b, wood, x0, s, yc + yb, lambda q: P(abs(q - yc)), th * .98, th * .98 + .30 + .10 * (1 - np.abs(yb) / hw), .16, .08)
    for xr_ in np.arange(min(x0, x1) + .35, max(x0, x1), .30): bar_y = np.linspace(-hw + .25, hw - .25, 25); sweep(b, wood, np.column_stack([np.full(25, xr_), yc + bar_y, P(np.abs(bar_y)) - th - .07]), [(-.03, -.04), (.03, -.04), (.03, .04), (-.03, .04)])
    return P
def oni(b, c, d, w=1.1, h=.75, mat="br_dark", gold=True):
    """bronze ridge ornament: scrolled cloud plate with a round crest"""
    d = unit(d); s = unit(np.cross(Z, d)); c = np.asarray(c, float); a = np.linspace(0, math.pi, 41); R = 1 + .10 * np.abs(np.sin(a * 5)) + .05 * np.sin(a * 13); ol = [(w * .5 * r * math.cos(t), h * r * math.sin(t) ** .8) for t, r in zip(a, R)]; extrude(b, mat, ol + [(-w * .5, -.12), (w * .5, -.12)], c, s, Z, .14)
    for e in (-1, 1):
        for i, (q, z, r) in enumerate(((.36, .10, .13), (.26, .38, .11), (.44, -.02, .09))): spiral(b, mat, c + d * .08 + s * e * w * q + Z * h * z, s * e, Z, r, 1.5, .024, .10)
    disc(b, mat, c + d * .05 + Z * h * .42, d, h * .24, .06, 24); (disc(b, "gold_leaf", c + d * .10 + Z * h * .42, d, h * .19, .02, 24), crest3(b, c + d * .12 + Z * h * .42, d, h * .16)) if gold else None
