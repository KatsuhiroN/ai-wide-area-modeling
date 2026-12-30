"""The hero car: a front-engined two-seat coupe of no existing make"""
import numpy as np; from form import *
XF, XR, R = 1.340, -1.330, .345; RA = .392; RF = .385                               # axles, tyre radius, arch radius
Wp = curve([(2.6, .74), (2.2, .82), (1.95, .885), (1.65, .940), (1.34, .962), (.95, .936), (.4, .915), (-.3, .920), (-.8, .945), (-1.33, .968), (-1.7, .955), (-2.0, .905), (-2.4, .82)], .07)
Zh = curve([(2.6, .43), (2.3, .545), (2.1, .625), (1.8, .715), (1.4, .788), (1.0, .838), (.75, .861), (.4, .882), (0, .90), (-.6, .925), (-1.0, .945), (-1.5, .968), (-1.85, .982), (-2.10, 1.000), (-2.28, 1.018), (-2.6, 1.04)], .05)
Zr = curve([(1.3, .62), (1.0, .79), (.72, .925), (.40, 1.075), (.10, 1.192), (-.15, 1.250), (-.42, 1.274), (-.70, 1.268), (-1.0, 1.230), (-1.35, 1.148), (-1.70, 1.045), (-2.0, .945), (-2.3, .84)], .09)
Wg = curve([(1.3, .52), (.9, .66), (.5, .765), (.1, .800), (-.4, .806), (-.9, .772), (-1.3, .695), (-1.7, .585), (-2.1, .45)], .10)
Zc = curve([(2.4, .60), (2.0, .665), (1.7, .728), (1.34, .770), (1.0, .765), (.6, .745), (-.2, .765), (-.9, .805), (-1.5, .83), (-2.3, .85)], .10)      # shoulder line
def side(x, z):
    d = z - Zc(x); door = sig(x + .92, .10) * sig(.92 - x, .10); rf, rr = np.hypot(x - XF, z - R), np.hypot(x - XR, z - R)
    y = Wp(x) - .62 * sp(d - .005, .012) - .10 * sp(-d, .05) * door * 0 - door * (.050 * bell(z - .47 - .05 * x * 0, .115)) + door * .012 * bell(z - .235, .05) - .75 * sp(.185 - z, .02) - .025 * sp(-d - .06, .05) * 1.2
    return y + .042 * bell(np.maximum(rf - .400, 0), .085) * sig(Zc(x) + .02 - z, .03) + .036 * bell(np.maximum(rr - .405, 0), .085) * sig(Zc(x) + .02 - z, .03)
def top(x, a):
    return Zh(x) - .040 * (a / .9) ** 2 - .05 * (a / .9) ** 4 + .122 * bell(x - 1.30, .50) * sig(a - .645, .052) + .088 * bell(x + 1.28, .52) * bell(a - .80, .17) + .020 * bell(a - .30, .10) * sig(x - .7, .15) * sig(2.05 - x, .12) - .012 * bell(a, .16) * sig(x - .7, .15) * sig(2.1 - x, .1)
def front(a, z):
    return 2.225 - .40 * (a / .92) ** 2.8 - .10 * sp(z - .52, .03) - .85 * sp(z - .60, .03) - .10 * sp(.30 - z, .03) + .018 * bell(z - .215, .035)
def rear(a, z):
    return -2.250 + .20 * (a / .92) ** 3.0 + .22 * sp(.80 - z, .05) * sig(z - .30, .04) * .6 + .05 * bell(z - .72, .06) - .020 * bell(z - .985, .03) + .12 * sp(.36 - z, .03)
def winx(x, a): return x + (.235 * sig(x + .35, .12) - .06 * sig(-.35 - x, .12)) * (a / .72) ** 2
def sideg(x, z): d = z - .90; return Wg(x) - .40 * d - .42 * d * np.abs(d)
def F0(x, y, z):
    a = np.sqrt(y * y + 1e-6); lo = smax(z - top(x, a), a - side(x, z), .022); lo = smax(lo, x - front(a, z), .022); lo = smax(lo, rear(a, z) - x, .010); lo = smax(lo, .135 + .05 * sig(-1.75 - x, .1) - z, .010)
    gh = smax(z - Zr(winx(x, a)) + .030 * (a / .6) ** 2 + .035 * (a / .6) ** 4, a - sideg(x, z), .016); gh = smax(smax(gh, .70 - z, .02), -1.98 - x, .02); return smin(lo * .8, gh * .85, .012)
# openings (positive = keep): intakes in the nose, vent behind the front wheel, diffuser, wheel wells
MOUTH = [(-.50, .195), (.50, .195), (.56, .30), (.46, .415), (-.46, .415), (-.56, .30)]; DUCT = [(.60, .205), (.815, .215), (.80, .40), (.665, .355)]; VENT = [(.80, .50), (.905, .69), (.862, .695), (.72, .50), (.76, .36), (.80, .36)]
def well(x, a, z): return np.minimum(np.maximum(np.hypot(x - XF, z - R - .010) - RF, .60 - a), np.maximum(np.hypot(x - XR, z - R - .012) - RA, .60 - a))
def F(x, y, z):
    a = np.sqrt(y * y + 1e-6); f = F0(x, y, z); k = .0045
    f = smax(f, -np.maximum(poly(MOUTH, y, z, .035), 1.99 - x), k); f = smax(f, -np.maximum(poly(DUCT, a, z, .025), 1.72 - x), k); f = smax(f, -np.maximum(poly(VENT, x, z, .010), .855 - a), k)
    f = smax(f, -np.maximum(np.maximum(a - .60, z - .335 - .02 * (a / .6) ** 2), x + 1.98), k); f = smax(f, -well(x, a, z), .0035); return f
ax = lambda y: np.abs(y)
DLO = [(.545, .925), (.36, 1.035), (.10, 1.140), (-.15, 1.198), (-.45, 1.222), (-.75, 1.212), (-1.02, 1.168), (-1.30, 1.082), (-1.245, 1.012), (-.70, .962), (0., .932)]
DOOR = smooth_line([(.62, .90), (.665, .72), (.63, .50), (.52, .265), (.10, .240), (-.40, .240), (-.555, .285), (-.68, .48), (-.79, .72), (-.80, .97)], it=3)
HL = [(1.80, .50), (2.12, .655), (1.98, .70), (1.66, .755), (1.50, .772), (1.58, .705)]      # in side view + see hl()
def onside(x, y, z): return .50 - np.abs(y)
def hl(x, y, z):
    a = np.abs(y); return np.maximum(poly([(.47, .597), (.62, .578), (.845, .628), (.868, .700), (.78, .688), (.62, .652), (.49, .632)], a, z, .010), 1.745 - x)
def tl(x, y, z):
    a = np.abs(y); return np.maximum(poly([(-.02, .772), (.60, .772), (.84, .755), (.97, .775), (.97, .835), (.84, .852), (.60, .835), (-.02, .828)], a, z, .010), x + 1.80)
def cowl(a): return .735 - .27 * (a / .72) ** 2
def shield(x, y, z):
    a = np.abs(y); return np.maximum.reduce([x - cowl(a) + .02, .085 - .26 * (a / .72) ** 2 - x, a - sideg(x, z) + .047, .80 - z])
def back(x, y, z):
    a = np.abs(y); return np.maximum.reduce([x + .93 + .02 * (a / .6) ** 2, -1.80 + .05 * (a / .5) ** 2 - x, a - sideg(x, z) + .070, .88 - z])
def dlo(x, y, z): return np.maximum(poly(DLO, x, z, .012), onside(x, y, z) - .05)
def isw(x, y, z): return well(x, np.abs(y), z) - .0035
HOOD = smooth_line([(.60, -.6), (.60, .30), (.50, .56), (.68, .655), (1.2, .672), (1.6, .665), (1.90, .585), (2.03, .32), (2.045, -.6)], it=3); LID = smooth_line([(-1.88, -.6), (-1.87, .45), (-1.90, .60), (-2.05, .665), (-2.6, .67)], it=2)
def make(h=.012):
    b = Body(F0, (-2.42, -1.04, .06), (2.36, 1.04, 1.36), h); A = np.abs
    b.region("well", lambda x, y, z: well(x, A(y), z)); b.region("mouth", lambda x, y, z: np.maximum(poly(MOUTH, y, z, .035), 1.5 - x)); b.region("duct", lambda x, y, z: np.maximum(poly(DUCT, A(y), z, .025), 1.5 - x), ["paint"]); b.region("vent", lambda x, y, z: np.maximum(poly(VENT, x, z, .010), .75 - A(y)), ["paint"])
    b.region("under", lambda x, y, z: np.maximum(z - .150, A(y) - .86), ["paint"])
    b.region("diffuser", lambda x, y, z: np.maximum(np.maximum(A(y) - .80 + .35 * np.maximum(.38 - z, 0), z - .385 - .03 * np.cos(np.clip(y, -.8, .8) * 3.9)), x + 1.86), ["paint", "under"])
    b.region("shield", shield, ["paint"]); b.region("back", back, ["paint"]); b.region("dlo", dlo, ["paint"])
    b.region("frame", lambda x, y, z: np.minimum.reduce([dlo(x, y, z) - .014, shield(x, y, z) - .016, back(x, y, z) - .018]), ["paint"])
    b.region("bpil", lambda x, y, z: np.maximum(A(x + .735 - .10 * (z - .95)) - .030, dlo(x, y, z)), ["dlo"])
    b.region("hl", hl, ["paint"]); b.region("tl", tl, ["paint"]); b.region("lampseal", lambda x, y, z: np.minimum(hl(x, y, z), tl(x, y, z)) - .006, ["paint"])
    b.region("skirt", lambda x, y, z: np.maximum(z - .215, A(x) - .93), ["paint"])
    b.gap(lambda x, y, z: sline(DOOR, x, z), lambda x, y, z: np.maximum(onside(x, y, z) + .15, A(x) - .9))
    b.gap(lambda x, y, z: sline(HOOD, x, A(y)), lambda x, y, z: np.maximum(.56 - z, .45 - x)); b.gap(lambda x, y, z: sline(LID, x, A(y)), lambda x, y, z: np.maximum(.905 - z, x + 1.7)); b.gap(lambda x, y, z: z - .905, lambda x, y, z: np.maximum(x + 2.0, A(y) - .668))
    b.gap(lambda x, y, z: x - 1.86 + .25 * (z - .5), lambda x, y, z: np.maximum(.72 - A(y), z - .60)); b.gap(lambda x, y, z: x + 1.80 + .06 * (z - .5), lambda x, y, z: np.maximum(.72 - A(y), z - .745)); b.gap(lambda x, y, z: np.hypot(x + 1.02, z - .835) - .062, lambda x, y, z: np.maximum(.6 - y, A(x + 1.02) - .1), .0035)
    return b
