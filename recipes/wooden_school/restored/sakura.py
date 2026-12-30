"""Cherry tree in full bloom (Somei-yoshino): low fork into thick limbs, broad crown, flowers in umbels on spurs, hardly a leaf.  Fallen petals: lib("petal") + plants.scatter"""
import bpy, numpy as np, env
from env import *
import mats
from mats import mk
import plants as PL
from plants import M, leaf, stem, basis, Z
def sakura_twig(L=.30, n=8, spur=.6):
    """Somei-yoshino in full bloom: umbels of three to five pale flowers on spurs, hardly any leaves; flower = five notched petals"""
    m = M(); P = lambda s: np.array([L * s, .02 * np.sin(5 * s), .05 * L * np.sin(3 * s)]); stem(m, [P(s) for s in np.linspace(0, 1, 4)], .0035, .0012)
    for i in range(n):
        o = P(.10 + .90 * (i + .5) / n); ax = unit(RNG.normal(0, 1, 3)); 
        for j in range(int(RNG.integers(3, 6))):
            d = unit(ax * .7 + RNG.normal(0, .55, 3) - Z * .35); c = o + d * rr(.022, .036); f = unit(d + RNG.normal(0, .3, 3)); b, u, v = basis(f); r = rr(.0145, .0185); a0 = rr(0, 6.28)
            for q in range(5):
                a = a0 + q * 1.2566; e = u * np.cos(a) + v * np.sin(a); t = -u * np.sin(a) + v * np.cos(a); m.add([c, c + e * r * .62 + t * r * .46 + f * r * .20, c + e * r + t * r * .16 + f * r * .26, c + e * r * .99 - t * r * .16 + f * r * .26, c + e * r * .62 - t * r * .46 + f * r * .20], [(0, 1, 2, 3, 4)], 0)
            m.add([c - f * .008 + u * .0022, c - f * .008 - u * .0022, c + f * .004 - u * .0016, c + f * .004 + u * .0016], [(0, 1, 2, 3)], 2)
    if RNG.random() < .35: leaf(m, P(1.0), [1, rr(-.3, .3), .5], .035, .013, k=3)
    return m
def petal(): m = M(); m.add([(-.007, 0, .001), (-.002, .0055, .002), (.006, .0035, .0005), (.0068, 0, 0), (.006, -.0035, .0005), (-.002, -.0055, .002)], [(0, 1, 2, 3, 4, 5)], 0); return m
def sakura(i, x, y, z, h, r, n=900):
    """broad crown on a short trunk forking low"""
    a = rr(0, 6.28); lean = np.array([np.cos(a), np.sin(a), 0]) * rr(.15, .45); f = h * rr(.20, .26); base = np.array([x, y, z - .08]); fork = base + [lean[0] * .5, lean[1] * .5, f]; T = []; a0 = rr(0, 6.28); nl = 4                                             # low fork into thick limbs; the first one goes on from the trunk
    for q in range(nl):
        aa = a0 + q * 6.283 / nl + rr(-.35, .35); o = np.array([np.cos(aa), np.sin(aa), 0]); L = r * rr(.50, .72); up = h * rr(.26, .38); limb = [fork + o * L * .22 + [0, 0, up * .30], fork + o * L * .58 + [0, 0, up * .68], fork + o * L + [0, 0, up]]; T.append(np.array(([base, base * .5 + fork * .5 + RNG.normal(0, .03, 3)] if q == 0 else []) + [fork - (0 if q == 0 else np.array([0, 0, .06 * q]))] + limb))
    c = [x + lean[0] * 1.6, y + lean[1] * 1.6, z + h * .60]; att = PL.crown(c, [r, r, h * .42], n, blobs=13, br=.42, shell=.35, zmin=z + h * .27, zs=1.0)
    return PL.tree("sakura_%d" % i, "Cherry trees", T, att, .031 * h, "n_barkc", "tw_sakura", per=3, scl=(.85, 1.25), flat=.35, spread=.75, up=.12, back=2, flare=1.35, rtip=.0035, expo=2.35, bend=.45, seg=.26)
def parts():
    """materials and twigs, once per file"""
    m, t = mk("n_sakura"); a = t.n("Attribute", attribute_name="tint", attribute_type="INSTANCER"); r = t.sep(t.attr("rnd"))[1]; c = t.mix(a.outputs["Fac"], (.80, .60, .66), (.90, .80, .84)); c = t.mix(t.m("MULTIPLY", r, .5), c, (.78, .52, .60)); T_ = t.n("BsdfTranslucent"); t.put(T_.inputs[0], c); D = t.n("BsdfDiffuse"); t.put(D.inputs[0], c); s = t.n("MixShader"); s.inputs[0].default_value = .45; t.put(s.inputs[1], T_.outputs[0]); t.put(s.inputs[2], D.outputs[0]); t.out(s.outputs[0])
    mats.simple("n_calyx", (.26, .09, .09), .7, .1, bump=0); mats.simple("n_barkc", (.095, .070, .060), .85, .35, 14.0, .5)
    if not bpy.data.materials.get("leaf_fresh"): mats.simple("leaf_fresh", (.16, .22, .05), .6, .2)
    if not bpy.data.materials.get("n_twig"): mats.simple("n_twig", (.08, .05, .04), .8, .2)
    PL.lib("tw_sakura", [sakura_twig] * 8, ["n_sakura", "n_twig", "n_calyx", "leaf_fresh"]); PL.lib("petal", [petal] * 3, ["n_sakura"])
