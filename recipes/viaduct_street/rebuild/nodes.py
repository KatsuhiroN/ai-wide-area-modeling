"""Node helper and generic procedural materials (from the wooden-school recipe). No photograph is used."""
import bpy
class NT:
    def __init__(s, tree): s.t = tree; s.x = 0
    def n(s, kind, **k):
        d = s.t.nodes.new("ShaderNode" + kind); s.x += 40; d.location = (s.x, -(s.x * 7) % 900)
        for a, v in k.items(): setattr(d, a, v)
        return d
    def put(s, sock, v):
        if v is None: return
        if hasattr(v, "is_output") or isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        elif isinstance(v, (tuple, list)) and sock.type == "RGBA" and len(v) == 3: sock.default_value = (*v, 1)
        else: sock.default_value = v
    def m(s, op, a, b=None, c=None, clamp=False):
        d = s.n("Math", operation=op, use_clamp=clamp); s.put(d.inputs[0], a); s.put(d.inputs[1], b); s.put(d.inputs[2], c); return d.outputs[0]
    def mul(s, a, b): return s.m("MULTIPLY", a, b)
    def add(s, a, b): return s.m("ADD", a, b)
    def sub(s, a, b): return s.m("SUBTRACT", a, b)
    def step(s, x, lo, hi, a=0.0, b=1.0):
        d = s.n("MapRange", interpolation_type="SMOOTHSTEP"); s.put(d.inputs[0], x); s.put(d.inputs[1], lo); s.put(d.inputs[2], hi); s.put(d.inputs[3], a); s.put(d.inputs[4], b); return d.outputs[0]
    def mix(s, f, a, b, mode="MIX"):
        d = s.n("Mix", data_type="RGBA", blend_type=mode); s.put(d.inputs[0], f); s.put(d.inputs[6], a); s.put(d.inputs[7], b); return d.outputs[2]
    def comb(s, x, y, z=0.0): d = s.n("CombineXYZ"); s.put(d.inputs[0], x); s.put(d.inputs[1], y); s.put(d.inputs[2], z); return d.outputs[0]
    def sep(s, v): d = s.n("SeparateXYZ"); s.put(d.inputs[0], v); return d.outputs
    def noise(s, vec, scale=1.0, detail=4.0, rough=0.5, dist=0.0, col=False):
        d = s.n("TexNoise"); s.put(d.inputs["Vector"], vec); s.put(d.inputs["Scale"], scale); s.put(d.inputs["Detail"], detail); s.put(d.inputs["Roughness"], rough); s.put(d.inputs["Distortion"], dist); return d.outputs["Color" if col else "Factor" if "Factor" in d.outputs else "Fac"]
    def vor(s, vec, scale, feature="F1", out="Distance"): d = s.n("TexVoronoi", feature=feature); s.put(d.inputs["Vector"], vec); s.put(d.inputs["Scale"], scale); return d.outputs[out]
    def attr(s, name, out="Vector"): d = s.n("Attribute", attribute_name=name); return d.outputs[out]
    def uv(s): return s.n("UVMap", uv_map="uv").outputs[0]
    def pos(s): return s.n("NewGeometry").outputs["Position"]
    def bright(s, c, f): return s.mix(1.0, c, s.comb(f, f, f), "MULTIPLY")
    def vadd(s, a, b): d = s.n("VectorMath", operation="ADD"); s.put(d.inputs[0], a); s.put(d.inputs[1], b); return d.outputs[0]
    def vscale(s, a, k): d = s.n("VectorMath", operation="SCALE"); s.put(d.inputs[0], a); s.put(d.inputs["Scale"], k); return d.outputs[0]
    def bump(s, h, strength=0.3, dist=0.002, normal=None): d = s.n("Bump"); s.put(d.inputs["Height"], h); s.put(d.inputs["Strength"], strength); s.put(d.inputs["Distance"], dist); s.put(d.inputs["Normal"], normal) if normal else None; return d.outputs[0]
    def bsdf(s, col, rough=0.7, normal=None, spec=0.35, **k):
        d = s.n("BsdfPrincipled"); s.put(d.inputs["Base Color"], col); s.put(d.inputs["Roughness"], rough); s.put(d.inputs["Specular IOR Level"], spec)
        if normal: s.put(d.inputs["Normal"], normal)
        for a, v in k.items(): s.put(d.inputs[a.replace("_", " ")], v)
        return d.outputs[0]
    def ao(s, dist=0.15, samples=3): d = s.n("AmbientOcclusion", samples=samples); s.put(d.inputs["Distance"], dist); return d.outputs["AO"]
    def out(s, sh): d = s.n("OutputMaterial"); s.put(d.inputs[0], sh); return d
def group(name, ins):
    g = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for n, t, v in ins:
        k = g.interface.new_socket(n, in_out="INPUT", socket_type="NodeSocket" + t)
        try: k.default_value = (*v, 1) if t == "Color" else v
        except Exception: pass
    g.interface.new_socket("BSDF", in_out="OUTPUT", socket_type="NodeSocketShader"); t = NT(g); gi = t.n if False else g.nodes.new("NodeGroupInput"); go = g.nodes.new("NodeGroupOutput"); return g, t, gi.outputs, go

def wood_group():
    g, t, I, go = group("Wood", [("ColA", "Color", (.36, .24, .15)), ("ColB", "Color", (.20, .12, .07)), ("Grey", "Color", (.32, .30, .27)), ("GreyAmt", "Float", 0.0), ("Paint", "Color", (.5, .4, .4)), ("PaintAmt", "Float", 0.0), ("Dirt", "Float", 0.4), ("Damp", "Float", 0.0), ("Moss", "Float", 0.0), ("Rough", "Float", 0.7), ("Grain", "Float", 1.0), ("Var", "Float", 0.35), ("Mould", "Float", 0.0), ("UseZ", "Float", 0.0), ("PZ0", "Float", -.4), ("PZ1", "Float", 1.9), ("Amp", "Float", 0.4), ("Low", "Float", 0.0), ("Dust", "Float", 0.0), ("DustCol", "Color", (.215, .190, .155))])
    uv = t.sep(t.uv()); u, v = uv[0], uv[1]; rnd = t.attr("rnd"); R = t.sep(rnd); off = t.vscale(rnd, 37.0); sp = t.sep(t.attr("sp"))
    vv = lambda a, b: t.vadd(t.comb(t.mul(u, a), t.mul(v, b), 0.0), off)
    lo = t.noise(vv(0.55, 3.2), 1.0, 2.0, 0.5); kn = t.vor(vv(0.9, 5.0), 1.0); knot = t.step(kn, 0.13, 0.03)
    ring = t.add(t.mul(t.mul(v, I["Grain"]), 300.0), t.add(t.mul(lo, 44.0), t.mul(t.step(kn, 0.45, 0.0), 6.0))); rs = t.m("SINE", ring); rs = t.add(t.mul(rs, 0.5), 0.5); rs = t.m("POWER", rs, 1.6); wide = t.noise(vv(0.22, 21.0), 1.0, 3.0, 0.55, .3); cat = t.step(t.noise(vv(.35, 4.0), 1.0, 2.0, .5), .46, .62)
    fib = t.noise(vv(3.0, 210.0), 1.0, 3.0, 0.6); fib2 = t.noise(vv(0.8, 34.0), 1.0, 4.0, 0.6); g0 = t.add(t.mul(t.mul(t.sub(rs, .4), cat), .55), t.add(t.mul(t.sub(fib, .5), 1.0), t.add(t.mul(t.sub(fib2, .5), 1.1), t.mul(t.sub(wide, .5), 1.5)))); g1 = t.m("MINIMUM", t.m("MAXIMUM", t.add(.5, t.mul(g0, t.mul(I["Amp"], 1.5))), 0.0), 1.0); ck = t.noise(vv(1.1, 95.0), 1.0, 3.0, 0.55, 0.3); crack = t.mul(t.step(ck, 0.60, 0.68), t.step(t.noise(vv(1.6, 9.0), 1.0, 3.0, 0.6), 0.42, 0.62))
    c = t.mix(g1, I["ColA"], I["ColB"]); c = t.mix(t.mul(knot, 0.8), c, t.bright(I["ColB"], 0.45)); tone = t.add(1.0, t.mul(t.sub(R[0], 0.5), I["Var"])); c = t.bright(c, tone); c = t.mix(t.mul(R[1], t.mul(I["Var"], 0.8)), c, t.bright(I["ColB"], 1.25))
    P = t.pos(); Pz = t.sep(P)[2]; big = t.noise(P, 0.9, 4.0, 0.6); mid = t.noise(t.vadd(P, off), 4.5, 5.0, 0.62)
    gm = t.mul(I["GreyAmt"], t.step(t.add(t.mul(mid, 0.7), t.mul(fib2, 0.5)), 0.30, 0.72, 0.45, 1.25)); c = t.mix(t.m("MINIMUM", gm, 1.0), c, t.bright(I["Grey"], t.add(1.0, t.mul(g0, t.mul(I["Amp"], 1.35))))); lw = t.mul(I["Low"], t.step(t.add(Pz, t.add(t.mul(t.sub(mid, .5), .9), t.mul(t.sub(R[2], .5), .5))), 1.05, -.05)); c = t.mix(lw, c, t.bright(I["Grey"], t.add(.62, t.add(t.mul(mid, .5), t.mul(g0, .25))))); sc = t.mul(t.step(t.noise(t.vadd(t.comb(t.mul(u, 9.0), t.mul(v, 26.0), 0.0), off), 1.0, 5.0, .72, 1.5), .62, .70), t.mul(I["Low"], .35)); c = t.mix(sc, c, t.bright(c, 1.7))
    pn = t.add(t.mul(t.noise(vv(3.6, 62.0), 1.0, 5.0, 0.68), 0.66), t.mul(mid, 0.55)); PA = t.mul(I["PaintAmt"], t.add(t.sub(1.0, I["UseZ"]), t.mul(I["UseZ"], t.step(t.add(Pz, t.add(t.mul(t.sub(big, .5), 1.6), t.mul(t.sub(R[2], .5), .9))), I["PZ0"], I["PZ1"])))); th = t.sub(1.12, t.mul(PA, 1.05)); pm = t.mul(t.step(pn, th, t.add(th, 0.12)), t.step(PA, 0.0, 0.02)); pc = t.bright(I["Paint"], t.add(t.mul(tone, 0.5), t.add(0.32, t.mul(mid, 0.36)))); c = t.mix(pm, c, pc)
    dm = t.mul(I["Damp"], t.mul(t.step(Pz, 0.75, -0.55), t.step(big, 0.25, 0.7))); c = t.mix(dm, c, t.mix(0.55, t.bright(c, 0.42), (.045, .055, .03)))
    mo = t.mul(I["Mould"], t.step(t.add(t.mul(big, 0.7), t.mul(mid, 0.45)), 0.50, 0.78)); c = t.mix(mo, c, (.030, .027, .022))
    ms = t.mul(I["Moss"], t.step(t.add(t.mul(mid, 0.6), t.mul(big, 0.6)), 0.52, 0.78)); c = t.mix(ms, c, (.085, .115, .035))
    c = t.mix(t.mul(crack, t.mul(I["Amp"], t.add(.35, t.mul(I["GreyAmt"], .75)))), c, t.bright(c, 0.22)); ao = t.ao(0.045, 2); d1 = t.mul(I["Dirt"], t.add(t.mul(t.step(ao, 0.75, 0.25), 0.60), t.mul(t.step(t.add(t.mul(big, .5), t.mul(mid, .5)), 0.40, 0.72), 0.55))); c = t.mix(t.m("MINIMUM", d1, 0.85), c, t.mix(0.65, t.bright(c, 0.30), (.050, .040, .030)))
    up = t.step(t.sep(t.n("NewGeometry").outputs["Normal"])[2], .55, .95); du = t.mul(t.mul(I["Dust"], up), t.step(t.add(t.mul(big, .55), t.add(t.mul(mid, .45), t.mul(t.noise(P, 38.0, 4.0, .7), .25))), .44, .74)); c = t.mix(du, c, t.bright(I["DustCol"], t.add(.55, t.mul(t.noise(P, 21.0, 5.0, .72), .9))))
    c = t.mix(t.mul(sp[0], 0.5), c, t.bright(c, 0.45)); h = t.add(t.mul(I["Amp"], t.add(t.mul(g1, -0.7), t.mul(crack, -1.4))), t.add(t.mul(pm, 0.35), t.mul(knot, 0.3))); nb = t.bump(h, 0.55, 0.0026)
    rg = t.add(I["Rough"], t.mul(t.sub(fib2, 0.5), 0.25)); t.t.links.new(t.bsdf(c, rg, nb, 0.3), go.inputs[0]); return g

def plaster_group():
    g, t, I, go = group("Plaster", [("Col", "Color", (.62, .58, .50)), ("Stain", "Color", (.30, .24, .16)), ("StainAmt", "Float", 0.4), ("Mould", "Float", 0.0), ("MouldCol", "Color", (.05, .055, .04)), ("Rough", "Float", 0.9), ("Bump", "Float", 0.3), ("Crack", "Float", 0.2), ("Straw", "Float", 0.0)])
    P = t.pos(); s = t.sep(P); big = t.noise(P, 0.75, 5.0, 0.6); mid = t.noise(P, 3.6, 6.0, 0.62); fine = t.noise(P, 60.0, 4.0, 0.65)
    drip = t.noise(t.comb(t.mul(s[0], 5.0), t.mul(s[1], 5.0), t.mul(s[2], 0.55)), 1.0, 4.0, 0.6); st = t.mul(I["StainAmt"], t.step(t.add(t.mul(big, 0.55), t.add(t.mul(drip, 0.30), t.mul(mid, 0.2))), 0.46, 0.74)); c = t.bright(I["Col"], t.add(0.86, t.mul(t.add(t.mul(mid, 0.6), t.mul(fine, 0.4)), 0.28)))
    c = t.mix(st, c, t.mix(0.5, t.bright(c, 0.55), I["Stain"])); mo = t.mul(I["Mould"], t.step(t.add(t.mul(mid, 0.55), t.add(t.mul(big, 0.4), t.mul(fine, 0.15))), 0.46, 0.68)); c = t.mix(mo, c, I["MouldCol"])
    wv = t.vadd(P, t.vscale(t.noise(P, 2.5, 3.0, 0.5, col=True), 0.35)); ck = t.step(t.vor(wv, 1.3, "DISTANCE_TO_EDGE"), 0.006, 0.001); ck = t.mul(ck, t.mul(I["Crack"], t.step(big, 0.48, 0.62))); c = t.mix(ck, c, t.bright(c, 0.3))
    sw = t.step(t.noise(t.comb(t.mul(s[0], 60.0), t.mul(s[1], 60.0), t.mul(s[2], 14.0)), 1.0, 2.0, 0.5, 2.0), 0.62, 0.70); c = t.mix(t.mul(I["Straw"], sw), c, (.42, .33, .19))
    ao = t.ao(0.18, 2); c = t.mix(t.step(ao, 0.9, 0.3, 0.0, 0.55), c, t.mix(0.6, t.bright(c, 0.35), (.06, .05, .035))); h = t.add(t.mul(fine, 0.35), t.add(t.mul(mid, 0.8), t.mul(ck, -1.0))); t.t.links.new(t.bsdf(c, I["Rough"], t.bump(h, I["Bump"], 0.004), 0.2), go.inputs[0]); return g
WG = PG = None
def mk(name): m = bpy.data.materials.get(name) or bpy.data.materials.new(name); m.pop('undef', None); m.use_nodes = True; m.node_tree.nodes.clear(); return m, NT(m.node_tree)
def grp(name, g, **k):
    m, t = mk(name); d = m.node_tree.nodes.new("ShaderNodeGroup"); d.node_tree = g
    for a, v in k.items(): d.inputs[a].default_value = (*v, 1) if isinstance(v, tuple) else v
    m.node_tree.links.new(d.outputs[0], t.out(None).inputs[0]); return m
def wood(name, a, b, **k): b = tuple(.45 * p + .55 * q for p, q in zip(a, b)); return grp(name, WG, ColA=a, ColB=b, **k)
def plaster(name, c, **k): return grp(name, PG, Col=c, **k)
def glass(name, tint, haze, rough=0.02, dirt=0.25, dcol=(.30, .27, .20), front=None):
    """thin pane without refraction: mirror-like reflection by the Fresnel term, the rest passes (or is scattered when frosted)"""
    m, t = mk(name); P = t.pos(); n1 = t.noise(P, 2.2, 5.0, 0.62); n2 = t.noise(P, 26.0, 4.0, 0.7); dm = t.mul(dirt, t.step(t.add(t.mul(n1, 0.7), t.mul(n2, 0.4)), 0.38, 0.78)); fr = t.n("Fresnel"); t.put(fr.inputs[0], t.sub(1.5, t.mul(t.n("NewGeometry").outputs["Backfacing"], .83333))); gl = t.n("BsdfAnisotropic"); t.put(gl.inputs["Roughness"], rough); gl.inputs["Color"].default_value = (1, 1, 1, 1); wob = t.bump(t.noise(P, 3.0, 2.0, 0.5), 0.12, 0.01); t.put(gl.inputs["Normal"], wob)
    tr = t.n("BsdfTransparent"); t.put(tr.inputs[0], tint); tl = t.n("BsdfTranslucent"); t.put(tl.inputs[0], tint); df = t.n("BsdfDiffuse"); t.put(df.inputs[0], front or tint); a = t.n("MixShader"); a.inputs[0].default_value = 0.38; t.put(a.inputs[1], tl.outputs[0]); t.put(a.inputs[2], df.outputs[0])
    b = t.n("MixShader"); t.put(b.inputs[0], haze); t.put(b.inputs[1], tr.outputs[0]); t.put(b.inputs[2], a.outputs[0]); d2 = t.n("BsdfDiffuse"); t.put(d2.inputs[0], dcol); e = t.n("MixShader"); t.put(e.inputs[0], dm); t.put(e.inputs[1], b.outputs[0]); t.put(e.inputs[2], d2.outputs[0]); f = t.n("MixShader"); t.put(f.inputs[0], t.mul(fr.outputs[0], 1.15)); t.put(f.inputs[1], e.outputs[0]); t.put(f.inputs[2], gl.outputs[0]); t.out(f.outputs[0]); return m
def foliage(name, a, b, c=None, trans=.35, rough=.55, spec=.25, var=.4, back=None, gold=None):
    """thin leaf: colour varies from piece to piece (random of the instance), from the inside to the outside of the crown (attribute tint) and in space"""
    m, t = mk(name); r = t.n("ObjectInfo").outputs["Random"]; ti = t.n("Attribute", attribute_type="INSTANCER", attribute_name="tint").outputs["Fac"]; P = t.pos(); n = t.noise(P, .55, 3.0, .6); f = t.noise(P, 14.0, 2.0, .5); k = t.add(t.add(t.mul(r, var), t.mul(ti, .40)), t.add(t.mul(t.sub(n, .3), .8 * (1 - var)), t.mul(t.sub(f, .5), .3))); col = t.mix(k, a, b)
    if c: col = t.mix(t.step(t.m("FRACT", t.mul(r, 7.31)), .80, .92), col, c)
    if gold: up = t.sep(t.n("NewGeometry").outputs["Incoming"])[2]; col = t.mix(t.mul(t.step(t.add(ti, t.mul(t.sub(f, .5), .5)), .22, .55), t.mul(t.step(up, -.68, -.40), t.step(t.n("CameraData").outputs["View Distance"], 9.0, 15.0))), col, gold)
    if back: col = t.mix(t.n("NewGeometry").outputs["Backfacing"], col, back)
    p = t.bsdf(col, rough, None, spec); tl = t.n("BsdfTranslucent"); t.put(tl.inputs[0], t.mix(.6, col, t.mix(1.0, col, (1.5, 1.6, .7), "MULTIPLY"))); s = t.n("MixShader"); s.inputs[0].default_value = trans; t.put(s.inputs[1], p); t.put(s.inputs[2], tl.outputs[0]); t.out(s.outputs[0]); return m
def bark(name, a, b, lich=(.34, .36, .30), la=.3, sc=1.0, ring=0.0, moss=.15):
    m, t = mk(name); uv = t.sep(t.uv()); P = t.pos(); g = t.noise(t.comb(t.mul(uv[0], 3.0 * sc), t.mul(uv[1], 26.0 * sc), 0.0), 1.0, 5.0, .65, .4); n = t.noise(P, 6.0, 5.0, .65); f = t.noise(P, 60.0, 3.0, .6); q = t.noise(t.comb(t.mul(uv[0], 26.0), t.mul(uv[1], 3.0), 0.0), 1.0, 3.0, .5); h = t.mix(ring, t.comb(g, g, g), t.comb(q, q, q)); h = t.sep(h)[0]; v_ = t.vor(t.comb(t.mul(uv[0], 95.0), t.mul(uv[1], 14.0), 0.0), 1.0); len_ = t.mul(ring, t.step(v_, .22, .08)); c = t.mix(t.mul(t.step(h, .3, .7), t.sub(1.0, t.mul(ring, .45))), a, b); c = t.mix(t.mul(.8, len_), c, tuple(min(1, x * 1.9) for x in b)); c = t.mix(t.mul(t.mul(.55, ring), t.step(t.noise(P, 3.1, 5.0, .65), .52, .66)), c, tuple(x * .45 for x in a)); c = t.mix(t.mul(la, t.step(t.add(t.mul(n, .8), t.mul(f, .25)), .52, .66)), c, lich); c = t.mix(t.mul(moss, t.step(t.noise(P, 1.3, 4.0, .6), .5, .7)), c, (.07, .09, .03)); t.out(t.bsdf(c, .92, t.bump(t.add(t.mul(h, 1.0), t.mul(f, .2)), .7, .012), .15)); return m
def haze(name, a, b, var=.5, c=None, cs=.05):
    """distant matter: colour by instance and by height noise, optional patches of colour c (fresh leaves, dead bamboo), aerial haze by distance"""
    m, t = mk(name); P = t.pos(); o = t.n("ObjectInfo") if False else None; r = t.attr("rnd_i", "Fac") if False else t.noise(P, .16, 3.0, .6); n = t.noise(P, 1.1, 5.0, .68); col = t.mix(t.step(t.add(t.mul(r, .55), t.mul(n, .55)), .36, .74), a, b)
    if c is not None: col = t.mix(t.step(t.add(t.noise(P, cs, 4.0, .62), t.mul(t.sub(n, .5), .22)), .50, .60), col, t.mix(n, tuple(x * .55 for x in c), c))
    cd = t.n("CameraData").outputs["View Distance"]; col = t.mix(t.step(cd, 40.0, 420.0, 0.0, .42), col, (.36, .39, .37)); t.out(t.bsdf(col, .9, None, .1)); return m
def tile(name, c0, c1, lich=0.35, moss=0.0, ro=.42, sp=.5):
    m, t = mk(name); R = t.sep(t.attr("rnd")); P = t.pos(); uv = t.sep(t.uv()); off = t.vscale(t.attr("rnd"), 31.0); n = t.noise(t.vadd(P, off), 7.0, 6.0, 0.65); n2 = t.noise(P, 1.1, 4.0, 0.6); f = t.noise(P, 90.0, 3.0, 0.6); s = t.noise(t.vadd(t.comb(t.mul(uv[0], 6.0), t.mul(uv[1], 22.0), 0.0), off), 1.0, 5.0, 0.65)
    c = t.mix(t.step(R[0], 0.05, 0.95), c0, c1); c = t.mix(t.step(R[1], 0.88, 0.93), c, tuple(x * 0.62 for x in c0)); c = t.bright(c, t.add(0.72, t.add(t.mul(n, 0.36), t.mul(f, 0.14)))); c = t.mix(t.mul(t.step(s, 0.55, 0.72), 0.62), c, tuple(x * 0.34 for x in c0)); c = t.mix(t.mul(lich, t.step(t.add(t.mul(n, 0.7), t.mul(n2, 0.4)), 0.60, 0.72)), c, (.40, .42, .41))
    c = t.mix(t.mul(.45, t.step(t.noise(t.vadd(P, (3.0, 7.0, 1.0)), .9, 6.0, .68), .56, .68)), c, t.bright((.245, .165, .150), t.add(.55, n)))  # uneven burn: pinkish-brown tiles
    c = t.mix(t.mul(moss, t.step(t.add(t.mul(n2, 0.8), t.mul(n, 0.3)), 0.50, 0.68)), c, (.075, .095, .03)); ao = t.ao(0.08, 3); c = t.mix(t.step(ao, 0.88, 0.25, 0.0, 0.8), c, (.018, .018, .018)); t.out(t.bsdf(c, t.add(ro, t.mul(n, 0.3)), t.bump(t.add(t.mul(n, 0.5), t.mul(f, 0.4)), 0.25, 0.003), sp)); return m
def tin(name, col, rust=(.17, .055, .025), ra=0.5, dark=(.06, .025, .02)):
    m, t = mk(name); P = t.pos(); n = t.noise(P, 5.0, 6.0, 0.68); b = t.noise(P, 1.3, 4.0, 0.6); f = t.noise(P, 60.0, 3.0, 0.6); c = t.bright(col, t.add(0.6, t.add(t.mul(b, 0.5), t.mul(n, .35)))); c = t.mix(t.mul(.35, t.step(t.noise(t.vadd(P, (5.0, 1.0, 2.0)), 9.0, 6.0, .7), .60, .70)), c, t.mix(.5, c, (.42, .40, .37))); r = t.mul(ra, t.step(t.add(t.mul(n, 0.75), t.mul(b, 0.35)), 0.46, 0.62)); c = t.mix(r, c, t.mix(f, rust, dark)); t.out(t.bsdf(c, t.add(0.45, t.mul(r, 0.4)), t.bump(t.add(n, t.mul(f, .4)), 0.2, 0.002), 0.4)); return m
def simple(name, c, rough=0.8, var=0.25, scale=6.0, bump=0.2, per=0.0, metal=0.0, spec=0.3):
    m, t = mk(name); P = t.pos(); n = t.noise(P, scale, 5.0, 0.62); f = t.noise(P, scale * 14, 3.0, 0.6); k = t.add(1 - var, t.mul(t.add(t.mul(n, 0.7), t.mul(f, 0.3)), 2 * var))
    if per: k = t.mul(k, t.add(1 - per / 2, t.mul(t.sep(t.attr("rnd"))[0], per)))
    t.out(t.bsdf(t.bright(c, k), rough, t.bump(t.add(n, f), bump, 0.003), spec, Metallic=metal)); return m
def concrete(name, c, moss=0.4, stain=0.5):
    m, t = mk(name); P = t.pos(); n = t.noise(P, 3.0, 6.0, 0.65); b = t.noise(P, 0.8, 4.0, 0.6); f = t.noise(P, 80.0, 3.0, 0.7); z = t.sep(P)[2]; c1 = t.bright(c, t.add(0.68, t.add(t.mul(n, 0.4), t.mul(f, 0.22)))); c1 = t.mix(t.mul(stain, t.step(b, 0.45, 0.7)), c1, t.bright(c1, 0.45)); c1 = t.mix(t.mul(moss, t.step(t.add(t.mul(n, 0.6), t.mul(b, 0.5)), 0.50, 0.72)), c1, (.07, .085, .035)); t.out(t.bsdf(c1, 0.9, t.bump(t.add(t.mul(n, 0.6), t.mul(f, 0.5)), 0.35, 0.004), 0.2)); return m

def calibrate(p=None):
    """colour gains per material from tools/matcal.py (mean colour in the photos against the render), no image data"""
    import json, os
    p = p or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "matgain.json")
    if not os.path.exists(p): raise FileNotFoundError(p)
    k_ = 0
    for n, g in json.load(open(p)).items():
        m = bpy.data.materials.get(n)
        if not m or m.get("gain"): continue
        m["gain"] = g; k_ += 1
        nt = m.node_tree; G = [q for q in nt.nodes if q.type == "GROUP"]
        if G:
            for q in G[0].inputs:
                if q.type != "RGBA" or q.name in ("MouldCol",): continue
                if q.is_linked: a = q.links[0].from_socket; x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1; nt.links.new(a, x.inputs[6]); x.inputs[7].default_value = (*g, 1); nt.links.new(x.outputs[2], q)
                else: q.default_value = (*[min(.9, c * k) for c, k in zip(q.default_value[:3], g)], 1)
        else:
            for b in [q for q in nt.nodes if q.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_TRANSLUCENT")]:
                q = b.inputs[0]
                if q.is_linked: a = q.links[0].from_socket; x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1; nt.links.new(a, x.inputs[6]); x.inputs[7].default_value = (*g, 1); nt.links.new(x.outputs[2], q)
                else: q.default_value = (*[min(.9, c * k) for c, k in zip(q.default_value[:3], g)], 1)
    return k_
