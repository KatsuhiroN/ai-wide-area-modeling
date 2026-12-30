"""Skin, eye, hair and cloth materials (all procedural)"""
import bpy, mats
from mats import NT, mk
def bsdf(t, col, rough=.6, **k):
    b = t.n("ShaderNodeBsdfPrincipled") if False else t.n("BsdfPrincipled"); t.put(b.inputs["Base Color"], col); t.put(b.inputs["Roughness"], rough); [t.put(b.inputs[a], v) for a, v in k.items()]; t.out(b.outputs[0]); return b
def skin(n, base, cheek, lip):
    m, t = mk(n); a = t.sep(t.attr("sk")); nz = t.noise(None, 9.0, 3) if False else None; c = t.mix(a[1], base, cheek); c = t.mix(a[0], c, lip); c = t.mix(t.m("MULTIPLY", a[2], .55), c, (.10, .075, .065)); b = bsdf(t, c, .48); b.inputs["Subsurface Weight"].default_value = .16; b.inputs["Subsurface Radius"].default_value = (1.0, .32, .16); b.inputs["Subsurface Scale"].default_value = .010; b.inputs["Specular IOR Level"].default_value = .35
def eye(n="p_eye"):
    """uv: u = angle from the axis of the eye (degrees), v = around"""
    m, t = mk(n); u = t.uv(); s = t.sep(u); r = s[0]; R = t.n("ValToRGB"); t.put(R.inputs[0], t.m("DIVIDE", r, 90.0)); e = R.color_ramp; e.elements[0].color = (.004, .003, .003, 1); e.elements[0].position = .0; e.elements[1].position = 1; e.elements[1].color = (.52, .42, .38, 1)
    for p, c in ((.125, (.004, .003, .003)), (.14, (.045, .020, .010)), (.27, (.060, .028, .014)), (.315, (.012, .007, .005)), (.345, (.55, .50, .47)), (.55, (.60, .54, .50))): q = e.elements.new(p); q.color = (*c, 1)
    b = bsdf(t, R.outputs[0], .25); b.inputs["Coat Weight"].default_value = 1.0; b.inputs["Coat Roughness"].default_value = .03
def simple(n, col, rough=.6, metal=0.0, spec=.4, sss=0): m, t = mk(n); b = bsdf(t, col, rough); b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec; return m
def hair(n, col=(.010, .008, .007), rough=.32):
    m, t = mk(n); b = t.n("BsdfHairPrincipled"); b.parametrization = "COLOR"; t.put(b.inputs["Color"], col); b.inputs["Roughness"].default_value = rough; b.inputs["Radial Roughness"].default_value = .55; b.inputs["Coat"].default_value = 0.0; b.inputs["IOR"].default_value = 1.42; r = b.inputs.get("Random Roughness"); r and setattr(r, "default_value", .2); t.out(b.outputs[0])
def cloth(n, base, pat=None, c2=(.6, .6, .55), scale=1.0, rough=.88, sheen=.12, weave=420.0):
    """pat: function of the garment uv (metres) -> 0..1 mask of the second colour"""
    m, t = mk(n); u = t.uv(); s = t.sep(u); x, y = s[0], s[1]; M = t.m
    frac = lambda v, p: M("FRACT", M("DIVIDE", v, p)); band = lambda v, p, w, o=0.0: M("LESS_THAN", M("ABSOLUTE", M("SUBTRACT", frac(M("ADD", v, o + 50 * p), p), .5)), w * .5)
    k = 0.0
    if pat == "kasuri":                                                     # small crosses and dashes, resist-dyed
        p = .042 * scale; row = M("FLOOR", M("DIVIDE", M("ADD", y, 50 * p), p)); xo = M("ADD", x, M("MULTIPLY", M("MODULO", row, 2.0), p * .5)); a = M("MULTIPLY", band(xo, p, .36), band(y, p, .11)); b = M("MULTIPLY", band(xo, p, .11), band(y, p, .36)); k = M("MAXIMUM", a, b)
    elif pat == "dots": p = .030 * scale; row = M("FLOOR", M("DIVIDE", M("ADD", y, 50 * p), p)); xo = M("ADD", x, M("MULTIPLY", M("MODULO", row, 2.0), p * .5)); fx, fy = M("SUBTRACT", frac(M("ADD", xo, 50 * p), p), .5), M("SUBTRACT", frac(M("ADD", y, 50 * p), p), .5); k = M("LESS_THAN", M("SQRT", M("ADD", M("MULTIPLY", fx, fx), M("MULTIPLY", fy, fy))), .20)
    elif pat == "stripe": k = M("MAXIMUM", band(x, .024 * scale, .22), M("MULTIPLY", band(x, .024 * scale, .10, .010), .7))
    elif pat == "check": k = M("MULTIPLY", M("ADD", band(x, .036 * scale, .42), band(y, .036 * scale, .42)), .5)
    elif pat == "arrow":                                                    # arrow feathers (yagasuri)
        p, q = .050 * scale, .092 * scale; col = M("FLOOR", M("DIVIDE", M("ADD", x, 50 * p), p)); fx = M("ABSOLUTE", M("SUBTRACT", frac(M("ADD", x, 50 * p), p), .5)); s2 = M("SUBTRACT", M("MULTIPLY", M("MODULO", col, 2.0), 2.0), 1.0); v = M("ADD", M("ADD", y, 50 * q), M("MULTIPLY", M("MULTIPLY", fx, p * 1.0), s2)); k = M("MULTIPLY", M("LESS_THAN", frac(v, q), .5), M("GREATER_THAN", M("ABSOLUTE", M("SUBTRACT", fx, .0)), .035)); 
    elif pat == "flower":
        p = .058 * scale; row = M("FLOOR", M("DIVIDE", M("ADD", y, 50 * p), p)); xo = M("ADD", x, M("MULTIPLY", M("MODULO", row, 2.0), p * .5)); fx, fy = M("SUBTRACT", frac(M("ADD", xo, 50 * p), p), .5), M("SUBTRACT", frac(M("ADD", y, 50 * p), p), .5); r = M("SQRT", M("ADD", M("MULTIPLY", fx, fx), M("MULTIPLY", fy, fy))); a = M("ARCTAN2", fy, fx); k = M("LESS_THAN", r, M("ADD", .20, M("MULTIPLY", M("COSINE", M("MULTIPLY", a, 5.0)), .07)))
    nz = t.n("TexNoise"); t.put(nz.inputs["Vector"], u); nz.inputs["Scale"].default_value = 14; nz.inputs["Detail"].default_value = 5; dirt = M("MULTIPLY_ADD", nz.outputs[0], .5, .76); c = t.mix(k, base, c2) if pat else base; mx = t.n("Mix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1; t.put(mx.inputs[6], c); cb = t.n("CombineXYZ"); [t.put(cb.inputs[i], dirt) for i in range(3)]; t.put(mx.inputs[7], cb.outputs[0]); b = bsdf(t, mx.outputs[2], rough); b.inputs["Sheen Weight"].default_value = sheen; b.inputs["Sheen Roughness"].default_value = .4; b.inputs["Specular IOR Level"].default_value = .18
    w = M("MULTIPLY", M("SINE", M("MULTIPLY", x, weave * 6.283)), M("SINE", M("MULTIPLY", y, weave * 6.283))); bp = t.n("Bump"); bp.inputs["Strength"].default_value = .25; bp.inputs["Distance"].default_value = .0006; t.put(bp.inputs["Height"], w); t.put(b.inputs["Normal"], bp.outputs[0]); return m
UNI = [(.012, .013, .018), (.016, .017, .024), (.020, .020, .022), (.026, .025, .024), (.014, .017, .028), (.030, .030, .032)]
KB = [("kasuri", (.014, .019, .034), (.30, .32, .33), .62), ("kasuri", (.018, .022, .033), (.26, .27, .27), .46), ("stripe", (.026, .031, .044), (.105, .115, .135), .8), ("kasuri", (.011, .015, .027), (.34, .34, .33), .85), ("check", (.030, .033, .038), (.085, .090, .095), .62), ("stripe", (.050, .038, .029), (.110, .085, .064), .7)]
KG = [("arrow", (.21, .050, .062), (.46, .39, .36), .50), ("flower", (.26, .085, .075), (.48, .38, .30), .62), ("check", (.24, .125, .065), (.37, .25, .15), .8), ("dots", (.095, .042, .080), (.40, .34, .36), .60), ("flower", (.040, .053, .098), (.42, .33, .33), .58), ("stripe", (.25, .15, .14), (.38, .28, .24), .8)]
OBI = [(.055, .060, .075), (.10, .075, .045), (.12, .12, .125), (.060, .030, .022), (.17, .15, .11), (.05, .065, .055)]; OBG = [(.52, .13, .12), (.55, .33, .08), (.12, .24, .20), (.50, .20, .26), (.40, .08, .07), (.20, .24, .42)]
def build():
    for i, (b, c, l) in enumerate((((.50, .285, .185), (.52, .215, .150), (.40, .135, .110)), ((.44, .240, .150), (.46, .185, .125), (.35, .120, .095)), ((.55, .325, .220), (.57, .240, .175), (.43, .150, .125)))): skin("p_skin%d" % i, b, c, l)
    eye(); hair("p_hair", (.0045, .0036, .0032), .42); hair("p_hair1", (.0070, .0050, .0040), .40); simple("p_lash", (.012, .009, .008), .6); simple("p_teeth", (.55, .52, .45), .25); simple("p_mouth", (.16, .035, .030), .5); simple("p_brass", (.55, .36, .10), .28, 1.0); simple("p_white", (.68, .67, .63), .85); simple("p_wire", (.05, .045, .04), .35, .8); simple("p_shoe", (.018, .014, .012), .3); simple("p_belt", (.05, .028, .016), .45); simple("p_navy", (.018, .024, .055), .85); simple("p_scarf", (.30, .030, .030), .55); simple("p_straw", (.46, .36, .19), .85); simple("p_tabi", (.62, .60, .55), .9)
    for i, c in enumerate(UNI): cloth("p_uni%d" % i, c, sheen=.05)
    for i, (p, a, b, s) in enumerate(KB): cloth("p_kb%d" % i, a, p, b, s)
    for i, (p, a, b, s) in enumerate(KG): cloth("p_kg%d" % i, a, p, b, s)
    for i in range(6): cloth("p_ob%d" % i, OBI[i]); cloth("p_og%d" % i, OBG[i])
    cloth("p_blouse", (.62, .61, .57), sheen=.03); [cloth("p_skirt%d" % i, c) for i, c in enumerate(((.020, .026, .050), (.055, .030, .028), (.035, .035, .040)))]; cloth("p_suit", (.030, .031, .036), sheen=.04); cloth("p_haori", (.12, .06, .14), "arrow", (.50, .42, .50), 1.0); cloth("p_hakama", (.085, .022, .050))
