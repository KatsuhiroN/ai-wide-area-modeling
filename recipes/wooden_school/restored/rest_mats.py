"""Materials of the school in its first years: planed cedar and pine a few seasons old, lime plaster, clean tiles.  All procedural.
Every name here starts with n_; NAMES maps the names used by the measured wall data to them."""
import bpy, mats
from mats import NT, mk
def W(name, a, b, **k):
    d = dict(Dirt=.10, Var=.30, Amp=.34, Rough=.52, Mould=0.0, Moss=0.0, Damp=0.0, GreyAmt=0.0); d.update(k); return mats.wood(name, a, b, **d)
def P(name, c, **k):
    d = dict(StainAmt=.05, Crack=0.0, Mould=0.0, Bump=.16, Rough=.9); d.update(k); return mats.plaster(name, c, **d)
def polished(name, a, b, gloss=.30):
    """floor boards rubbed with rice bran: darker along the walked lines, soft gloss that breaks up from board to board"""
    m = W(name, a, b, Rough=.42, Var=.42, Dirt=.12, Amp=.30); nt = m.node_tree; t = NT(nt); g = [n for n in nt.nodes if n.type == "GROUP"][0]; P_ = t.pos(); n = t.noise(P_, 2.6, 5.0, .6); f = t.noise(P_, 30.0, 3.0, .6); r = t.sep(t.attr("rnd"))[1]
    t.put(g.inputs["Rough"], t.add(t.add(gloss, t.mul(n, .22)), t.add(t.mul(f, .10), t.mul(r, .10)))); return m
def glass():
    """old drawn glass: clear, slightly wavy, a trace of dust at the edges"""
    m, t = mk("n_glass"); P_ = t.pos(); fr = t.n("Fresnel"); t.put(fr.inputs[0], t.sub(1.5, t.mul(t.n("NewGeometry").outputs["Backfacing"], .83333))); w = t.bump(t.noise(P_, 3.2, 2.0, .5), .10, .012); gl = t.n("BsdfAnisotropic"); t.put(gl.inputs["Color"], (.92, .96, .94)); gl.inputs["Roughness"].default_value = .015; t.put(gl.inputs["Normal"], w); t.put(fr.inputs["Normal"], w)
    tr = t.n("BsdfTransparent"); t.put(tr.inputs[0], (.93, .965, .945)); s = t.n("MixShader"); t.put(s.inputs[0], fr.outputs[0]); t.put(s.inputs[1], tr.outputs[0]); t.put(s.inputs[2], gl.outputs[0]); d = t.n("BsdfDiffuse"); t.put(d.inputs[0], (.60, .60, .55)); e = t.n("MixShader"); t.put(e.inputs[0], t.mul(.045, t.step(t.noise(P_, 5.0, 5.0, .65), .45, .75))); t.put(e.inputs[1], s.outputs[0]); t.put(e.inputs[2], d.outputs[0]); t.out(e.outputs[0]); return m
def frost():
    m, t = mk("n_frost"); P_ = t.pos(); a = t.n("BsdfTranslucent"); t.put(a.inputs[0], (.80, .87, .85)); b = t.n("BsdfDiffuse"); t.put(b.inputs[0], (.62, .69, .67)); g = t.n("BsdfAnisotropic"); t.put(g.inputs["Color"], (.8, .85, .83)); g.inputs["Roughness"].default_value = .35; s = t.n("MixShader"); s.inputs[0].default_value = .42; t.put(s.inputs[1], a.outputs[0]); t.put(s.inputs[2], b.outputs[0]); f = t.n("MixShader"); f.inputs[0].default_value = .07; t.put(f.inputs[1], s.outputs[0]); t.put(f.inputs[2], g.outputs[0]); t.out(f.outputs[0]); return m
def tile(name, c0, c1):
    """smoked roof tiles, still silvery"""
    m, t = mk(name); R = t.sep(t.attr("rnd")); P_ = t.pos(); off = t.vscale(t.attr("rnd"), 31.0); n = t.noise(t.vadd(P_, off), 6.0, 5.0, .6); f = t.noise(P_, 80.0, 3.0, .6); c = t.mix(t.step(R[0], .05, .95), c0, c1); c = t.mix(t.step(R[1], .90, .94), c, tuple(.7 * q for q in c0)); c = t.bright(c, t.add(.82, t.add(t.mul(n, .28), t.mul(f, .08)))); ao = t.ao(.08, 3); c = t.mix(t.step(ao, .85, .25, 0.0, .7), c, (.02, .02, .022)); t.out(t.bsdf(c, t.add(.34, t.mul(n, .22)), t.bump(t.add(t.mul(n, .4), t.mul(f, .3)), .15, .002), .5, Metallic=.25)); return m
def chalk(name, c=(.86, .86, .80), lo=.40, hi=.58):
    """chalk stroke: the board shows through the grain"""
    m, t = mk(name); P_ = t.pos(); n = t.add(t.mul(t.noise(P_, 420.0, 3.0, .7), .62), t.mul(t.noise(P_, 90.0, 3.0, .6), .38)); d = t.n("BsdfDiffuse"); t.put(d.inputs[0], c); tr = t.n("BsdfTransparent"); s = t.n("MixShader"); t.put(s.inputs[0], t.step(n, lo, hi, .25, .95)); t.put(s.inputs[1], tr.outputs[0]); t.put(s.inputs[2], d.outputs[0]); t.out(s.outputs[0]); return m
def board_black():
    """lacquered board, wiped many times: grey veil of chalk in broad strokes"""
    m, t = mk("n_blackboard"); P_ = t.pos(); s = t.sep(P_); y = t.add(s[0], s[1]); v = t.noise(t.comb(t.mul(y, 1.3), 0.0, t.mul(s[2], 5.0)), 1.0, 5.0, .62, 1.2); g = t.noise(P_, 150.0, 3.0, .7); k = t.mul(t.step(v, .42, .72), t.add(.45, t.mul(g, .8))); c = t.mix(t.mul(k, .16), (.016, .022, .020), (.42, .43, .40)); t.out(t.bsdf(c, .62, None, .35)); return m
def earth():
    """bare yard earth, swept and trodden; grass where nobody walks (attribute g)"""
    m, t = mk("n_earth"); P_ = t.pos(); big = t.noise(P_, .22, 5.0, .6); mid = t.noise(P_, 1.7, 6.0, .62); fin = t.noise(P_, 22.0, 5.0, .7); gr = t.noise(P_, 150.0, 3.0, .7); vo = t.vor(P_, 60.0); g = t.attr("g", "Fac")
    c = t.mix(t.step(t.add(t.mul(big, .5), t.mul(mid, .5)), .35, .66), (.245, .178, .118), (.355, .272, .190)); c = t.bright(c, t.add(.72, t.add(t.mul(fin, .34), t.mul(gr, .22)))); c = t.mix(t.mul(.35, t.step(vo, .16, .06)), c, (.33, .30, .26))
    gg = t.step(t.add(g, t.mul(t.sub(t.add(t.mul(mid, .6), t.mul(fin, .4)), .5), .9)), .42, .62); c = t.mix(gg, c, t.mix(t.add(t.mul(fin, .6), t.mul(gr, .4)), (.040, .047, .018), (.088, .094, .036))); w = t.attr("w", "Fac"); c = t.mix(w, c, t.mix(t.step(t.add(t.mul(mid, .5), t.mul(fin, .5)), .38, .64), (.012, .010, .006), (.044, .031, .019))); t.out(t.bsdf(c, .95, t.bump(t.add(t.mul(mid, .7), t.add(t.mul(fin, .5), t.mul(gr, .25))), .5, .012), .12)); return m
def furniture():
    W("n_desk", (.300, .180, .100), (.185, .100, .052), Var=.34, Rough=.44, Dirt=.22); W("n_dark", (.150, .080, .046), (.085, .044, .026), Rough=.38, Var=.22); W("n_twig", (.10, .06, .045), (.06, .036, .028)); W("n_geta", (.42, .30, .19), (.32, .22, .13)); W("n_bead", (.30, .15, .07), (.20, .09, .04), Rough=.3)
    S = mats.simple; S("n_ivory", (.72, .69, .60), .25, .06, bump=0); S("n_page", (.74, .70, .58), .85, .08, 30.0, .02); S("n_print", (.16, .15, .13), .9, .5, 260.0, bump=0); S("n_paperold", (.62, .55, .40), .85, .12, 5.0, .03); S("n_dial", (.80, .78, .70), .4, .04, bump=0); S("n_glassd", (.05, .05, .05), .1, .1, bump=0, spec=.6)
    S("n_book1", (.13, .16, .20), .7, .15, 30.0, .1, .4); S("n_book2", (.33, .23, .13), .75, .15, 30.0, .1, .4); S("n_book3", (.27, .09, .06), .7, .15, 30.0, .1, .4); S("n_pencil", (.30, .09, .05), .4, .1); S("n_slate", (.05, .055, .06), .5, .1); S("n_enamel", (.045, .085, .070), .22, .05, bump=0, spec=.5); S("n_enamelw", (.78, .78, .74), .2, .04, bump=0, spec=.5); S("n_celadon", (.30, .40, .36), .18, .10, 8.0, 0, spec=.5)
    S("n_bamboo", (.48, .38, .20), .5, .2); S("n_straw", (.46, .36, .19), .85, .3, 40.0); S("n_rope", (.38, .30, .19), .9, .2, 60.0); S("n_leather", (.05, .035, .028), .45, .2); S("n_zinc", (.42, .44, .45), .42, .25, 8.0, .1, metal=.7); S("n_ash", (.35, .34, .32), .95, .2, 40.0); S("n_chalkstick", (.85, .85, .80), .9, .05); S("n_chalk_redstick", (.70, .28, .26), .9, .05); S("n_stamen", (.62, .48, .20), .7, .1)
    m, t = mk("n_bulb"); e = t.n("Emission"); t.put(e.inputs[0], (1.0, .78, .50)); e.inputs[1].default_value = 1.2; t.out(e.outputs[0])
    m, t = mk("n_petal"); r = t.sep(t.attr("rnd"))[0]; c = t.mix(r, (.86, .68, .72), (.93, .84, .86)); a = t.n("BsdfTranslucent"); t.put(a.inputs[0], c); d = t.n("BsdfDiffuse"); t.put(d.inputs[0], c); s = t.n("MixShader"); s.inputs[0].default_value = .55; t.put(s.inputs[1], a.outputs[0]); t.put(s.inputs[2], d.outputs[0]); t.out(s.outputs[0])
NAMES = {}
def names(new, *old):
    for o in old: NAMES[o] = new
def build():
    W("n_post", (.330, .200, .112), (.215, .120, .064)); W("n_frame", (.345, .212, .120), (.228, .130, .070)); W("n_sash", (.385, .248, .145), (.262, .158, .086), Var=.22); W("n_wains", (.315, .186, .102), (.192, .102, .054), Var=.45); W("n_beam", (.235, .140, .080), (.150, .082, .045), Rough=.62)
    W("n_ceil", (.345, .225, .136), (.232, .138, .078), Var=.42, Rough=.62); W("n_board", (.355, .228, .135), (.240, .144, .080)); polished("n_floor", (.285, .165, .090), (.170, .092, .047)); polished("n_floor_c", (.255, .146, .080), (.150, .080, .041), .24); W("n_stage", (.315, .195, .110), (.205, .118, .062), Rough=.40)
    # outside: boards oiled brown, darker under the eaves than below; the hill side keeps the traces of a black stain -> stained when new
    W("n_ext", (.232, .138, .080), (.140, .078, .043), GreyAmt=.18, Grey=(.30, .245, .19), Var=.42, Rough=.72, Dirt=.22, Low=.12); W("n_extp", (.245, .150, .088), (.155, .088, .049), GreyAmt=.14, Grey=(.30, .245, .19), Var=.30, Rough=.70, Dirt=.18); W("n_black", (.062, .050, .042), (.036, .028, .023), Var=.45, Rough=.66, Dirt=.12, Amp=.30); W("n_blackp", (.070, .056, .046), (.040, .031, .025), Var=.30, Rough=.64, Dirt=.10, Amp=.28)
    W("n_eave", (.270, .170, .102), (.175, .102, .058), Rough=.75, Var=.35); W("n_sill", (.290, .178, .102), (.180, .102, .054), Rough=.60)
    P("n_plaster", (.760, .745, .690)); P("n_mud", (.50, .39, .25), Straw=.25); glass(); frost(); tile("n_tile", (.172, .174, .182), (.258, .262, .272)); tile("n_tile_end", (.110, .115, .128), (.180, .186, .200)); board_black(); chalk("n_chalk"); chalk("n_chalk_red", (.80, .30, .28)); chalk("n_chalk_yel", (.85, .72, .30)); earth()
    mats.concrete("n_stone", (.36, .345, .305), moss=.08, stain=.30); mats.tin("n_tin", (.105, .100, .098), rust=(.10, .05, .03), ra=.10); mats.simple("n_iron", (.030, .030, .032), .5, .2, metal=.6); mats.simple("n_brass", (.55, .40, .16), .35, .15, metal=1.0); mats.simple("n_paper", (.74, .69, .56), .85, .12, 20.0, .03); mats.simple("n_ink", (.018, .016, .016), .7, .1, bump=0)
    m, t = mk("n_earth_in"); P_ = t.pos(); t.out(t.bsdf(t.mix(t.noise(P_, 2.2, 6.0, .65), (.115, .082, .055), (.205, .152, .105)), .9, t.bump(t.noise(P_, 14.0, 5.0, .7), .4, .008), .15)); mats.goza("n_goza", (.42, .40, .20), (.50, .46, .25), wear=.05, dark=.05); mats.simple("n_tape", (.030, .045, .038), .85, .15); m, t = mk("n_shoji"); a = t.n("BsdfTranslucent"); t.put(a.inputs[0], (.82, .79, .70)); d = t.n("BsdfDiffuse"); t.put(d.inputs[0], (.78, .75, .66)); s = t.n("MixShader"); s.inputs[0].default_value = .5; t.put(s.inputs[1], a.outputs[0]); t.put(s.inputs[2], d.outputs[0]); t.out(s.outputs[0])
    furniture(); names("n_floor", "floor"); names("n_floor_c", "floor_c"); names("n_ceil", "ceil")
    names("n_post", "post", "post_end", "post_old", "post_grey", "post_worn", "post_red", "post_dark"); names("n_frame", "frame", "frame_red", "rail_red", "base", "sill_grey", "old", "batten_e"); names("n_sash", "sash", "sash_red"); names("n_sash", "sash_w", "sash_g", "sash_pink", "sash_pinkw"); names("n_wains", "wainscot", "wainscot_warm", "wainscot_red", "wainscot_grey", "wainscot_dark", "wainscot_green", "wainscot_soot", "wainscot_doma", "ply_grooved")
    names("n_beam", "beam"); names("n_board", "board", "ply_pale", "ply_red", "ply_pink", "ply_dark", "ply_maroon", "ply_orange", "door_brown", "lathwood"); names("n_plaster", "plaster", "plaster_dim", "plaster_white", "plaster_blue", "plaster_green", "plaster_soot", "plaster_burnt", "plaster_grey", "plaster_mould", "plaster_juraku", "mud_tan", "mud_grey"); names("n_mud", "mud_back"); names("n_sill", "sill", "sill_rot")
    names("n_ext", "clap", "clap_pale", "clap_grey", "clap_green", "clap_pink", "clap_pinkw", "frieze_pink"); names("n_extp", "ext", "ext_grey", "ext_green", "ext_pink", "ext_pinkw"); names("n_black", "clap_black", "clap_hill", "clap_worn", "clap_burnt", "clap_blackgreen"); names("n_blackp", "ext_black"); names("n_glass", "glass", "glass_dirty", "glass_green", "glass_orange"); names("n_frost", "glass_frost"); names("n_eave", "eave", "eave_dark", "soffit_pink", "sheath"); names("n_extp", "fascia", "fascia_e")
    names("n_tile", "tile_w", "tile_e"); names("n_tile_end", "tile_end"); names("n_stone", "found", "concrete", "stone"); names("n_tin", "tin_red", "tin_gutter", "tin_dark"); names("n_iron", "metal_rust", "metal", "pipe_rust"); names("n_blackboard", "blackboard")
def rename(bag):
    """measured names -> new-state names (buffers of the same new name are joined)"""
    d = {}
    for m, b in bag.d.items():
        n = NAMES.get(m, m)
        if n not in d: d[n] = b; continue
        a = d[n]
        for k in ("V", "T", "UV", "R", "S"): a[k] = a[k] + b[k]
        a["L"] = a["L"] + [l + a["n"] for l in b["L"]]; a["n"] += b["n"]
    bag.d = d; return bag
