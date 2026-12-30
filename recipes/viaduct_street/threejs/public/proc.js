// Procedural materials of the viaduct scene for Three.js: colour and relief per pixel from formulas, after the node trees of the
// Blender scene (bl_mats.py .. bl_mats4.py). Positions in model metres p = (x, y, z up); three.js world = (x, z, -y).
// Surface detail: CC0 photo-scanned PBR sets (Poly Haven, tex/, prep by ../prep_tex.py) multiply the procedural colour by colour / mean of
// the set, so the calibrated average stays; their normal and roughness maps add the relief. Ground: planar in model xy with a second,
// rotated sample blended by noise (no visible tiling); walls and piers: triplanar. Never photos of the place itself.
// Light: there is no bounced light in the browser. Every material gets the same ambient model: sky irradiance (cut below the decks with the
// cover map), ground bounce (weaker below the decks), and the deck shadow traced in the cover map outside the range of the shadow map.
// D3D (Windows) rules followed here: no negated shader input chosen with ?:, no const arrays indexed in loops, no texture reads chosen by a
// condition inside a loop.
import * as THREE from "three";

export const Q = { uBumpDist: { value: 25.0 }, octaves: 4, txAnti: 1 };
export const TX = { tex: {} };
/** Load the texture sets listed in tex/tex.json (colour sRGB, normal xy + roughness linear). */
export async function loadTextures(renderer) {
  const meta = await (await fetch("tex/tex.json")).json(); const ld = new THREE.TextureLoader();
  const an = Math.min(8, renderer ? renderer.capabilities.getMaxAnisotropy() : 4);
  await Promise.all(Object.entries(meta).map(async ([id, m]) => {
    const [c, n] = await Promise.all([ld.loadAsync(`tex/${id}_c.jpg`), ld.loadAsync(`tex/${id}_n.jpg`)]);
    for (const t of [c, n]) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = an; }
    c.colorSpace = THREE.SRGBColorSpace; n.colorSpace = THREE.NoColorSpace;
    TX.tex[id] = { c, n, mean: m.mean, rough: m.rough };
  }));
}
export const L = {
  uSkyUp: { value: new THREE.Vector3(1.1, 1.16, 1.27) }, uSkySide: { value: new THREE.Vector3(0.9, 0.95, 1.02) },
  uGroundDown: { value: new THREE.Vector3(0.97, 0.95, 0.91) }, uGroundSide: { value: new THREE.Vector3(0.47, 0.46, 0.44) },   // grey road bounce (the photos' undersides are neutral)
  uUnderGround: { value: 0.32 }, uSkyOcc: { value: 0.86 }, uSpecUnder: { value: 0.3 },
  uCover: { value: null }, uCoverBox: { value: new THREE.Vector4(-60, -800, 240, 120) },
  uSunTo: { value: new THREE.Vector3(0, 0, 1) }, uShadowBox: { value: new THREE.Vector4(0, 0, 100, 0) }, uNow: { value: 0 },
};
const s2l = (c) => c.map(v => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });

// ---------------------------------------------------------------------------------------------------------------------------- GLSL
export const NOISE = /* glsl */`
uint hsh(ivec3 p) { uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u ^ uint(p.z) * 0xcb1ab31fu; h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15; return h; }
float h01(ivec3 p) { return float(hsh(p) & 0xffffffu) / 16777215.0; }
float grad3(uint h, vec3 d) { h &= 15u; float u = h < 8u ? d.x : d.y; float v = h < 4u ? d.y : ((h == 12u || h == 14u) ? d.x : d.z); return ((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v); }
float perlin(vec3 p) {
  vec3 i = floor(p); vec3 f = p - i; vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); ivec3 I = ivec3(i);
  float a = grad3(hsh(I), f), b = grad3(hsh(I + ivec3(1, 0, 0)), f - vec3(1, 0, 0)), c = grad3(hsh(I + ivec3(0, 1, 0)), f - vec3(0, 1, 0)), d = grad3(hsh(I + ivec3(1, 1, 0)), f - vec3(1, 1, 0));
  float e = grad3(hsh(I + ivec3(0, 0, 1)), f - vec3(0, 0, 1)), g = grad3(hsh(I + ivec3(1, 0, 1)), f - vec3(1, 0, 1)), h = grad3(hsh(I + ivec3(0, 1, 1)), f - vec3(0, 1, 1)), k = grad3(hsh(I + ivec3(1, 1, 1)), f - vec3(1, 1, 1));
  return 0.982 * mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y), mix(mix(e, g, u.x), mix(h, k, u.x), u.y), u.z);
}
float fbm(vec3 p, float sc, int oct, float rough) {
  float sum = 0.0, amp = 1.0, mx = 0.0, fs = sc; int oc = min(oct, OCTCAP);
  for (int k = 0; k < 8; k++) { if (k >= oc) break; sum += perlin(p * fs) * amp; mx += amp; amp *= rough; fs *= 2.0; }
  return 0.5 * sum / mx + 0.5;
}
float rmp(float v, float lo, float hi) { return lo > hi ? 1.0 - smoothstep(hi, lo, v) : smoothstep(lo, hi, v); }
`;

const LIB = NOISE + /* glsl */`
uniform vec4 uP0, uP1; uniform vec3 uCA, uCB, uCC; uniform float uNow;
uniform sampler2D uCover; uniform vec4 uCoverBox, uShadowBox; uniform vec3 uSunTo;
uniform vec3 uSkyUp, uSkySide, uGroundDown, uGroundSide; uniform float uUnderGround, uSkyOcc, uSpecUnder;
vec3 mixc(float f, vec3 a, vec3 b) { return mix(a, b, clamp(f, 0.0, 1.0)); }
float cell(vec3 p, float sc, float r, float share) {          // round grains on a jittered lattice (one cell, cheap)
  vec3 q = p * sc; vec3 i = floor(q); ivec3 I = ivec3(i); vec3 o = vec3(h01(I), h01(I + ivec3(17, 31, 5)), h01(I + ivec3(3, 71, 43))) * (1.0 - 2.0 * r) + r;
  float hit = (length(q - i - o) < r && h01(I + ivec3(91, 7, 13)) < share) ? 1.0 : 0.0;
  float px = length(fwidth(q));                                // grains smaller than about a pixel: their average, not a sparkle
  return mix(hit, share * 3.1416 * r * r, smoothstep(0.25, 0.9, px));
}
vec4 coverAt(vec2 xy) {
  vec2 uv = (xy - uCoverBox.xy) / (uCoverBox.zw - uCoverBox.xy);
  float inb = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
  return texture(uCover, clamp(uv, 0.0, 1.0)) * inb;
}
// fraction of the sky the decks hide at p (0 in the open, about 0.85 deep under the decks), and 1 where p is below the nearest deck
float skyOcc(vec3 p) { vec4 c = coverAt(p.xy); float zd = c.g * 40.0; return c.r * smoothstep(zd - 0.15, zd - 0.9, p.z) * step(1.0, zd); }
// deck shadow traced through the cover map along the sun (used only beyond the range of the shadow map)
float deckShadow(vec3 p) {
  vec4 c = coverAt(p.xy); float zd = c.g * 40.0;
  if (zd < 1.0 || p.z > zd - 0.3) return 1.0;
  vec2 q = p.xy + uSunTo.xy * ((zd + 0.3 - p.z) / max(uSunTo.z, 0.2));
  return 1.0 - step(0.5, coverAt(q).b);
}
float gTxW = 0.0;                                              // weight of texture set B (terrain: soil instead of grass)
#if PTX > 0
uniform sampler2D uTA, uTAn; uniform vec4 uTAm, uTAp; uniform float uTAf;   // m = linear mean colour, mean roughness; p = metres per tile, colour, normal, roughness strength; f = floor of colour / mean (hides a set's own big cracks)
#if PTXB == 1
uniform sampler2D uTB, uTBn; uniform vec4 uTBm, uTBp;
#endif
void txOne(sampler2D tc, sampler2D tn, vec2 u, out vec3 c, out vec2 d, out float r) { c = texture(tc, u).rgb; vec3 n = texture(tn, u).rgb; d = n.xy * 2.0 - 1.0; r = n.z; }
// planar: two samples (the second rotated and scaled) blended by low-frequency noise, so a 3 m tile does not repeat visibly
void txPlanar(sampler2D tc, sampler2D tn, vec4 tm, vec2 q, float s, out vec3 c, out vec2 d, out float r) {
  txOne(tc, tn, q / s, c, d, r);
  #if PTXQ == 1
  { vec2 u2 = mat2(0.8, -0.6, 0.6, 0.8) * q / (s * 1.37) + vec2(0.37, 0.71); vec3 c2; vec2 d2; float r2; txOne(tc, tn, u2, c2, d2, r2);
    d2 = mat2(0.8, 0.6, -0.6, 0.8) * d2;                       // slope of the rotated sample back to the q axes
    float m = smoothstep(0.36, 0.64, fbm(vec3(q / s * 0.21, 5.3), 1.0, 2, 0.5));
    c = mix(c, c2, m); d = mix(d, d2, m); r = mix(r, r2, m); }
  #endif
  c /= tm.rgb; r /= tm.a;
}
// triplanar: tangent frames chosen so that the image is upright on walls and not mirrored on the far sides; pt = slope in model axes
void txTri(sampler2D tc, sampler2D tn, vec4 tm, vec3 p, vec3 nm, float s, out vec3 c, out vec3 pt, out float r) {
  vec3 w = abs(nm); w *= w; w *= w; w /= (w.x + w.y + w.z + 1e-5);
  float sx = nm.x < 0.0 ? -1.0 : 1.0, sy = nm.y < 0.0 ? -1.0 : 1.0, sz = nm.z < 0.0 ? -1.0 : 1.0;
  vec3 cx, cy, cz; vec2 dx, dy, dz; float rx, ry, rz;
  txOne(tc, tn, vec2(p.y * sx, p.z) / s, cx, dx, rx); txOne(tc, tn, vec2(-p.x * sy, p.z) / s, cy, dy, ry); txOne(tc, tn, vec2(p.x * sz, p.y) / s, cz, dz, rz);
  c = (cx * w.x + cy * w.y + cz * w.z) / tm.rgb; r = (rx * w.x + ry * w.y + rz * w.z) / tm.a;
  pt = w.x * vec3(0.0, sx * dx.x, dx.y) + w.y * vec3(-sy * dy.x, 0.0, dy.y) + w.z * vec3(sz * dz.x, dz.y, 0.0);
}
void txSample(vec3 p, vec3 nm, vec2 uv, out vec3 c, out vec3 pt, out float r) {
#if PTX == 1
  vec2 d; txPlanar(uTA, uTAn, uTAm, p.xy, uTAp.x, c, d, r);
  #if PTXB == 1
  { vec3 c2; vec2 d2; float r2; txPlanar(uTB, uTBn, uTBm, p.xy, uTBp.x, c2, d2, r2); c = mix(c, c2, gTxW); d = mix(d, d2, gTxW); r = mix(r, r2, gTxW); }
  #endif
  pt = vec3(d, 0.0);
#elif PTX == 2
  txTri(uTA, uTAn, uTAm, p, nm, uTAp.x, c, pt, r);
#else
  vec2 d; txPlanar(uTA, uTAn, uTAm, uv, uTAp.x, c, d, r); pt = vec3(0.0);
#endif
}
#endif
`;

// colour: p model metres, n face normal (model axes), uv
const COLOR = /* glsl */`
vec3 procColor(vec3 p, vec3 n, vec2 uv) {
  const vec3 one = vec3(1.0); vec3 col = uCA;
#if PKIND == 0
  float nz = fbm(p, uP0.x, 4, 0.55);
  col = mix(uCA, uCB, rmp(nz, 0.3, 0.7));
  float st = fbm(p * vec3(2.2, 2.2, 0.07), 1.1, 3, 0.45);
  col = mixc(rmp(st, 0.46, 0.72) * uP0.y, col, col * 0.78);
  if (uP0.z > 0.0) col *= 1.0 - rmp(p.z + (fbm(p, 0.9, 2, 0.5) - 0.5) * 1.4, uP0.z + 0.7, -0.4) * 0.28;
  col *= 1.0 - cell(p, 90.0, 0.22, 0.5) * uP0.w;
  if (uP1.x > 0.0) {                                  // formwork panel joints on the vertical faces (panel w, h, darkness)
    vec2 g = vec2((abs(n.x) > abs(n.y) ? p.y : p.x) / uP1.x, p.z / uP1.y); vec2 f = abs(fract(g) - 0.5); vec2 aa = fwidth(g);
    vec2 w = vec2(0.004 / uP1.x, 0.004 / uP1.y) + aa;
    float j = max(smoothstep(0.5 - w.x, 0.5, f.x), smoothstep(0.5 - w.y, 0.5, f.y)) * (1.0 - smoothstep(0.08, 0.2, max(aa.x, aa.y)));
    col *= 1.0 - j * uP1.z * (1.0 - abs(n.z));
  }
#elif PKIND == 1
  float big = fbm(p, 0.09, 4, 0.55), mid = fbm(p, 0.8, 3, 0.58);
  col = mix(uCA, uCB, rmp(big, 0.3, 0.7));
#if PTX == 0
  col = mixc(cell(p, 150.0, 0.32, 0.45) * 0.5, col, vec3(0.34, 0.33, 0.30));
  col = mixc(cell(p + 3.7, 62.0, 0.25, 0.25) * 0.4, col, vec3(0.18, 0.17, 0.16));
#endif
  col *= 1.0 - rmp(mid, 0.35, 0.68) * uP0.y;
  #if PUV == 1
    vec2 bw = vec2(uv.x / 11.0 + floor(uv.y / 3.3) * 0.37, uv.y / 3.3); vec2 bi = floor(bw + vec2(fbm(p, 0.7, 2, 0.5) - 0.5) * vec2(0.11, 0.15));
    float pat = step(0.78, h01(ivec3(int(bi.x), int(bi.y), 7)));
    col = mixc(pat * 0.85, col, uCA * 0.85);
    float pol = fbm(vec3(uv.x * 0.06, uv.y * 1.6, 0.0), 1.4, 3, 0.55);
    col = mixc(rmp(pol, 0.52, 0.7) * 0.3, col, vec3(0.135));
  #endif
  if (uP0.z > 0.0) {                                  // cracks: thin wandering lines where a low-frequency gate allows them
    float c1 = abs(fbm(p + vec3(fbm(p, 1.3, 2, 0.5)) * 0.9, 0.45, 3, 0.5) - 0.5);
    float cm = (1.0 - smoothstep(0.0, 0.006 + fwidth(c1), c1)) * rmp(fbm(p, 0.2, 2, 0.5), 0.5, 0.56) * uP0.z * 0.7;
    col = mixc(cm, col, vec3(0.006));
  }
#elif PKIND == 2
  float L = uP0.x; float t = uv.x / L; float bi = floor(t); float fr = t - bi; float aa = fwidth(t) + 1e-4;
  col = mix(uCA, uCB, h01(ivec3(int(bi), 3, 0)) * 0.7 + fbm(p, 2.5, 3, 0.55) * 0.3);
  col *= 1.0 - rmp(fbm(p, 1.5, 3, 0.6), 0.42, 0.66) * 0.45;
  float j = 1.0 - smoothstep(0.0, 0.012 / L + aa, min(fr, 1.0 - fr));
  col = mix(col, vec3(0.022), j * (1.0 - clamp(aa * 4.0, 0.0, 1.0)) * 0.85);
#elif PKIND == 3
  float w = fbm(p, 6.0, 4, 0.62) * 0.7 + fbm(p, 45.0, 2, 0.6) * 0.3;
  col = mix(vec3(0.80, 0.80, 0.76), vec3(0.19), rmp(w, 0.50, 0.62));
#elif PKIND == 4
  float a = 0.2793; vec2 q = vec2(p.x * cos(a) + p.y * sin(a), -p.x * sin(a) + p.y * cos(a));
  float row = floor(q.y / 0.105); float bx = q.x / 0.21 + row * 0.5; float bi = floor(bx);
  float fx = (bx - bi) * 0.21, fy = (q.y / 0.105 - row) * 0.105; float m = 1.0 - min(smoothstep(0.003, 0.006, min(fx, 0.21 - fx)), smoothstep(0.003, 0.006, min(fy, 0.105 - fy)));
  float tone = h01(ivec3(int(bi), int(row), 1)) * 0.75 + fbm(p, 3.0, 2, 0.55) * 0.25;
  col = tone < 0.5 ? mix(uCA, uCB, tone * 2.0) : mix(uCB, uCC, tone * 2.0 - 1.0);
  col = mixc(rmp(fbm(p, 0.6, 3, 0.55), 0.48, 0.7) * 0.35, col, col * 0.55);
  col = mix(col, vec3(0.18, 0.16, 0.14), m * (1.0 - clamp(fwidth(bx) * 3.0, 0.0, 1.0)));
#elif PKIND == 5
  vec2 g = fract(p.xy * 16.6) - 0.5; float dot_ = 1.0 - smoothstep(0.28, 0.36, length(g));
  vec2 jj = abs(fract(p.xy * 3.33) - 0.5); float jt = max(step(0.47, jj.x), step(0.47, jj.y));
  col = mix(uCA, uCB, rmp(fbm(p, 2.0, 3, 0.6), 0.4, 0.7)) * (1.0 - dot_ * 0.12);
  col = mix(col, vec3(0.06, 0.045, 0.026), jt);
#elif PKIND == 6
  float pert = (fbm(p, 0.9, 4, 0.6) - 0.5) * 0.9;
  float gm = rmp(uv.x + pert, 0.35, 0.58), sm = rmp(uv.y + pert, 0.32, 0.6);
  vec3 gc = mix(vec3(0.076, 0.105, 0.025), vec3(0.15, 0.17, 0.048), rmp(fbm(p, 2.2, 4, 0.62), 0.3, 0.6));
  gc = mix(gc, vec3(0.29, 0.26, 0.105), rmp(fbm(p, 2.2, 3, 0.6), 0.6, 0.78));
  vec3 sc = mix(vec3(0.18, 0.135, 0.09), vec3(0.32, 0.25, 0.16), fbm(p, 7.0, 3, 0.6));
  vec3 pv = mix(vec3(0.068, 0.068, 0.072), vec3(0.12, 0.115, 0.11), fbm(p, 0.3, 3, 0.55));
  col = mix(mix(pv, sc, sm), gc, gm); gTxW = 1.0 - gm;
#elif PKIND == 7
  float ft = uP0.x; float u = uv.x, v = uv.y; float tone = fbm(p, 0.22, 3, 0.5);
  col = mix(uCA, uCB, rmp(tone, 0.3, 0.7));
  if (ft < 0.5) {                                   // windows on a grid; louvers; panel seams
    if (uP1.w > 0.0) { float t = fract(v / uP1.w); col = mix(col, vec3(0.06, 0.07, 0.08), smoothstep(0.6, 0.75, t) * 0.55); }
    if (uP1.z > 0.0) { float t = abs(fract(u / uP1.z) - 0.5); col *= mix(1.0, 0.72, smoothstep(0.49, 0.497, t)); }
    if (uP0.y > 0.0) {
      float fu = abs(fract(u / uP0.y) - 0.5), fv = abs(fract((v - uP0.w) / uP0.z) - 0.5);
      float w = step(fu, uP1.x / uP0.y * 0.5) * step(fv, uP1.y / uP0.z * 0.5) * step(uP0.w - 0.3, v);
      col = mix(col, uCC, w);
    }
  } else if (ft < 1.5) {                            // open logistics decks
    float fv = fract(v / 6.4); float slab = step(fv, 0.27); float fu = abs(fract(u / 9.6) - 0.5); float colm = step(0.445, fu);
    vec3 bay = mix(vec3(0.008, 0.01, 0.012), vec3(0.11, 0.115, 0.115), smoothstep(0.95, 0.55, fv));
    col = mix(mix(bay, col, slab), vec3(0.74, 0.76, 0.74), colm);
  } else if (ft < 2.5) {                            // helical ramps: fins over a dark void, floor bands
    float fv = fract(v / 6.2); float fin = step(0.55, fract(u / 0.55));
    col = mix(vec3(0.042, 0.047, 0.052), vec3(0.38, 0.40, 0.41), fin); col = mix(col, vec3(0.50, 0.51, 0.51), step(fv, 0.2));
  } else if (ft < 3.5) {                            // white block with silver fins
    float fin = step(0.5, fract(u / 1.15)) * step(9.5, v) * step(fract(u / 34.0), 0.72);
    col = mix(col, vec3(0.37, 0.41, 0.46), fin);
  } else if (ft < 4.5) {                            // convenience store
    col = v < 2.9 ? vec3(0.06, 0.098, 0.135) : (v < 3.7 ? vec3(0.02, 0.09, 0.40) : vec3(0.49, 0.35, 0.23));
  } else {                                          // corrugated shed with rain streaks
    col = mixc(rmp(fbm(p * vec3(1.0, 1.0, 0.15), 1.5, 3, 0.55), 0.55, 0.7) * 0.25, col, vec3(0.26, 0.19, 0.13));
  }
#elif PKIND == 8
  float tone = fbm(p, 0.4, 3, 0.55);
  if (uP0.x < 0.5) {                                // dark longitudinal ribs of the fairing
    float t = fract(uv.y / 0.125); float ridge = 1.0 - smoothstep(0.23, 0.27, abs(t - 0.5));
    col = mix(mix(vec3(0.061, 0.048, 0.034), vec3(0.093, 0.076, 0.055), tone), mix(vec3(0.21, 0.18, 0.13), vec3(0.27, 0.24, 0.18), tone), ridge);
  } else {                                          // light side panels with fine ribs and joints
    float t = fract(uv.y / 0.09); float rb = smoothstep(0.30, 0.36, abs(t - 0.5));
    col = mix(uCA, uCB, tone) * mix(0.8, 1.0, rb);
    col *= mix(1.0, 0.5, step(abs(fract(uv.x / 2.5) - 0.5), 0.004) );
    col = mixc(rmp(fbm(p * vec3(1.5, 1.5, 0.1), 2.5, 3, 0.6), 0.55, 0.7) * 0.3, col, vec3(0.22, 0.20, 0.15));
  }
#elif PKIND == 9
  col = uCA * (0.92 + 0.16 * fbm(p, uP0.x, 2, 0.5));
#elif PKIND == 10
  float r = uv.x; col = r < 0.5 ? mix(uCA, uCB, r * 2.0) : mix(uCB, uCC, r * 2.0 - 1.0);
  col *= 0.85 + 0.3 * uv.y;
#elif PKIND == 11
  vec2 q = vec2(uv.x + uv.y, uv.x - uv.y) * 0.7071; vec2 f = abs(fract(q / 0.055) - 0.5);
  float stud = (1.0 - smoothstep(0.30, 0.42, f.x)) * (1.0 - smoothstep(0.30, 0.42, f.y));
  col = mix(vec3(0.025, 0.023, 0.021), vec3(0.16, 0.145, 0.12), stud * rmp(fbm(p, 4.0, 3, 0.6), 0.4, 0.7));
#elif PKIND == 12
  col = mix(vec3(0.004), vec3(0.06, 0.045, 0.035), step(0.42, fract(uv.x / 0.045)));
#elif PKIND == 13
  col = uCA;
#elif PKIND == 14
  col = fract(p.z / 12.0) < 0.5 ? vec3(0.79, 0.79, 0.77) : vec3(0.63, 0.02, 0.02);
#elif PKIND == 16
  col = vec3(0.003);
#elif PKIND == 17
  vec2 b = vec2(uv.x / 0.9 + floor(uv.y / 1.8) * 0.0, uv.y / 1.8); vec2 bi = floor(b); vec2 fb = fract(b);
  col = mix(uCA, uCB, h01(ivec3(int(bi.x), int(bi.y), 2)) * 0.6 + fbm(p, 0.5, 3, 0.6) * 0.4);
  float j = 1.0 - min(smoothstep(0.0, 0.012, min(fb.x, 1.0 - fb.x)), smoothstep(0.0, 0.006, min(fb.y, 1.0 - fb.y)));
  col = mix(col, vec3(0.05, 0.048, 0.045), j * 0.7);
  vec2 th = abs(fract(vec2(uv.x / 0.45, uv.y / 0.6)) - 0.5); col *= 1.0 - (1.0 - step(0.045, length(th))) * 0.5;
  col = mix(col, vec3(0.62, 0.60, 0.54), step(p.z, 2.35));
#endif
  return max(col, 0.0);
}
float procHeight(vec3 p, vec2 uv) {
#if PKIND == 2
  float t = uv.x / uP0.x; float fr = fract(t); return smoothstep(0.0, 0.03, min(fr, 1.0 - fr)) * 0.004;
#elif PKIND == 4
  float a = 0.2793; vec2 q = vec2(p.x * cos(a) + p.y * sin(a), -p.x * sin(a) + p.y * cos(a));
  float row = floor(q.y / 0.105); float bx = q.x / 0.21 + row * 0.5; float fx = fract(bx) * 0.21, fy = fract(q.y / 0.105) * 0.105;
  return min(smoothstep(0.003, 0.008, min(fx, 0.21 - fx)), smoothstep(0.003, 0.008, min(fy, 0.105 - fy))) * 0.005;
#elif PKIND == 5
  return (1.0 - smoothstep(0.28, 0.36, length(fract(p.xy * 16.6) - 0.5))) * 0.004;
#elif PKIND == 8
  return uP0.x < 0.5 ? (1.0 - smoothstep(0.23, 0.27, abs(fract(uv.y / 0.125) - 0.5))) * 0.025 : smoothstep(0.30, 0.36, abs(fract(uv.y / 0.09) - 0.5)) * 0.008;
#elif PKIND == 17
  vec2 fb = fract(vec2(uv.x / 0.9, uv.y / 1.8)); return min(smoothstep(0.0, 0.012, min(fb.x, 1.0 - fb.x)), smoothstep(0.0, 0.006, min(fb.y, 1.0 - fb.y))) * 0.006;
#elif PKIND == 7
  return uP0.x > 4.5 ? sin(uv.x * 6.2831853 / 0.25) * 0.012 : 0.0;
#else
  return 0.0;
#endif
}
`;

const VERT_HEAD = "#include <common>\nvarying vec3 vWPos;";
const VERT_POS = `#include <project_vertex>
  vec4 wp_ = vec4(transformed, 1.0);
  #ifdef USE_INSTANCING
    wp_ = instanceMatrix * wp_;
  #endif
  vWPos = (modelMatrix * wp_).xyz;`;

// the shared light model (also used on vehicles): replaces three.js's indirect diffuse, dims indirect specular below the decks, deck shadow
const LIGHT_END = `#include <lights_fragment_end>
  { vec3 pL_ = vec3(vWPos.x, -vWPos.z, vWPos.y);
    vec3 nW_ = inverseTransformDirection(normal, viewMatrix); float nz_ = nW_.y; float sd_ = 1.0 - abs(nz_);
    float occ_ = skyOcc(pL_) * uSkyOcc; float sv_ = 1.0 - occ_;
    // ground bounce: how much of the ground around p lies in the shade of the decks (not whether p itself is below a deck:
    // the soffits are the deck, and they see the shaded ground below)
    float gk_ = mix(1.0, uUnderGround, coverAt(pL_.xy).r);
    vec3 irr_ = sv_ * (uSkyUp * max(nz_, 0.0) + uSkySide * sd_) + gk_ * (uGroundDown * max(-nz_, 0.0) + uGroundSide * sd_);
    reflectedLight.indirectDiffuse = irr_ * BRDF_Lambert(material.diffuseColor);
    reflectedLight.indirectSpecular *= mix(uSpecUnder, 1.0, sv_);
    vec2 dS_ = abs(pL_.xy - uShadowBox.xy); float out_ = smoothstep(uShadowBox.z * 0.8, uShadowBox.z, max(dS_.x, dS_.y));
    if (out_ > 0.0) { float ds_ = mix(1.0, deckShadow(pL_), out_); reflectedLight.directDiffuse *= ds_; reflectedLight.directSpecular *= ds_; }
  }`;

function shareUniforms(sh) { for (const k of Object.keys(L)) sh.uniforms[k] = L[k]; sh.uniforms.uBumpDist = Q.uBumpDist; }

/** Material for the static scene and the vegetation. r = { k: kind, ca, cb, cc (linear RGB), p0, p1, rough, metal, uv: 1 = asphalt with route UVs, bump: 0/1 } */
export function procMaterial(name, r) {
  const kind = r.k;
  const m = new THREE.MeshStandardMaterial({ roughness: r.rough ?? 0.8, metalness: r.metal ?? 0.0, side: THREE.DoubleSide, shadowSide: THREE.DoubleSide });
  m.name = name;
  const tx = r.tx && TX.tex[r.tx.a] ? r.tx : null, txb = tx && tx.b && TX.tex[tx.b] ? tx : null;
  m.defines = { ...(m.defines || {}), PKIND: kind, PUV: r.uv ? 1 : 0, PBUMP: r.bump ? 1 : 0, OCTCAP: Q.octaves, USE_UV: "",
                PTX: tx ? tx.mode : 0, PTXB: txb ? 1 : 0, PTXQ: Q.txAnti ? 1 : 0 };
  if (r.emissive) { m.emissive = new THREE.Color(...r.emissive); m.emissiveIntensity = r.ei ?? 1; }
  const U = { uP0: new THREE.Vector4(...(r.p0 || [1, 0, 0, 0])), uP1: new THREE.Vector4(...(r.p1 || [0, 0, 0, 0])),
              uCA: new THREE.Vector3(...(r.ca || [0.5, 0.5, 0.5])), uCB: new THREE.Vector3(...(r.cb || r.ca || [0.5, 0.5, 0.5])), uCC: new THREE.Vector3(...(r.cc || [0.1, 0.1, 0.1])) };
  if (tx) { const A = TX.tex[tx.a]; U.uTA = A.c; U.uTAn = A.n; U.uTAm = new THREE.Vector4(...A.mean, A.rough); U.uTAp = new THREE.Vector4(tx.s, ...tx.k); U.uTAf = tx.floor || 0; }
  if (txb) { const B = TX.tex[tx.b]; U.uTB = B.c; U.uTBn = B.n; U.uTBm = new THREE.Vector4(...B.mean, B.rough); U.uTBp = new THREE.Vector4(tx.sb || tx.s, ...tx.k); }
  m.userData.U = U;
  m.onBeforeCompile = (sh) => {
    shareUniforms(sh); for (const [k, v] of Object.entries(U)) sh.uniforms[k] = { value: v };
    sh.vertexShader = sh.vertexShader.replace("#include <common>", VERT_HEAD).replace("#include <project_vertex>", VERT_POS);
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vWPos; uniform float uBumpDist;\n" + LIB + COLOR)
      .replace("#include <color_fragment>", `#include <color_fragment>
        vec3 pM_ = vec3(vWPos.x, -vWPos.z, vWPos.y);
        vec3 gW_ = normalize(cross(dFdx(vWPos), dFdy(vWPos))); vec3 gM_ = vec3(gW_.x, -gW_.z, gW_.y);
        diffuseColor.rgb = procColor(pM_, gM_, vUv);
        #if PTX > 0
          vec3 nvW_ = inverseTransformDirection(normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0), viewMatrix);
          vec3 txc_, txp_; float txr_; txSample(pM_, vec3(nvW_.x, -nvW_.z, nvW_.y), vUv, txc_, txp_, txr_);
          diffuseColor.rgb *= mix(vec3(1.0), max(txc_, vec3(uTAf)), uTAp.y);
        #endif
        #if PKIND == 16
          { float e_ = 1.0 - abs(vUv.y * 2.0 - 1.0); diffuseColor.a = step(vUv.x, uNow) * smoothstep(0.0, 0.45, e_) * (0.35 + 0.35 * fbm(pM_, 9.0, 2, 0.6)); if (diffuseColor.a < 0.02) discard; }
        #elif PKIND == 13
          { vec2 q_ = (vUv * 2.0); vec2 d_ = abs(fract(vec2(q_.x + q_.y, q_.x - q_.y) / 0.12) - 0.5); if (max(d_.x, d_.y) < 0.36) discard; }
        #endif`)
      .replace("#include <roughnessmap_fragment>", `#include <roughnessmap_fragment>
        #if PTX > 0
          roughnessFactor = clamp(roughnessFactor * mix(1.0, txr_, uTAp.w), 0.04, 1.0);
        #endif`)
      .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>
        #if PTX > 0
        { vec3 nW3_ = inverseTransformDirection(normal, viewMatrix); vec3 nM3_ = vec3(nW3_.x, -nW3_.z, nW3_.y);
          vec3 mM3_ = normalize(nM3_ + txp_ * uTAp.z);
          normal = normalize((viewMatrix * vec4(mM3_.x, mM3_.z, -mM3_.y, 0.0)).xyz); }
        #endif
        #if PBUMP == 1
        { float dist_ = length(vViewPosition);
          if (dist_ < uBumpDist) {
            vec3 nW2_ = inverseTransformDirection(normal, viewMatrix); vec3 nM_ = normalize(vec3(nW2_.x, -nW2_.z, nW2_.y));
            vec3 t_ = normalize(cross(nM_, abs(nM_.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))); vec3 bt_ = cross(nM_, t_);
            vec2 du_ = dFdx(vUv), dv_ = dFdy(vUv); vec3 dpx_ = dFdx(pM_), dpy_ = dFdy(pM_);
            float e_ = max(0.002, dist_ * 0.0012);
            // the height uses UVs too: move the UV with the position step (solve the 2x2 screen-space Jacobian)
            float det_ = dot(dpx_, t_) * dot(dpy_, bt_) - dot(dpy_, t_) * dot(dpx_, bt_); det_ = abs(det_) < 1e-10 ? 1e-10 : det_;
            vec2 ut_ = (du_ * dot(dpy_, bt_) - dv_ * dot(dpx_, bt_)) / det_, ub_ = (dv_ * dot(dpx_, t_) - du_ * dot(dpy_, t_)) / det_;
            float h0_ = procHeight(pM_, vUv), hx_ = procHeight(pM_ + t_ * e_, vUv + ut_ * e_), hy_ = procHeight(pM_ + bt_ * e_, vUv + ub_ * e_);
            float fade_ = 1.0 - smoothstep(uBumpDist * 0.6, uBumpDist, dist_);
            vec3 mM_ = normalize(nM_ - fade_ * (((hx_ - h0_) / e_) * t_ + ((hy_ - h0_) / e_) * bt_));
            normal = normalize((viewMatrix * vec4(mM_.x, mM_.z, -mM_.y, 0.0)).xyz);
          } }
        #endif`)
      .replace("#include <lights_fragment_end>", LIGHT_END);
  };
  m.customProgramCacheKey = () => ["kj-proc4", kind, r.uv ? 1 : 0, r.bump ? 1 : 0, Q.octaves, m.defines.PTX, m.defines.PTXB, m.defines.PTXQ].join("-");
  if (kind === 16) { m.transparent = true; m.depthWrite = false; m.polygonOffset = true; m.polygonOffsetFactor = -2; m.polygonOffsetUnits = -2; }
  return m;
}

/** Plain three.js material (vehicles) with the shared light model added. */
export function litMaterial(m, key) {
  m.onBeforeCompile = (sh) => {
    shareUniforms(sh);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", VERT_HEAD).replace("#include <project_vertex>", VERT_POS);
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vWPos;\n" + LIB.replace("uniform vec4 uP0, uP1; uniform vec3 uCA, uCB, uCC; uniform float uNow;", ""))
      .replace("#include <lights_fragment_end>", LIGHT_END);
  };
  m.customProgramCacheKey = () => "kj-lit3-" + key;
  if (!m.defines) m.defines = {}; Object.assign(m.defines, { OCTCAP: 2, PTX: 0, PTXB: 0, PTXQ: 0 });
  return m;
}

// ------------------------------------------------------------------------------------------------- material table (name -> parameters)
export function materialTable(MJ) {
  const ramp = (n, i) => (MJ[n] && MJ[n].ramp) ? MJ[n].ramp[i] : null, base = (n) => (MJ[n] && MJ[n].base) || ramp(n, 1) || [0.5, 0.5, 0.5];
  const T = {};
  // photo detail: set, projection (1 ground plane, 2 triplanar, 3 facade UV), metres per tile, strength of colour / normal / roughness
  const tx = (a, mode, s, ck, nk, rk, x = {}) => ({ a, mode, s, k: [ck, nk, rk], ...x });
  const gen = (n, sc = 0.5, streak = 0.3, foot = 0, pores = 0.15, x = {}) => { T[n] = { k: 0, ca: ramp(n, 0) || base(n), cb: ramp(n, 1) || base(n), p0: [sc, streak, foot, pores], rough: MJ[n]?.rough ?? 0.75, metal: MJ[n]?.metal ?? 0, ...x }; };
  const flat = (n, c, rough, metal, x = {}) => { T[n] = { k: 9, ca: c || base(n), p0: [2.0, 0, 0, 0], rough: rough ?? MJ[n]?.rough ?? 0.5, metal: metal ?? MJ[n]?.metal ?? 0, ...x }; };
  // concrete, steel, plain painted parts
  gen("conc_pier", 0.35, 0.26, 1.2, 0.08); gen("conc_barrier", 0.35, 0.35, 0, 0.08); gen("conc_soffit", 0.35, 0.2, 0, 0.12); gen("conc_plinth", 0.35, 0.25, 0.9, 0.15);
  gen("conc_wall", 0.8, 0.5, 0.5, 0.15); gen("conc_pole", 1.2, 0.2, 0, 0.1); gen("conc_median", 0.6, 0, 0, 0.2);
  const CL = tx("concrete_layers_02", 2, 2.6, 0.8, 0.75, 0.6), BR = (s, k) => tx("brushed_concrete", 2, s, k, 0.6, 0.5), FW = (s, k, mode = 2) => tx("concrete_floor_worn_001", mode, s, k, 0.7, 0.6);
  // the piers are smooth, light, cast in plywood forms (0.9 x 1.8 m panels): worn smooth concrete + faint joints; board-layered only on walls
  T.conc_pier.tx = FW(2.4, 0.55); T.conc_pier.p1 = [0.9, 1.8, 0.12, 0]; T.conc_wall.tx = CL; T.conc_soffit.tx = FW(3.0, 0.4); T.conc_plinth.tx = BR(2.0, 0.75);
  T.conc_barrier.tx = BR(2.2, 0.7); T.conc_pole.tx = BR(1.6, 0.5); T.conc_median.tx = FW(2.0, 0.7);
  gen("steel_paint", 0.6, 0.22, 0, 0); gen("steel_bottom", 0.6, 0.22, 0, 0); gen("bearing_steel", 3, 0, 0, 0); gen("steel_gantry", 2, 0, 0, 0, { metal: 0.5 });
  gen("galv_steel", 3, 0, 0, 0, { rough: 0.45, metal: 0.55 }); gen("pipe_grey", 2, 0, 0, 0); gen("rack_steel", 2, 0, 0, 0); gen("pole_dark", 2.5, 0, 0, 0);
  gen("bollard", 4, 0, 0, 0); gen("guard_white", 2.5, 0, 0, 0); gen("stair_white", 1.5, 0, 0, 0); gen("post_orange", 3, 0, 0, 0); gen("sig_body", 3, 0, 0, 0);
  gen("bark", 1.5, 0, 0, 0, { ca: [0.054, 0.04, 0.028], cb: [0.14, 0.107, 0.072], rough: 0.85 }); gen("far_ground", 0.018, 0, 0, 0); gen("far_hill", 0.06, 0, 0, 0);
  gen("sign_back", 6, 0, 0, 0, { rough: 0.45, metal: 0.75 });
  // asphalt
  const AS = tx("asphalt_02", 1, 3.2, 0.9, 0.7, 0.7, { floor: 0.62 });
  const asph = (n, uv, cracks, mottle) => { T[n] = { k: 1, ca: ramp(n, 0), cb: ramp(n, 1), p0: [1, mottle, cracks, 0], rough: 0.86, uv, tx: AS }; };
  asph("road_asphalt", 1, 0.35, 0.3); T.road_asphalt.ca = T.road_asphalt.ca.map(v => v * 1.8); T.road_asphalt.cb = T.road_asphalt.cb.map(v => v * 1.8);   // the main road is new: few cracks asph("side_asphalt", 0, 0, 0.1); asph("drive_asphalt", 0, 0, 0.15); asph("lot_asphalt", 0, 1, 0.3); asph("deck_asphalt", 0, 0, 0.2); for (const n of ["side_asphalt", "drive_asphalt", "lot_asphalt"]) for (const c of ["ca", "cb"]) T[n][c] = T[n][c].map(v => v * 1.35); for (const c of ["ca", "cb"]) T.deck_asphalt[c] = T.deck_asphalt[c].map(v => v * 1.5);
  T.kerb_block = { k: 2, ca: ramp("kerb_block", 0), cb: ramp("kerb_block", 1), p0: [0.6, 0, 0, 0], rough: 0.85, bump: 1, tx: FW(1.6, 0.8) };
  T.conc_gutter = { k: 2, ca: ramp("conc_gutter", 0), cb: ramp("conc_gutter", 1), p0: [2.0, 0, 0, 0], rough: 0.88, bump: 1, tx: FW(1.6, 0.8) };
  T.road_paint = { k: 3, rough: 0.62, tx: tx("asphalt_02", 1, 3.2, 0.25, 0.6, 0.4, { floor: 0.62 }) };
  T.brick_paver = { k: 4, ca: s2l([142, 92, 84]), cb: s2l([176, 126, 112]), cc: s2l([190, 150, 132]), rough: 0.82, bump: 1, tx: FW(1.1, 0.55, 1) };
  T.tactile_yellow = { k: 5, ca: s2l([205, 160, 60]), cb: s2l([150, 118, 58]), rough: 0.7, bump: 1, tx: FW(1.1, 0.3, 1) };
  T.terrain = { k: 6, rough: 0.9, tx: tx("leafy_grass", 1, 2.2, 0.85, 0.6, 0.5, { b: "rock_ground", sb: 2.6 }) };
  T.grass_blade = { k: 10, ca: s2l([66, 92, 34]), cb: s2l([104, 128, 46]), cc: s2l([176, 164, 96]), rough: 0.6 };
  T.leaf = { k: 10, ca: s2l([44, 74, 26]), cb: s2l([68, 104, 36]), cc: s2l([140, 158, 66]), rough: 0.55 };
  // facades: p0 = (sub type, pitch u, pitch v, first window v), p1 = (window w, window h, seam, louver), cc = glass
  const fac = (n, ft, p0, p1, cc, x = {}) => { T[n] = { k: 7, ca: ramp(n, 0) || base(n), cb: ramp(n, 1) || base(n), p0: [ft, ...p0], p1, cc: cc || [0.06, 0.08, 0.1], rough: 0.6, ...x }; };
  fac("bld_white", 0, [7.2, 6.4, 4.0], [5.5, 1.3, 1.2, 0], s2l([70, 80, 92])); fac("bld_grey", 0, [3.4, 3.6, 1.6], [1.6, 1.3, 0.9, 0], s2l([60, 72, 86]));
  fac("bld_store", 0, [5.0, 9.0, 1.6], [4.0, 2.3, 0, 0], s2l([62, 76, 90])); fac("bld_apart", 0, [3.6, 2.9, 1.5], [1.9, 1.6, 0, 0], s2l([60, 70, 82]));
  fac("bld_nx", 0, [11.0, 7.0, 9.0], [0.9, 0.7, 1.0, 1.0], s2l([70, 86, 100])); fac("bld_factory", 0, [3.2, 3.9, 1.8], [1.8, 1.2, 0, 0], s2l([92, 104, 110]));
  fac("far_bld", 0, [3.2, 3.0, 1.0], [1.5, 1.2, 0, 0], s2l([116, 124, 132])); fac("far_bld2", 0, [3.0, 2.9, 1.0], [1.3, 1.2, 0, 0], s2l([124, 130, 138]));
  fac("bld_louver", 0, [0, 1, 0], [0, 0, 9.0, 0.6]);
  fac("bld_deck", 1, [0, 0, 0], [0, 0, 0, 0]); fac("bld_ramp", 2, [0, 0, 0], [0, 0, 0, 0]); fac("bld_fin", 3, [0, 0, 0], [0, 0, 0, 0], null, { rough: 0.4, metal: 0.15 });
  fac("bld_conv", 4, [0, 0, 0], [0, 0, 0, 0]); fac("bld_shed", 5, [0, 0, 0], [0, 0, 0, 0], null, { rough: 0.55, metal: 0.2, bump: 1 });
  T.fair_rib = { k: 8, p0: [0, 0, 0, 0], rough: 0.6, bump: 1 }; T.fair_panel = { k: 8, ca: ramp("fair_panel", 0), cb: ramp("fair_panel", 1), p0: [1, 0, 0, 0], rough: 0.5, bump: 1 };
  T.manhole_cover = { k: 11, rough: 0.5, metal: 0.6 }; T.grate_steel = { k: 12, rough: 0.6, metal: 0.5 };
  T.mesh_dark = { k: 13, ca: [0.0103, 0.0103, 0.0103], rough: 0.6, metal: 0.3 }; T.chainlink_green = { k: 13, ca: [0.0212, 0.1559, 0.0612], rough: 0.5 };
  T.tower_red = { k: 14, rough: 0.5 }; T.skid = { k: 16, rough: 0.55 };
  T.conc_raw = { k: 17, ca: ramp("conc_raw", 0), cb: ramp("conc_raw", 1), rough: 0.82, bump: 1, tx: CL };
  for (const n of ["bld_white", "bld_grey", "bld_store", "bld_apart", "bld_factory", "bld_nx"]) if (T[n]) T[n].tx = tx("white_plaster_02", 3, 3.0, 0.35, 0, 0.3);
  // signs: flat sheeting colours (bl_mats3)
  for (const [n, c] of [["sign_blue_f", [22, 66, 168]], ["sign_green_f", [20, 130, 74]], ["sign_white_f", [234, 236, 234]], ["sign_red_f", [205, 30, 34]], ["sign_black_f", [24, 26, 26]], ["sign_yellow_f", [240, 190, 40]]])
    flat(n, s2l(c), 0.34, 0);
  flat("sign_led", s2l([255, 120, 10]), 0.4, 0, { emissive: [1, 0.32, 0.02], ei: 2.4 });
  flat("bld_canopy", s2l([236, 118, 24]), 0.45); flat("bld_roof", null, 0.75);
  // signal lenses: emissive switched by the timeline (index.html)
  for (const n of Object.keys(MJ)) if (/^(lens_|ped_)/.test(n)) flat(n, base(n), 0.25, 0, { emissive: [0, 0, 0], ei: 0, lens: 1 });
  // everything else: the base / ramp colour as a flat colour with a little noise
  for (const n of Object.keys(MJ)) if (!T[n]) flat(n, base(n));
  return T;
}

export function lensColor(name) {
  if (/_g$/.test(name)) return name.startsWith("ped") ? [0.08, 0.9, 0.2] : [0.0, 0.94, 0.42];
  if (/_y$/.test(name)) return [1.0, 0.4, 0.0];
  return [1.0, 0.02, 0.01];
}

/** Every material of the page as [name, () => material], for the skill's shader_check.html (draws them one at a time). */
export async function shaderCheckList() {
  const MJ = await (await fetch("mats.json")).json(); const S = await (await fetch("scene.json")).json();
  const tex = await new THREE.TextureLoader().loadAsync("cover.png"); tex.colorSpace = THREE.NoColorSpace; L.uCover.value = tex; await loadTextures(null);
  L.uCoverBox.value.set(S.cover.x0, S.cover.y0, S.cover.x1, S.cover.y1);
  const T = materialTable(MJ); const list = Object.entries(T).map(([n, r]) => [n, () => procMaterial(n, r)]);
  list.push(["veh:paint", () => litMaterial(new THREE.MeshPhysicalMaterial({ color: 0x223344, clearcoat: 1 }), "car_paint-c")],
            ["veh:std", () => litMaterial(new THREE.MeshPhysicalMaterial({ color: 0x111111 }), "car_trim")]);
  return list;
}
