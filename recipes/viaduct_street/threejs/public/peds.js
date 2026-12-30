// Pedestrians: jointed figures (hips, chest, head, hair, arms, legs, shoes, skirt, backpack), one InstancedMesh per body part, so all of
// them cost a handful of draw calls. Tracks come from peds.json (web/export_peds.py): x, y, z, yaw every dt seconds per clip.
// The walk cycle is driven by the distance walked (no foot sliding at any speed); standing figures shift their weight and look around.
// Model axes: x, y on the ground, z up (the meshes are children of the scene's model-axes group). Part geometry hangs from its joint.
import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

function rngOf(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const pick = (R, a) => a[Math.floor(R() * a.length)];
const srgb = (h) => new THREE.Color(h);                  // Color(hex) converts sRGB -> linear

// a limb: lathe along -Z from the joint, radius r0 at the joint to r1 at the far end, rounded ends
function limb(r0, r1, len, seg = 10) {
  const pts = []; const n = 6;
  for (let i = 0; i <= n; i++) { const a = i / n * Math.PI / 2; pts.push(new THREE.Vector2(r0 * Math.sin(a), r0 * Math.cos(a))); }
  for (let i = 1; i <= n; i++) { const a = Math.PI / 2 + i / n * Math.PI / 2; pts.push(new THREE.Vector2(r1 * Math.sin(a), -len + r1 * Math.cos(a))); }
  const g = new THREE.LatheGeometry(pts, seg); g.rotateX(Math.PI / 2); return g;   // lathe axis Y -> Z; the profile runs from +r0 down to -len - r1
}
function lathe(profile, seg = 14, sx = 1, sy = 1) {      // profile: [radius, z] bottom to top, axis +Z
  const g = new THREE.LatheGeometry(profile.map(([r, z]) => new THREE.Vector2(r, z)), seg); g.rotateX(Math.PI / 2); g.scale(sx, sy, 1); return g;
}
function partGeometries() {
  const G = {};
  G.hips = lathe([[0.001, -0.07], [0.12, -0.06], [0.165, 0.0], [0.17, 0.08], [0.155, 0.15]], 14, 0.66, 1);
  G.chest = lathe([[0.145, 0.0], [0.15, 0.1], [0.175, 0.24], [0.185, 0.33], [0.17, 0.38], [0.11, 0.42], [0.05, 0.44], [0.001, 0.445]], 14, 0.62, 1);
  const head = new THREE.SphereGeometry(0.105, 16, 12); head.scale(0.98, 0.84, 1.12); head.translate(0.008, 0, 0.145);
  const neck = new THREE.CylinderGeometry(0.045, 0.05, 0.09, 10); neck.rotateX(Math.PI / 2); neck.translate(0, 0, 0.03);
  const nose = new THREE.BoxGeometry(0.03, 0.022, 0.035); nose.translate(0.105, 0, 0.13);
  G.head = mergeGeometries([head, neck, nose]);
  const hair = new THREE.SphereGeometry(0.114, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.5); hair.rotateX(Math.PI / 2); hair.rotateY(-0.62); hair.scale(1.0, 0.88, 1.1); hair.translate(-0.006, 0, 0.152);
  G.hair = hair;
  const long = new THREE.BoxGeometry(0.07, 0.19, 0.24); long.translate(-0.085, 0, 0.09); G.hairLong = long;
  G.armU = limb(0.047, 0.04, 0.29); const fore = limb(0.039, 0.032, 0.24); const hand = new THREE.SphereGeometry(0.04, 8, 6); hand.scale(0.7, 1, 1.4); hand.translate(0, 0, -0.29);
  G.armL = mergeGeometries([fore, hand]);
  G.thigh = limb(0.08, 0.058, 0.44); G.shin = limb(0.056, 0.04, 0.42);
  const shoe = new THREE.BoxGeometry(0.255, 0.092, 0.075, 2, 1, 1); shoe.translate(0.055, 0, -0.025); G.foot = shoe;
  const sk = new THREE.CylinderGeometry(0.15, 0.25, 0.44, 16, 1, true); sk.rotateX(Math.PI / 2); sk.scale(0.75, 1, 1); sk.translate(0, 0, -0.1); G.skirt = sk;
  const bag = new THREE.BoxGeometry(0.13, 0.27, 0.34); bag.translate(-0.15, 0, 0.22); G.bag = bag;
  for (const k of Object.keys(G)) { if (G[k].attributes.uv) G[k].deleteAttribute("uv"); G[k].computeBoundingSphere(); }
  return G;
}
// one entry per instanced part: [name, geometry key, how many per figure]
const PARTS = [["hips", "hips", 1], ["chest", "chest", 1], ["head", "head", 1], ["hair", "hair", 1], ["hairLong", "hairLong", 1], ["armU", "armU", 2], ["armL", "armL", 2],
               ["thigh", "thigh", 2], ["shin", "shin", 2], ["foot", "foot", 2], ["skirt", "skirt", 1], ["bag", "bag", 1]];
const TOPS = ["#e9e9e4", "#f4f2ec", "#20283a", "#1b1b1d", "#6f747a", "#c8b89a", "#8fb2d8", "#d9a6b0", "#5e6b45", "#9c2f2f", "#3d5a80", "#b5651d", "#d8d2c0"];
const BOTTOMS = ["#1f2a44", "#232326", "#2f3a52", "#c3b08f", "#55585d", "#3a3a3c", "#6b5d4f"];
const SHOES = ["#efefea", "#1a1a1a", "#4a3324", "#7d7f84", "#202020"];
const SKIN = ["#e8c4a8", "#dfb898", "#d2a888", "#f0cfb6", "#c99a7a"];
const HAIR = ["#141210", "#1d1712", "#2e2218", "#3b2a1c", "#4d3a2a", "#7a7a78"];

export class Pedestrians {
  constructor(parent, data, makeMaterial, castShadow) {
    this.data = data; this.G = partGeometries(); this.meshes = {}; this.clip = null; this.n = 0;
    const max = Math.max(...Object.values(data).map(c => c.peds.length));
    const mat = makeMaterial(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.82, side: THREE.DoubleSide }), "ped");
    for (const [name, gk, per] of PARTS) {
      const im = new THREE.InstancedMesh(this.G[gk], mat, max * per); im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      im.castShadow = castShadow; im.receiveShadow = true; im.frustumCulled = false; im.count = 0; parent.add(im); this.meshes[name] = im;
    }
    this.figs = {};
    for (const [clip, c] of Object.entries(data)) this.figs[clip] = c.peds.map(p => this.figure(p, c));
    this.M = new THREE.Matrix4(); this.T = new THREE.Matrix4(); this.R = new THREE.Matrix4(); this.tmp = new THREE.Matrix4(); this.zero = new THREE.Matrix4().makeScale(0, 0, 0);
  }
  figure(p, c) {
    const R = rngOf(p.seed); const fem = R() < 0.48, kid = R() < 0.06;
    const h = kid ? 1.15 + R() * 0.2 : (fem ? 1.52 + R() * 0.16 : 1.63 + R() * 0.17);
    const f = { k: h / 1.7, build: fem ? 0.92 + R() * 0.1 : 1.0 + R() * 0.12, top: srgb(pick(R, TOPS)), bottom: srgb(pick(R, BOTTOMS)), shoe: srgb(pick(R, SHOES)),
      skin: srgb(pick(R, SKIN)), hair: srgb(pick(R, HAIR)), skirt: fem && R() < 0.35, long: fem && R() < 0.6, bag: R() < 0.3, sleeve: R() < 0.55, ph: R() * 6.28,
      look: R() * 6.28, kind: p.kind, tr: Float32Array.from(p.tr), n: c.n, dt: c.dt };
    if (f.skirt) f.skirtCol = srgb(pick(R, ["#2b2b30", "#5a4a6a", "#c9b79c", "#1f2a44", "#7a3b3b", "#e5e0d5"]));
    if (f.bag) f.bagCol = srgb(pick(R, ["#1a1a1a", "#2f3b52", "#5a3d2b", "#6d6d6d"]));
    // cumulative distance along the track: the gait phase
    const n = f.n, d = new Float32Array(n); for (let i = 1; i < n; i++) { const o = i * 4, q = o - 4; d[i] = d[i - 1] + Math.hypot(f.tr[o] - f.tr[q], f.tr[o + 1] - f.tr[q + 1]); } f.dist = d;
    return f;
  }
  setClip(clip) {
    if (clip === this.clip) return; this.clip = clip; const figs = this.figs[clip] || []; this.n = figs.length;
    for (const [name, , per] of PARTS) {
      const im = this.meshes[name]; im.count = figs.length * per;
      figs.forEach((f, i) => { for (let s = 0; s < per; s++) im.setColorAt(i * per + s, this.colorOf(name, f, s)); });
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
    }
  }
  colorOf(name, f) {
    switch (name) {
      case "hips": return f.skirt ? f.skirtCol : f.bottom; case "chest": return f.top; case "head": return f.skin; case "hair": case "hairLong": return f.hair;
      case "armU": return f.top; case "armL": return f.sleeve ? f.top : f.skin; case "thigh": case "shin": return f.skirt ? f.skin.clone().multiplyScalar(0.8) : f.bottom;
      case "foot": return f.shoe; case "skirt": return f.skirtCol || f.bottom; case "bag": return f.bagCol || f.top; default: return f.top;
    }
  }
  set(name, i, m) { this.meshes[name].setMatrixAt(i, m); }
  update(t, visible) {
    for (const im of Object.values(this.meshes)) im.visible = visible;
    if (!visible || !this.clip) return;
    const figs = this.figs[this.clip], M = this.M, T = this.T, R = this.R;
    const mul = (a, ...ops) => { const r = a.clone(); for (const o of ops) r.multiply(o); return r; };
    const tr = (x, y, z) => new THREE.Matrix4().makeTranslation(x, y, z), rx = (a) => new THREE.Matrix4().makeRotationX(a), ry = (a) => new THREE.Matrix4().makeRotationY(a), rz = (a) => new THREE.Matrix4().makeRotationZ(a);
    figs.forEach((f, i) => {
      const u = Math.min(Math.max(t / f.dt, 0), f.n - 1.001), i0 = Math.floor(u), w = u - i0, o0 = i0 * 4, o1 = o0 + 4, P = f.tr;
      const x = P[o0] + (P[o1] - P[o0]) * w, y = P[o0 + 1] + (P[o1 + 1] - P[o0 + 1]) * w, z = P[o0 + 2] + (P[o1 + 2] - P[o0 + 2]) * w, yaw = P[o0 + 3] + (P[o1 + 3] - P[o0 + 3]) * w;
      const d = f.dist[i0] + (f.dist[i0 + 1] - f.dist[i0]) * w, sp = (f.dist[i0 + 1] - f.dist[i0]) / f.dt;
      const a = Math.min(1, sp / 1.0);                                     // 0 standing .. 1 walking
      const ph = d / (1.32 * f.k) * Math.PI * 2 + f.ph, s = Math.sin(ph), c = Math.cos(ph);
      const idle = (1 - a), sway = idle * 0.02 * Math.sin(t * 0.9 + f.ph);
      const bob = a * 0.022 * Math.cos(2 * ph) - a * 0.012;
      const root = new THREE.Matrix4().makeTranslation(x, y, z).multiply(rz(yaw)).multiply(new THREE.Matrix4().makeScale(f.k, f.k, f.k));
      const pelvis = mul(root, tr(0, a * 0.018 * s + sway, 0.92 + bob), rz(a * 0.12 * s));
      const B = new THREE.Matrix4().makeScale(1, f.build, 1);
      this.set("hips", i, mul(pelvis, B));
      const chest = mul(pelvis, tr(0, 0, 0.12), rz(-a * 0.2 * s), ry(0.05 * a + idle * 0.015 * Math.sin(t * 0.7 + f.ph)));
      this.set("chest", i, mul(chest, B));
      const look = f.kind === "walk" ? 0 : idle * 0.45 * Math.sin(t * 0.33 + f.look);
      const head = mul(chest, tr(0.01, 0, 0.42), rz(look + a * 0.15 * s), ry(-0.04));
      this.set("head", i, head); this.set("hair", i, head); this.set("hairLong", i, f.long ? head : this.zero);
      this.set("skirt", i, f.skirt ? mul(pelvis, B) : this.zero); this.set("bag", i, f.bag ? chest : this.zero);
      for (let side = 0; side < 2; side++) {
        const sg = side === 0 ? 1 : -1, q = side === 0 ? 1 : -1;            // left leg leads with sin(ph); the right is half a cycle later
        const sw = q * s, cw = q * c;
        const thA = a * 0.42 * sw, knee = 0.06 + a * (0.12 + 0.62 * Math.max(0, cw) ** 1.4), toe = a * 0.25 * Math.max(0, -sw) * Math.max(0, -cw);
        const thigh = mul(pelvis, tr(0, sg * 0.092 * f.build, 0), ry(-thA), rx(sg * 0.02));
        const shin = mul(thigh, tr(0, 0, -0.44), ry(knee));
        const foot = mul(shin, tr(0, 0, -0.42), ry(thA - knee + toe));
        this.set("thigh", i * 2 + side, thigh); this.set("shin", i * 2 + side, shin); this.set("foot", i * 2 + side, foot);
        const arm = a * 0.3 * -sw + idle * 0.02, elbow = 0.12 + a * (0.1 + 0.22 * Math.max(0, -sw));
        const armU = mul(chest, tr(-0.01, sg * 0.185 * f.build, 0.36), ry(-arm), rx(sg * (0.07 + (f.bag ? 0.04 : 0))));
        const armL = mul(armU, tr(0, 0, -0.29), ry(-elbow));
        this.set("armU", i * 2 + side, armU); this.set("armL", i * 2 + side, armL);
      }
    });
    for (const im of Object.values(this.meshes)) im.instanceMatrix.needsUpdate = true;
  }
}
