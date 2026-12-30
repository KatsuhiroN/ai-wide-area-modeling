// Sound for the viewer, all synthesized with the Web Audio API (no sound files):
//   engines   the nearest vehicles get a voice each: two detuned oscillators at the firing frequency (rpm from speed and a gear table),
//             a soft clipper and a low-pass that opens with the load, plus road noise; positional (PannerNode) with Doppler from the
//             relative speed along the line of sight
//   sirens    patrol cars in the chase: the slow rising and falling wail
//   squeal    band-passed noise and a wavering tone, from the tyre-smoke events of the chase and the lateral acceleration
//   knocks    a plastic knock where a delineator post is hit
//   BGM       a generated loop: four-on-the-floor kick, snare, hats, a bass line and minor chords (Am F C G), scheduled ahead of time
// The page calls update() every frame with the listener (camera) and the vehicles in world axes (three.js, metres).
const C_SOUND = 343;
export class Sound {
  constructor() { this.ctx = null; this.fx = false; this.bgm = false; this.vol = 0.5; this.voices = []; this.sirens = []; this.lastCam = null; this.bgmNext = 0; this.step = 0; this.timer = null; }
  init() {
    if (this.ctx) { if (this.ctx.state === "suspended") this.ctx.resume(); return; }
    const AC = window.AudioContext || window.webkitAudioContext; const ctx = this.ctx = new AC();
    this.master = ctx.createGain(); this.master.gain.value = this.gainOf(this.vol);
    const comp = ctx.createDynamicsCompressor(); comp.threshold.value = -14; comp.ratio.value = 4; this.master.connect(comp); comp.connect(ctx.destination);
    this.fxBus = ctx.createGain(); this.fxBus.gain.value = 0; this.fxBus.connect(this.master);
    this.bgmBus = ctx.createGain(); this.bgmBus.gain.value = 0; this.bgmBus.connect(this.master);
    const n = ctx.sampleRate * 2, b = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0); for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1; this.noiseBuf = b;
    this.shaper = (k) => { const c = new Float32Array(1024); for (let i = 0; i < 1024; i++) { const x = i / 511.5 - 1; c[i] = Math.tanh(k * x) / Math.tanh(k); } return c; };
    for (let i = 0; i < 5; i++) this.voices.push(this.engineVoice());
    for (let i = 0; i < 2; i++) this.sirens.push(this.sirenVoice());
    this.timer = setInterval(() => this.schedule(), 40);
  }
  gainOf(v) { return 1.2 * v * v; }                                         // the slider is squared: fine steps at low volume
  setVolume(v) { this.vol = v; if (this.ctx) this.master.gain.setTargetAtTime(this.gainOf(v), this.ctx.currentTime, 0.05); }
  setFx(on) { this.init(); this.fx = on; this.fxBus.gain.setTargetAtTime(on ? 1 : 0, this.ctx.currentTime, 0.08); }
  setBgm(on) { this.init(); this.bgm = on; this.bgmBus.gain.setTargetAtTime(on ? 0.6 : 0, this.ctx.currentTime, 0.1); if (on) this.bgmNext = Math.max(this.bgmNext, this.ctx.currentTime + 0.05); }
  active() { return this.ctx && (this.fx || this.bgm); }
  pause(p) { if (!this.ctx) return; if (p && this.ctx.state === "running") this.ctx.suspend(); if (!p && this.ctx.state === "suspended" && (this.fx || this.bgm)) this.ctx.resume(); }
  noise() { const s = this.ctx.createBufferSource(); s.buffer = this.noiseBuf; s.loop = true; s.loopStart = Math.random(); return s; }
  panner() { const p = this.ctx.createPanner(); p.panningModel = "equalpower"; p.distanceModel = "inverse"; p.refDistance = 5; p.rolloffFactor = 1.3; p.maxDistance = 600; p.connect(this.fxBus); return p; }
  engineVoice() {
    const c = this.ctx, v = { id: -1, out: c.createGain(), pan: this.panner() };
    v.o1 = c.createOscillator(); v.o1.type = "sawtooth"; v.o2 = c.createOscillator(); v.o2.type = "square"; v.o3 = c.createOscillator(); v.o3.type = "sawtooth";
    const g1 = c.createGain(); g1.gain.value = 0.5; const g2 = c.createGain(); g2.gain.value = 0.35; const g3 = c.createGain(); g3.gain.value = 0.25;
    const ws = c.createWaveShaper(); ws.curve = this.shaper(2.5); v.lp = c.createBiquadFilter(); v.lp.type = "lowpass"; v.lp.Q.value = 2;
    v.eng = c.createGain(); v.eng.gain.value = 0;
    v.o1.connect(g1).connect(ws); v.o2.connect(g2).connect(ws); v.o3.connect(g3).connect(ws); ws.connect(v.lp).connect(v.eng).connect(v.out);
    v.road = c.createGain(); v.road.gain.value = 0; const rn = this.noise(), rl = c.createBiquadFilter(); rl.type = "lowpass"; rl.frequency.value = 380; rn.connect(rl).connect(v.road).connect(v.out);
    v.sq = c.createGain(); v.sq.gain.value = 0; const sn = this.noise(), bp = c.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.value = 2300; bp.Q.value = 5;
    const st = c.createOscillator(); st.type = "sine"; st.frequency.value = 1050; const vib = c.createOscillator(); vib.frequency.value = 9; const vg = c.createGain(); vg.gain.value = 60; vib.connect(vg).connect(st.frequency);
    const stg = c.createGain(); stg.gain.value = 0.25; sn.connect(bp).connect(v.sq); st.connect(stg).connect(v.sq); v.sq.connect(v.out);
    v.out.gain.value = 0; v.out.connect(v.pan);
    for (const o of [v.o1, v.o2, v.o3, rn, sn, st, vib]) o.start();
    return v;
  }
  sirenVoice() {
    const c = this.ctx, s = { id: -1, out: c.createGain(), pan: this.panner() };
    s.o = c.createOscillator(); s.o.type = "triangle"; s.o2 = c.createOscillator(); s.o2.type = "square"; const g2 = c.createGain(); g2.gain.value = 0.12;
    const lp = c.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 2600; s.o.connect(lp); s.o2.connect(g2).connect(lp); lp.connect(s.out); s.out.gain.value = 0; s.out.connect(s.pan);
    s.o.start(); s.o2.start(); s.pan.refDistance = 9; return s;
  }
  knock(pos) {
    if (!this.fx) return; const c = this.ctx, t = c.currentTime, p = this.panner(); p.positionX.value = pos[0]; p.positionY.value = pos[1]; p.positionZ.value = pos[2];
    const n = this.noise(), bp = c.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.value = 900; bp.Q.value = 1.5; const g = c.createGain();
    g.gain.setValueAtTime(0.9, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.18); n.connect(bp).connect(g).connect(p); n.start(t); n.stop(t + 0.2);
    const o = c.createOscillator(); o.frequency.setValueAtTime(160, t); o.frequency.exponentialRampToValueAtTime(70, t + 0.12); const og = c.createGain();
    og.gain.setValueAtTime(0.8, t); og.gain.exponentialRampToValueAtTime(0.001, t + 0.16); o.connect(og).connect(p); o.start(t); o.stop(t + 0.2);
  }
  // listener: { pos: Vector3, fwd: Vector3, up: Vector3 }; cars: [{ id, kind, pos: [x,y,z], vel: [x,y,z], speed, slip, siren }], dt seconds
  update(L, cars, dt, time) {
    if (!this.ctx || !this.fx) return; const c = this.ctx, t = c.currentTime, li = c.listener;
    if (![L.pos.x, L.pos.y, L.pos.z, L.fwd.x, L.fwd.y, L.fwd.z].every(Number.isFinite)) return;
    cars = cars.filter(k => k.pos.every(Number.isFinite) && k.vel.every(Number.isFinite) && Number.isFinite(k.speed) && Number.isFinite(k.accel) && Number.isFinite(k.slip));
    if (li.positionX) { li.positionX.value = L.pos.x; li.positionY.value = L.pos.y; li.positionZ.value = L.pos.z; li.forwardX.value = L.fwd.x; li.forwardY.value = L.fwd.y; li.forwardZ.value = L.fwd.z; li.upX.value = L.up.x; li.upY.value = L.up.y; li.upZ.value = L.up.z; }
    else { li.setPosition(L.pos.x, L.pos.y, L.pos.z); li.setOrientation(L.fwd.x, L.fwd.y, L.fwd.z, L.up.x, L.up.y, L.up.z); }
    const lv = this.lastCam && dt > 0 ? [(L.pos.x - this.lastCam[0]) / dt, (L.pos.y - this.lastCam[1]) / dt, (L.pos.z - this.lastCam[2]) / dt] : [0, 0, 0];
    this.lastCam = [L.pos.x, L.pos.y, L.pos.z];
    const dop = (car) => { const dx = L.pos.x - car.pos[0], dy = L.pos.y - car.pos[1], dz = L.pos.z - car.pos[2], d = Math.hypot(dx, dy, dz) + 1e-3;
      const vr = ((car.vel[0] - lv[0]) * dx + (car.vel[1] - lv[1]) * dy + (car.vel[2] - lv[2]) * dz) / d; return Math.min(1.35, Math.max(0.75, C_SOUND / (C_SOUND - vr))); };
    const dist = (car) => Math.hypot(L.pos.x - car.pos[0], L.pos.y - car.pos[1], L.pos.z - car.pos[2]);
    // engines: the nearest five (a voice keeps its car while that car stays among the nearest seven)
    const ranked = cars.map(k => [dist(k), k]).sort((a, b) => a[0] - b[0]); const near5 = ranked.slice(0, 5).map(r => r[1]), near7 = new Set(ranked.slice(0, 7).map(r => r[1].id));
    const taken = new Set(this.voices.filter(v => near7.has(v.id)).map(v => v.id));
    for (const v of this.voices) if (!near7.has(v.id)) { const nx = near5.find(k => !taken.has(k.id)); v.id = nx ? nx.id : -1; if (nx) taken.add(nx.id); v.out.gain.setValueAtTime(0, t); }
    for (const v of this.voices) {
      const car = cars.find(k => k.id === v.id); if (!car) { v.out.gain.setTargetAtTime(0, t, 0.05); continue; }
      const P = v.pan; P.positionX.setTargetAtTime(car.pos[0], t, 0.02); P.positionY.setTargetAtTime(car.pos[1], t, 0.02); P.positionZ.setTargetAtTime(car.pos[2], t, 0.02);
      const truck = /^(box|dump|flat)/.test(car.kind), hero = car.hero, kmh = car.speed * 3.6;
      const gears = truck ? [0, 18, 34, 52, 75, 200] : [0, 30, 55, 85, 120, 170, 400]; let g = 1; while (g < gears.length - 1 && kmh > gears[g]) g++;
      const fr = (kmh - gears[g - 1]) / (gears[g] - gears[g - 1]); const rpm = (truck ? 650 : 850) + (truck ? 1500 : (hero ? 5200 : 3000)) * Math.min(1, Math.max(0, kmh < 3 ? 0 : 0.25 + 0.75 * fr));
      const fire = rpm / 60 * (hero ? 3 : 2) * dop(car);                          // firing frequency: 6 or 4 cylinders
      v.o1.frequency.setTargetAtTime(fire, t, 0.04); v.o2.frequency.setTargetAtTime(fire * 0.5, t, 0.04); v.o3.frequency.setTargetAtTime(fire * 1.007, t, 0.04);
      const load = Math.min(1, car.accel > 0 ? 0.4 + car.accel / 4 : 0.3);
      v.lp.frequency.setTargetAtTime((truck ? 260 : 380) + load * (hero ? 2400 : 1300), t, 0.05);
      v.eng.gain.setTargetAtTime((truck ? 0.5 : 0.32) * (hero ? 1.5 : 1) * (0.5 + 0.5 * load), t, 0.05);
      v.road.gain.setTargetAtTime(Math.min(1.2, car.speed / 25) * 0.6, t, 0.1);
      v.sq.gain.setTargetAtTime(Math.min(1, car.slip) * 0.9, t, 0.03);
      v.out.gain.setTargetAtTime(1, t, 0.08);
    }
    // sirens: the patrol cars
    const cops = cars.filter(k => k.siren);
    this.sirens.forEach((s, i) => { const car = cops[i]; if (!car) { s.out.gain.setTargetAtTime(0, t, 0.1); return; }
      s.pan.positionX.setTargetAtTime(car.pos[0], t, 0.02); s.pan.positionY.setTargetAtTime(car.pos[1], t, 0.02); s.pan.positionZ.setTargetAtTime(car.pos[2], t, 0.02);
      const ph = ((time + i * 1.3) % 3.4) / 3.4, w = ph < 0.55 ? Math.sin(ph / 0.55 * Math.PI / 2) : Math.cos((ph - 0.55) / 0.45 * Math.PI / 2);   // slow rise, slower fall
      const f = (450 + 470 * w) * dop(car); s.o.frequency.setTargetAtTime(f, t, 0.02); s.o2.frequency.setTargetAtTime(f, t, 0.02); s.out.gain.setTargetAtTime(0.5, t, 0.1); });
  }
  // ---------------------------------------------------------------------------------------------------- BGM
  schedule() {
    if (!this.ctx || !this.bgm || this.ctx.state !== "running") return;
    const c = this.ctx, spb = 60 / 128 / 4; if (this.bgmNext < c.currentTime) this.bgmNext = c.currentTime + 0.05;
    while (this.bgmNext < c.currentTime + 0.25) { this.note(this.step, this.bgmNext); this.bgmNext += spb; this.step = (this.step + 1) % 256; }
  }
  note(step, t) {
    const c = this.ctx, out = this.bgmBus, s16 = step % 16, bar = Math.floor(step / 16) % 8, sec = Math.floor(step / 128);   // 8 bars, two sections
    const CH = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]; const ch = CH[Math.floor(bar / 2) % 4]; const hz = (m) => 440 * Math.pow(2, (m - 69) / 12);
    const env = (node, a, peak, d) => { node.gain.setValueAtTime(0.0001, t); node.gain.exponentialRampToValueAtTime(peak, t + a); node.gain.exponentialRampToValueAtTime(0.0001, t + a + d); };
    if (s16 % 4 === 0 || (sec === 1 && s16 === 14)) {                           // kick
      const o = c.createOscillator(), g = c.createGain(); o.frequency.setValueAtTime(150, t); o.frequency.exponentialRampToValueAtTime(42, t + 0.12); env(g, 0.002, 1.0, 0.28); o.connect(g).connect(out); o.start(t); o.stop(t + 0.32);
    }
    if (s16 === 4 || s16 === 12) {                                              // snare
      const n = this.noise(), hp = c.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 1400; const g = c.createGain(); env(g, 0.002, 0.55, 0.16); n.connect(hp).connect(g).connect(out); n.start(t); n.stop(t + 0.2);
      const o = c.createOscillator(), og = c.createGain(); o.frequency.value = 190; env(og, 0.002, 0.35, 0.07); o.connect(og).connect(out); o.start(t); o.stop(t + 0.1);
    }
    { const n = this.noise(), hp = c.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 7500; const g = c.createGain(); const open = s16 % 4 === 2;   // hats
      env(g, 0.001, open ? 0.22 : 0.08, open ? 0.12 : 0.03); n.connect(hp).connect(g).connect(out); n.start(t); n.stop(t + 0.16); }
    if (s16 % 2 === 0) {                                                        // bass: root, octave jumps on the off-beats
      const m = ch[0] - 24 + ((s16 % 8 === 6) ? 12 : 0) + (s16 === 14 && bar % 2 === 1 ? 7 : 0);
      const o = c.createOscillator(); o.type = "sawtooth"; o.frequency.value = hz(m); const lp = c.createBiquadFilter(); lp.type = "lowpass"; lp.Q.value = 6;
      lp.frequency.setValueAtTime(900, t); lp.frequency.exponentialRampToValueAtTime(160, t + 0.16); const g = c.createGain(); env(g, 0.004, 0.5, 0.17);
      o.connect(lp).connect(g).connect(out); o.start(t); o.stop(t + 0.22);
    }
    if ([0, 3, 6, 10, 12].includes(s16) && (sec === 1 || bar % 2 === 1)) {     // stabs: the chord, detuned saws
      for (const m of ch) for (const det of [-6, 7]) { const o = c.createOscillator(); o.type = "sawtooth"; o.frequency.value = hz(m + 12); o.detune.value = det;
        const lp = c.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 2200; const g = c.createGain(); env(g, 0.003, 0.05, 0.14); o.connect(lp).connect(g).connect(out); o.start(t); o.stop(t + 0.2); }
    }
    if (s16 === 0 && bar % 2 === 0) {                                           // pad under two bars
      const dur = spb16(c) * 32;
      for (const m of ch) { const o = c.createOscillator(); o.type = "sawtooth"; o.frequency.value = hz(m); o.detune.value = (Math.random() - 0.5) * 14; const lp = c.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 700;
        const g = c.createGain(); g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.045, t + 0.6); g.gain.setValueAtTime(0.045, t + dur - 0.5); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        o.connect(lp).connect(g).connect(out); o.start(t); o.stop(t + dur + 0.05); }
    }
  }
}
const spb16 = () => 60 / 128 / 4;
