"""stems -> chase/snd/mix.wav (48 kHz stereo).  Levels of the effects against the music, gentle ducking of the music under loud effects, soft limiter"""
import numpy as np, wave; from scipy.signal import butter, sosfilt
SR = 48000; L = lambda n: np.load("chase/snd/%s.npy" % n).astype(np.float64); S = {n: L(n) for n in ("eng", "tyre", "sir", "traf", "fx", "amb", "music")}; n = min(len(v) for v in S.values()); S = {k: v[:n] for k, v in S.items()}; G = dict(eng=.50, tyre=1.55, sir=.27, traf=1.0, fx=.50, amb=.9, music=.62)
F = sum(S[k] * G[k] for k in S if k != "music"); e = np.sqrt(sosfilt(butter(1, 5 / (SR / 2), output="sos"), (F ** 2).mean(1)).clip(0)); duck = 1 / (1 + (e / .26) ** 2 * .45); M = S["music"] * G["music"] * duck[:, None]; X = F + M; X = sosfilt(butter(2, 28 / (SR / 2), "high", output="sos"), X, axis=0); X = np.tanh(X * .78) * .92
T = 52.5 + 1.5; X = X[:int(T * SR)]; X[-int(.4 * SR):] *= np.linspace(1, 0, int(.4 * SR))[:, None]; db = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
import sys; sys.path[:0] = ["chase", "tools"]; import shots as SH; f = 0
for sh in SH.S: a, b = int(f / 24 * SR), int((f + sh["n"]) / 24 * SR); print("%-9s mix %.1f  music %.1f  effects %.1f | " % (sh["name"], db(X[a:b]), db(M[a:b]), db(F[a:b])) + " ".join("%s %.0f" % (k, db(S[k][a:b] * G[k])) for k in G if k != "music")); f += sh["n"]
with wave.open("chase/snd/mix.wav", "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((X.clip(-1, 1) * 32767).astype("<i2").tobytes())
