"""How the buildings are out of true (measured on the cloud): lean of the long walls, sag of the head rails, floors and ceilings."""
import numpy as np
def tab(xs, ys): xs, ys = np.array(xs, float), np.array(ys, float); return lambda x: np.interp(x, xs, ys)
# lean across the building (dy): value at z 0.4 and at z 2.6 for the three long walls of the west building
Y0L, Y0H = tab([0, 2.7, 4.6, 6.4, 8.2, 10, 13.7, 19], [.02, -.02, -.045, -.004, -.006, -.015, -.040, -.02]), tab([0, 2.7, 4.6, 6.4, 8.2, 10, 13.7, 19, 22], [.02, .035, .045, .035, .034, .018, .026, .01, 0])
Y1L, Y1H = tab([0, 2.7, 4.6, 6.4, 8.2, 10, 11.9, 13.7, 15.5], [0, .044, -.003, .016, .008, .006, .016, -.028, .025]), tab([0, 2.7, 4.6, 6.4, 8.2, 10, 11.9, 13.7, 15.5, 20], [0, .003, .002, .014, .016, .05, .054, .028, .042, .01])
Y8L, Y8H = tab([0, 2.8, 4.6, 6.4, 8.2, 10, 11.8, 13.6, 15.5, 20, 21.8, 26.4], [-.016, -.02, .006, .025, .042, .034, .018, .05, .01, 0, .015, .01]), tab([0, 2.8, 4.6, 6.4, 8.2, 10, 11.8, 13.6, 15.5, 20, 21.8, 26.4], [0, -.01, -.01, -.035, -.014, 0, .015, .03, .045, .02, -.03, 0])
def lean(P):
    """dy of the west building at points P"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; t = np.clip((z - 0.4) / 2.2, -0.3, 1.1); a = Y0L(x) + (Y0H(x) - Y0L(x)) * t; b = Y1L(x) + (Y1H(x) - Y1L(x)) * t; c = Y8L(x) + (Y8H(x) - Y8L(x)) * t
    return np.where(y < 1.83, a + (b - a) * np.clip(y / 1.83, 0, 1), b + (c - b) * np.clip((y - 1.83) / 6.37, 0, 1))
# head rails: measured top minus the height written in the data
S8 = tab([0, 2.8, 3.7, 4.6, 6.4, 8.2, 9.9, 12, 15.3, 17.4, 19.9, 21.7, 25.3, 26.4], [.04, .04, .03, 0, -.02, -.02, .035, .02, .05, .04, .05, .09, .11, .11])
def wall(P, w, sag=True):
    P = np.array(P, float); sh = P.shape; P = P.reshape(-1, 3)
    if w.bld == "W":
        P[:, 1] += lean(P)
        if w.name == "w_x10": k = np.clip((P[:, 2] - 2.40) / .08, 0, 1); q = np.sin(np.pi * np.clip((P[:, 1] - 1.9) / 6.23, 0, 1)); P[:, 0] -= .19 * q * k; P[:, 2] += (.04 + .09 * q) * k * np.clip((3.05 - P[:, 2]) / .45, 0, 1)      # beam between the class rooms: bulges to the west, sits higher in the middle
        if sag and w.name == "w_yard": P[:, 2] += S8(P[:, 0]) * np.clip((P[:, 2] - 1.2) / 0.7, 0, 1) * np.clip((3.6 - P[:, 2]) / 0.6, 0, 1)
    return P.reshape(sh)
# floors and ceilings (z)
def bil(xs, ys, Z):
    xs, ys, Z = np.array(xs, float), np.array(ys, float), np.array(Z, float)
    def f(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2); j = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2); u = np.clip((x - xs[i]) / (xs[i + 1] - xs[i]), 0, 1); v = np.clip((y - ys[j]) / (ys[j + 1] - ys[j]), 0, 1)
        return (Z[j, i] * (1 - u) + Z[j, i + 1] * u) * (1 - v) + (Z[j + 1, i] * (1 - u) + Z[j + 1, i + 1] * u) * v
    return f
XA = [3.6, 5, 6.4, 7.8, 9.2, 10.6, 12, 13.4, 14.8, 16.2]
floorW = bil(XA + [17.9, 19.9, 20.9], [2.8, 4.2, 5.8, 7.2], [[0, .02, .02, .02, .01, -.01, -.01, -.01, -.01, -.02, -.02, 0, .0], [0, .03, .04, .03, .02, .01, .02, .02, .01, -.01, -.01, .01, .01], [0, .02, .03, .02, .02, .02, .04, .02, .01, 0, -.01, 0, 0], [-.02, -.03, -.04, -.07, -.03, -.03, -.05, -.03, -.02, -.02, -.04, -.02, -.01]])
floorC = bil([3, 5, 9.2, 12, 14.8, 16.2, 17.6, 20.4], [0.5, 1.4], [[-.05, -.02, -.07, -.04, -.06, -.07, -.09, -.05], [-.03, -.01, 0, -.02, -.03, -.03, -.05, -.05]])
ceilW = bil(XA, [2.8, 4.2, 5.8, 7.2], [[3.07, 3.03, 3.04, 3.06, 3.10, 3.10, 3.09, 3.08, 3.07, 3.08], [3.05, 3.01, 3.0, 3.01, 3.04, 3.07, 3.05, 3.05, 3.05, 3.06], [3.04, 2.99, 2.97, 2.98, 3.01, 3.04, 3.02, 3.02, 3.03, 3.03], [3.03, 2.97, 2.95, 2.96, 2.99, 3.01, 3.01, 3.01, 3.02, 3.03]])
ceilC = bil([3, 5.8, 9, 12.2, 15.4, 20.2], [0.6, 1.2], [[3.03, 3.03, 3.10, 3.10, 3.09, 3.05], [3.05, 3.06, 3.13, 3.11, 3.10, 3.07]])
floorE = bil([32.4, 33.6, 34.8, 36, 37.2, 38.4], [1.8, 3.2, 4.6, 6, 7.4], [[-.19, -.21, -.23, -.23, -.21, -.22], [-.16, -.17, -.21, -.19, -.20, -.22], [-.16, -.17, -.19, -.20, -.20, -.22], [-.17, -.18, -.20, -.21, -.20, -.23], [-.18, -.19, -.21, -.21, -.21, -.22]])
# eaves of the west building (underside), sag of the roof edge
eaveW = tab([-0.7, 0, 4, 9, 14, 20, 26.9], [3.32, 3.30, 3.16, 3.10, 3.14, 3.19, 3.22])
