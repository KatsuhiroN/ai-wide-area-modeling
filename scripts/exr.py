r"""OpenEXR photos, read directly: no copies in another format.  Pillow cannot read EXR and the OpenCV of pip often cannot either, so this uses
OpenImageIO (python -m pip install OpenImageIO; Blender's own Python has it).  Only needed when there are such photos.

  import exr
  im = exr.open_image(path)      # like PIL.Image.open, for every format; EXR comes as 8-bit sRGB
  a = exr.imread(path)           # like cv2.imread: 8 bits, B G R, or None

Colours as in Spirula Studio: EXR holds linear light, its header may name the primaries; both can be overruled by the settings of the training run
(config.json: image_color_is_linear, image_color_gamut, image_color_transfer).  So the photos look like the splats drawn beside them.
Project() passes them on to every tool; the sets that cmp_set.py and views.py write carry them along ("exr" of a camera).
--exposure STOPS (setup_project.py, photos.py) shows photos brighter that were developed dark.  The files are never changed.
"""
import os, sys, json, numpy as np
PRIMARIES = {"Rec.709": (.640, .330, .300, .600, .150, .060, .3127, .3290), "ACES2065-1": (.7347, .2653, 0, 1, .0001, -.0770, .32168, .33767), "ACEScg": (.713, .293, .165, .830, .128, .044, .32168, .33767),
             "Rec.2020": (.708, .292, .170, .797, .131, .046, .3127, .3290), "AdobeRGB": (.640, .330, .210, .710, .150, .060, .3127, .3290), "ProPhotoRGB": (.7347, .2653, .1596, .8404, .0366, .0001, .3457, .3585),
             "DCI-P3": (.680, .320, .265, .690, .150, .060, .314, .351)}
TO_709 = {"ACES2065-1": (2.5247180476, -1.1325619434, -.3921561044, -.2776344819, 1.3709123773, -.0932778953, -.0165202369, -.1479259606, 1.1644461975),
          "ACEScg": (1.7072552160, -.6200352595, -.0872199564, -.1311566587, 1.1391010566, -.0079443978, -.0245499075, -.1248045805, 1.1493544880),
          "Rec.2020": (1.6604910021, -.5876411388, -.0728498633, -.1245504745, 1.1328998971, -.0083494226, -.0181507634, -.1005788980, 1.1187296614),
          "AdobeRGB": (1.3983671735, -.3983451225, .0000054016, -.0000103176, .9999916496, -.0000039459, -.0000003709, -.0429269510, 1.0429319656),
          "ProPhotoRGB": (2.0343675435, -.7276344742, -.3067330693, -.2288267982, 1.2317533962, -.0029265980, -.0085584243, -.1532682035, 1.1618266279),
          "DCI-P3": (1.1548337042, -.1451763523, -.0096573518, -.0393300117, 1.0378282998, .0015017119, -.0184786235, -.0689101110, 1.0873887345)}

def is_exr(path): return bool(path) and path.lower().endswith(".exr")

def settings(config=None, stops=0.0):
    """what a training run says about its photos; None = as the file says"""
    c = config or {}; name = lambda k: c.get(k) if c.get(k) not in ("", "none") else None; lin = c.get("image_color_is_linear")
    if name("image_color_gamut") not in {None, *PRIMARIES}: sys.exit("unknown image_color_gamut: %s" % c["image_color_gamut"])
    return dict(linear=lin if isinstance(lin, bool) else None, gamut=name("image_color_gamut"), curve=name("image_color_transfer") or "srgb", stops=float(stops))

def use(what):
    """settings for every photo opened after this, also in processes started from here.  what: settings, or a list of cameras that carry them"""
    if isinstance(what, list): what = next((c["exr"] for c in what if c.get("exr")), None)
    if what: os.environ["AWAM_EXR"] = json.dumps(what)
def current(): return json.loads(os.environ["AWAM_EXR"]) if os.environ.get("AWAM_EXR") else settings()

def need():
    try: import OpenImageIO; return OpenImageIO
    except ImportError: sys.exit("the photos are OpenEXR files: reading them needs OpenImageIO.  %s -m pip install OpenImageIO" % sys.executable)

def load(path):
    """-> (float32 picture h x w x 3 of the display window, the 8 numbers of the primaries or None): the values of the file, untouched"""
    o = need(); i = 0; first = o.ImageBuf(path); n = first.nsubimages
    if first.has_error or not n: raise ValueError(first.geterror() or "not a picture")
    for i in range(n):                                                                             # the first part with colours; not depth or ID
        b = o.ImageBuf(path, i, 0); h = b.spec(); ch = list(h.channelnames); tops = [c[:-1] for c in ch if c.rpartition(".")[2] == "R"]; full = [t for t in tops if all(t + c in ch for c in "RGB")]
        if len(full) > 1 and "" not in full: raise ValueError("several layers (%s): write one of them to its own file" % ", ".join(t[:-1] for t in full))
        t = "" if "" in full else full[0] if full else None; k = [ch.index(t + c) for c in "RGB"] if full else [ch.index("Y")] * 3 if "Y" in ch else [0] * 3 if len(ch) == 1 and n == 1 else None
        if k is None: continue
        p = b.get_pixels(o.FLOAT, o.ROI(h.x, h.x + h.width, h.y, h.y + h.height))
        if b.has_error or p is None: raise ValueError(b.geterror() or "damaged")
        W, H, x, y = h.full_width, h.full_height, h.x - h.full_x, h.y - h.full_y; p = p[..., k]
        if (W, H, x, y) != (h.width, h.height, 0, 0):                                              # data window: other pixels stay black, what lies outside is cut off
            a = np.zeros((H, W, 3), np.float32); x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + h.width, W), min(y + h.height, H)
            if x1 > x0 and y1 > y0: a[y0:y1, x0:x1] = p[y0 - y:y1 - y, x0 - x:x1 - x]
            p = a
        c = h.getattribute("chromaticities"); return p, None if c is None else [float(v) for v in c]
    raise ValueError("no colour channels")

def save(path, a, primaries=None):
    """float picture in the values of its source -> half float EXR (DWAB, no visible loss, a tenth of the size)"""
    o = need(); h = o.ImageSpec(a.shape[1], a.shape[0], 3, o.HALF); h.channelnames = ("R", "G", "B"); h.attribute("compression", "dwab:45")
    if primaries: h.attribute("chromaticities", o.TypeDesc("float[8]"), tuple(primaries))
    f = o.ImageOutput.create(path)
    if not f or not f.open(path, h) or not f.write_image(np.ascontiguousarray(a, np.float32)) or not f.close(): raise OSError("cannot write %s: %s" % (path, f.geterror() if f else o.geterror()))

def _srgb(x): return np.where(x < .0031308, 12.92 * x, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)
def _hable(x): return (x * (.15 * x + .05) + .004) / (x * (.15 * x + .5) + .06) - .02 / .3
CURVES = {"srgb": _srgb, "srgb-clamped": _srgb, "aces": lambda x: _srgb(np.minimum(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 1)), "uncharted2": lambda x: _srgb(np.minimum(_hable(x) / _hable(11.2), 1)),
          "filmic": lambda x: (lambda t: t * (6.2 * t + .5) / (t * (6.2 * t + 1.7) + .06))(np.maximum(x - .004, 0))}
_tables = {}
def _table(curve):
    """8-bit value for each of the 65536 half floats: far quicker than the curve itself, never more than one step off"""
    if curve not in _tables:
        x = np.arange(65536, dtype=np.uint16).view(np.float16).astype(float); x = np.clip(np.nan_to_num(x, nan=0, posinf=65504, neginf=0), 0, None); _tables[curve] = np.round(np.clip(CURVES[curve](x), 0, 1) * 255).astype(np.uint8)
    return _tables[curve]

def linear709(path, color):
    a, c = load(path); gamut = color["gamut"] or (next((k for k, v in PRIMARIES.items() if np.abs(np.subtract(c, v)).max() <= .002), "Rec.709") if c else "Rec.709")
    if color["linear"] is False: a = np.where(a < .04045, a / 12.92, ((np.maximum(a, 0) + .055) / 1.055) ** 2.4).astype(np.float32)
    return a @ np.array(TO_709[gamut], np.float32).reshape(3, 3).T if gamut in TO_709 else a

def read(path, color=None):
    """8-bit sRGB picture, h x w x 3"""
    color = color or current(); a = linear709(path, color)
    with np.errstate(over="ignore", invalid="ignore"): return _table(color["curve"])[(a * np.float32(2 ** color["stops"])).astype(np.float16).view(np.uint16)]

def open_image(path, color=None):
    from PIL import Image
    return Image.fromarray(read(path, color)) if is_exr(path) else Image.open(path)

def imread(path, gray=False, turn=True):
    """turn: follow the EXIF orientation, as cv2.imread does"""
    import cv2
    if not os.path.isfile(path): return None
    if is_exr(path): a = read(path)[..., ::-1]; return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if gray else a.copy()
    return cv2.imdecode(np.fromfile(path, np.uint8), (cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR) | (0 if turn else cv2.IMREAD_IGNORE_ORIENTATION))

def check(paths, color):
    """reads a few of the EXR photos before the work begins: missing package, unreadable files, dark pictures"""
    L = [p for p in paths if is_exr(p) and os.path.isfile(p)]; light = []
    if not L: return
    need()
    for p in L[:: max(1, len(L) // 5)][:5]:
        try: a = linear709(p, color)
        except ValueError as e: print("  WARNING: cannot read %s: %s" % (p, e)); continue
        k = max(1, int((a.shape[0] * a.shape[1] / 65536) ** .5)); light.append(float(np.median(a[::k, ::k] @ np.array([.2126, .7152, .0722], np.float32))))
    m = float(np.median(light)) if light else 1.0; b = m * 2 ** color["stops"]; print("OpenEXR: %d photos, read directly" % len(L))
    if b < .02: print("  they are dark (middle brightness %.4f of white)%s" % (b, ": --exposure %.1f shows them normally" % np.log2(.1 / m) if m > 1e-5 else ""))
