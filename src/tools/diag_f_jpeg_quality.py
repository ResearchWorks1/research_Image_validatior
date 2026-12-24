"""Diagnostic (read-only): JPEG quality, size and bytes/pixel of OpenSDI F fakes vs their source reals, read
from the run-2 fclass archive. Tests whether the F gate's hf_ratio cue could come from prior compression."""
import collections, io, json, sys, tarfile
import numpy as np
from PIL import Image

STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)


def quality(q):
    """Estimate IJG quality from the luminance table (order-independent ratio to the standard table)."""
    t = np.array(sorted(q[0]), float); s = np.sort(STD_LUMA)
    scale = float(np.median(t / s)) * 100
    return round(100 - scale / 2) if scale <= 100 else round(5000 / scale)


def hf_ratio(gray):
    f = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    h, w = f.shape; yy, xx = np.ogrid[:h, :w]
    r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
    return float(f[r > 0.5].sum() / f.sum())


tar = sys.argv[1]
st = collections.defaultdict(list)
with tarfile.open(tar) as t:
    for i, m in enumerate(t):
        if not m.isfile():
            continue
        split, kind = m.name.split("/")[:2]
        b = t.extractfile(m).read()
        im = Image.open(io.BytesIO(b))
        q = quality(im.quantization) if getattr(im, "quantization", None) else None
        sub = getattr(im, "layer", None)
        rec = {"q": q, "w": im.width, "h": im.height, "bpp": len(b) / (im.width * im.height), "fmt": im.format}
        if i % 6 == 0:                       # hf_ratio on a centre 256 crop, every 6th file (bounded time)
            g = np.asarray(im.convert("L"), np.float32)
            cy, cx = g.shape[0] // 2, g.shape[1] // 2
            rec["hf"] = hf_ratio(g[cy - 128:cy + 128, cx - 128:cx + 128])
        st[kind].append(rec)
out = {}
for kind, rs in st.items():
    qs = [r["q"] for r in rs if r["q"] is not None]
    hf = [r["hf"] for r in rs if "hf" in r]
    out[kind] = {"n": len(rs), "formats": dict(collections.Counter(r["fmt"] for r in rs)),
                 "jpeg_quality": dict(sorted(collections.Counter(qs).most_common(8))),
                 "median_wh": [int(np.median([r["w"] for r in rs])), int(np.median([r["h"] for r in rs]))],
                 "median_bpp": round(float(np.median([r["bpp"] for r in rs])), 3),
                 "hf_ratio_median": round(float(np.median(hf)), 4) if hf else None, "hf_n": len(hf)}
# hf_ratio within equal-quality bins (does the cue persist when prior compression is equal?)
bins = collections.defaultdict(lambda: collections.defaultdict(list))
for kind, rs in st.items():
    for r in rs:
        if "hf" in r and r["q"] is not None:
            bins[r["q"]][kind].append(r["hf"])
out["hf_by_equal_quality"] = {q: {k: [len(v), round(float(np.median(v)), 4)] for k, v in d.items()}
                             for q, d in sorted(bins.items()) if len(d) == 2 and min(len(v) for v in d.values()) >= 10}
print(json.dumps(out, indent=1))
