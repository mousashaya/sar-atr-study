"""
Image-only ship finding and measurement on Sentinel-1 GRD chips (no AIS used for the measurement).

1. CA-CFAR: each pixel's VV+VH intensity is compared with the mean of a background ring around it
   (guard window excludes the ship itself). Pixel is "bright" if I > k * ring mean.
2. Connected bright pixels form blobs. The blob is chosen by POSITION ONLY (the brightest blob whose centre lies
   within r_px of the given point), so AIS length/heading never influence what we measure.
3. Axis: intensity-weighted second moments of the blob core (pixels above peak/20).
4. Rectangle fit: intensity profiles along and across that axis. Length = contiguous run around the profile peak
   above 1/10 of the peak; width = same across the hull at 1/4 (stricter, so wakes / sidelobes / pier edges
   that hang off the side are not counted). Detached tails (pier, second ship) are cut off by the run rule.
5. Gates ("is this a ship we can measure?"):
     too_long  : length > MAX_L (largest ships ~400 m; longer = merged with pier/shore/another ship)
     too_wide  : width  > MAX_W
     not_cigar : length < MIN_ELONG * width (round blob: small boat, buoy, clutter -> can't measure)
   status 'ship' only if all pass. Rejected blobs are still returned (with the reason) so they can be shown.

Image-direction convention matches app/routes.py: (dx, dy) with dy = rows down.
"""
import numpy as np
from scipy import ndimage as ndi

PX_M = 10.0
TRIM = 20.0
MAX_L, MAX_W, MIN_ELONG = 450.0, 80.0, 2.0
BLUR_M = 20.0          # S1 IW GRD resolution ~20 m: a point smears to ~2 px


def cfar_mask(I, guard=31, ring=81, k=4.0):
    """Cell-averaging CFAR. guard/ring are full window sides in pixels."""
    big = ndi.uniform_filter(I, ring) * ring * ring
    small = ndi.uniform_filter(I, guard) * guard * guard
    bg = (big - small) / (ring * ring - guard * guard)
    return I > k * np.maximum(bg, 1e-6)


def _run(coord, w, frac):
    """Contiguous 1-px-bin run around the peak of the weighted profile where profile >= frac * peak."""
    b = np.round(coord).astype(int); b0 = b.min()
    prof = np.bincount(b - b0, weights=w)
    p = int(np.argmax(prof)); thr = frac * prof[p]
    lo = p
    while lo > 0 and prof[lo - 1] >= thr: lo -= 1
    hi = p
    while hi < len(prof) - 1 and prof[hi + 1] >= thr: hi += 1
    return lo + b0 - 0.5, hi + b0 + 0.5        # edges in pixel units


def detect(vv, vh=None, center=None, r_px=15.0, k=4.0, min_px=3):
    I = vv.astype(np.float64) + (vh.astype(np.float64) if vh is not None else 0.0)
    I = np.nan_to_num(I)
    h, w = I.shape
    cy, cx = (h / 2, w / 2) if center is None else center
    m = cfar_mask(I, k=k)
    m = ndi.binary_closing(m, np.ones((3, 3)))
    lab, n = ndi.label(m)
    if n == 0:
        return None
    idx = np.arange(1, n + 1)
    sizes = ndi.sum(np.ones_like(I), lab, idx)
    peaks = ndi.maximum(I, lab, idx)
    cents = np.array(ndi.center_of_mass(I, lab, idx))           # (row, col)
    d = np.hypot(cents[:, 0] - cy, cents[:, 1] - cx)
    ok = (sizes >= min_px) & (d <= r_px)
    if not ok.any():
        return None
    j = int(np.argmax(np.where(ok, peaks, -1)))
    blob = lab == (j + 1)
    peak = peaks[j]
    core = blob & (I >= peak / TRIM)
    ys, xs = np.nonzero(core)
    wts = I[ys, xs]
    my, mx = np.average(ys, weights=wts), np.average(xs, weights=wts)
    if len(xs) >= 2:
        cxx = np.average((xs - mx) ** 2, weights=wts); cyy = np.average((ys - my) ** 2, weights=wts)
        cxy = np.average((xs - mx) * (ys - my), weights=wts)
        ev, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        u = evec[:, 1]                                            # major axis (dx, dy)
        elong_mom = float(np.sqrt(ev[1] / max(ev[0], 1e-9)))
    else:
        u = np.array([1.0, 0.0]); elong_mom = 1.0
    v = np.array([-u[1], u[0]])
    a = (xs - mx) * u[0] + (ys - my) * u[1]
    b = (xs - mx) * v[0] + (ys - my) * v[1]
    # old measurement: full extent of the core
    L_ext = (a.max() - a.min() + 1) * PX_M
    W_ext = (b.max() - b.min() + 1) * PX_M
    # rectangle fit
    a0, a1 = _run(a, wts, 0.10)
    inL = (a >= a0) & (a <= a1)
    b0, b1 = _run(b[inL], wts[inL], 0.25)
    L = (a1 - a0) * PX_M; W = (b1 - b0) * PX_M
    L_corr = float(np.sqrt(max(L ** 2 - BLUR_M ** 2, PX_M ** 2)))   # remove resolution smear
    elong = L / max(W, PX_M)
    status = 'ship'
    if L > MAX_L: status = 'too_long'
    elif W > MAX_W: status = 'too_wide'
    elif elong < MIN_ELONG: status = 'not_cigar'
    bg = np.median(I)
    return dict(cx=float(mx), cy=float(my), u=u, v=v, length_m=float(L), width_m=float(W), length_corr_m=L_corr,
                length_ext_m=float(L_ext), width_ext_m=float(W_ext), n_px=int(len(xs)),
                elong=float(elong), elong_mom=elong_mom, status=status,
                peak_db=float(10 * np.log10(peak / max(bg, 1e-9))), mask=core,
                a0=float(a0), a1=float(a1), b0=float(b0), b1=float(b1))


def axis_error_deg(u_img, u_ais):
    """Angle between two axes, modulo 180 (bow/stern not distinguishable): 0..90."""
    c = abs(float(np.dot(u_img, u_ais)) / (np.linalg.norm(u_img) * np.linalg.norm(u_ais)))
    return float(np.degrees(np.arccos(min(1.0, c))))
