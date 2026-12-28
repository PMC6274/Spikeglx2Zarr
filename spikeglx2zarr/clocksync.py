"""Clock maps between two systems that recorded the same PPS (pulse-per-second).

* Pulses are paired by tracking (local linear prediction, then the nearest edge), so a dropped or
  extra pulse does not shift the later pairs, and clock drift over many hours is followed.
* Which pulse of B is the first pulse of A? Check events that both systems recorded decide.
  Without them: the streams started together (NIDQ and imec), or the first edges are the same pulse.
* Outlier pairs are rejected by their local residual, which slow drift does not affect.
* The map is piecewise linear between pairs, extrapolated with the slope of the end segments.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ClockMap:
    src_name: str
    dst_name: str
    src: np.ndarray          # paired source edges (s)
    dst: np.ndarray          # paired target edges (s)
    a: float                 # affine slope  dst ~= a*src + b
    b: float
    shift: int               # dst pulse index paired with the first source pulse
    n_src: int
    n_dst: int
    shift_scores: dict = field(default_factory=dict)
    shift_rule: str = ""
    anchor: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ mapping
    def map(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = np.full(t.shape, np.nan)
        ok = np.isfinite(t)
        x = t[ok]
        y = np.interp(x, self.src, self.dst)
        lo, hi = x < self.src[0], x > self.src[-1]
        # np.interp clamps; extrapolate linearly with the end segments' slope.
        s0 = (self.dst[1] - self.dst[0]) / (self.src[1] - self.src[0])
        s1 = (self.dst[-1] - self.dst[-2]) / (self.src[-1] - self.src[-2])
        y[lo] = self.dst[0] + (x[lo] - self.src[0]) * s0
        y[hi] = self.dst[-1] + (x[hi] - self.src[-1]) * s1
        out[ok] = y
        return out

    # ------------------------------------------------------------------ quality
    @property
    def affine_residual(self) -> np.ndarray:
        return self.dst - (self.a * self.src + self.b)

    @property
    def local_residual(self) -> np.ndarray:
        return _local_residual(self.src, self.dst)

    def summary(self) -> dict:
        ar, lr = self.affine_residual, self.local_residual
        gaps_src = np.diff(self.src)
        return {
            "map": f"{self.src_name}->{self.dst_name}",
            "method": "piecewise",
            "n_src_edges": self.n_src,
            "n_dst_edges": self.n_dst,
            "n_pairs": int(self.src.size),
            "unpaired_src": int(self.n_src - self.src.size),
            "unpaired_dst": int(self.n_dst - self.src.size),
            "pairs_spanning_gaps": int(np.sum(gaps_src > 1.5 * np.median(gaps_src))),
            "first_pair": [float(self.src[0]), float(self.dst[0])],
            "last_pair": [float(self.src[-1]), float(self.dst[-1])],
            "slope": float(self.a),
            "offset_s": float(self.b),
            "drift_ppm": float((self.a - 1) * 1e6),
            "affine_resid_max_ms": float(np.max(np.abs(ar)) * 1e3),
            "affine_resid_std_ms": float(np.std(ar) * 1e3),
            "local_jitter_std_ms": float(np.nanstd(lr) * 1e3),
            "local_jitter_max_ms": float(np.nanmax(np.abs(lr)) * 1e3),
            "shift": int(self.shift),
            "shift_rule": self.shift_rule,
            "shift_scores": {str(k): v for k, v in self.shift_scores.items()},
            "anchor": self.anchor,
        }

    def to_dict(self) -> dict:
        d = self.summary()
        d.update(src=self.src.tolist(), dst=self.dst.tolist())
        return d

# --------------------------------------------------------------------- pairing
def _local_residual(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """dst[k] minus linear interpolation from its two neighbors (NaN at the ends)."""
    r = np.full(src.shape, np.nan)
    if src.size >= 3:
        w = (src[1:-1] - src[:-2]) / (src[2:] - src[:-2])
        r[1:-1] = dst[1:-1] - (dst[:-2] + w * (dst[2:] - dst[:-2]))
    return r


def track_pairs(src: np.ndarray, dst: np.ndarray, shift: int, tol: float = 0.25,
                window: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Pair edges by following the clock relation pulse by pulse.

    The first pair is (src[i0], dst[j0]) with ``j0 - i0 == shift``. Each next
    source edge is predicted from a line through the last ``window`` pairs; it
    is paired with the nearest unused target edge within ``tol`` seconds.
    """
    i0, j0 = (0, shift) if shift >= 0 else (-shift, 0)
    if i0 >= src.size or j0 >= dst.size:
        return np.empty(0, int), np.empty(0, int)
    pi, pj = [i0], [j0]
    last_j = j0
    for i in range(i0 + 1, src.size):
        f = max(0, len(pi) - window)
        s_first, s_last = src[pi[f]], src[pi[-1]]
        d_first, d_last = dst[pj[f]], dst[pj[-1]]
        slope = (d_last - d_first) / (s_last - s_first) if s_last - s_first > 2.0 else 1.0
        pred = d_last + slope * (src[i] - s_last)
        k = int(np.searchsorted(dst, pred))
        best = None
        for j in (k - 1, k):
            if last_j < j < dst.size and abs(dst[j] - pred) <= tol:
                if best is None or abs(dst[j] - pred) < abs(dst[best] - pred):
                    best = j
        if best is not None:
            pi.append(i)
            pj.append(best)
            last_j = best
    return np.asarray(pi), np.asarray(pj)


def _clean_pairs(s: np.ndarray, d: np.ndarray, min_ms: float, mad_mult: float):
    for _ in range(3):
        r = _local_residual(s, d)
        finite = np.isfinite(r)
        if finite.sum() < 3:
            break
        med = np.median(r[finite])
        mad = 1.4826 * np.median(np.abs(r[finite] - med))
        thr = max(mad_mult * mad, min_ms * 1e-3)
        bad = finite & (np.abs(r - med) > thr)
        if not bad.any():
            break
        s, d = s[~bad], d[~bad]
    return s, d


def fit_clock_map(src_edges, dst_edges, src_name: str, dst_name: str, *, max_shift: int = 3,
                  anchors: tuple | None = None, anchor_tol: float = 0.05,
                  default_rule: str = "start_together", tol: float = 0.25, outlier_ms: float = 2.0,
                  mad_mult: float = 8.0, min_pairs: int = 10) -> ClockMap:
    """Fit a map from ``src`` clock to ``dst`` clock using paired PPS edges.

    anchors: optional ``(src_event_times, dst_event_times)`` of the same physical
        events seen on both clocks; the pairing shift that maps them best wins.
    default_rule without anchors: ``"start_together"`` picks the shift with the
        smallest |dst - src| offset (SpikeGLX NIDQ/IMEC start together);
        ``"first_edge"`` assumes the first edges are the same pulse.
    """
    src = np.asarray(src_edges, float)
    dst = np.asarray(dst_edges, float)
    if src.size < min_pairs or dst.size < min_pairs:
        raise ValueError(f"{src_name}->{dst_name}: not enough PPS edges ({src.size}, {dst.size})")

    # Expected clock offset -> the target pulse nearest to the first source pulse -> shifts to try
    if anchors is not None:
        offset = _event_offset(*anchors)
    else:
        offset = 0.0 if default_rule == "start_together" else None
    center = 0 if offset is None else _shift_at(src, dst, offset)
    shifts = set(range(center - max_shift, center + max_shift + 1))
    if default_rule == "first_edge":
        shifts.add(0)

    candidates = {}
    for shift in sorted(shifts):
        i, j = track_pairs(src, dst, shift, tol=tol)
        if i.size < min_pairs:
            continue
        s, d = _clean_pairs(src[i], dst[j], outlier_ms, mad_mult)
        a, b = np.polyfit(s, d, 1)
        cm = ClockMap(src_name, dst_name, s, d, a, b, shift, src.size, dst.size)
        score = {"n_pairs": int(s.size), "median_offset_s": float(np.median(d - s))}
        if anchors is not None:
            score.update(_anchor_score(cm, anchors, anchor_tol))
        candidates[shift] = (cm, score)
    if not candidates:
        raise RuntimeError(f"{src_name}->{dst_name}: PPS edges could not be paired")

    # Only consider candidates that pair (almost) as many edges as the best one.
    most = max(sc["n_pairs"] for _, sc in candidates.values())
    viable = {k: v for k, v in candidates.items() if v[1]["n_pairs"] >= 0.9 * most}
    if anchors is not None and any(v[1].get("anchor_matched", 0) > 0 for v in viable.values()):
        best = min(viable, key=lambda k: (-viable[k][1]["anchor_matched"], viable[k][1]["anchor_median_abs_ms"]))
        rule = "anchor_events"
    elif default_rule == "first_edge" and 0 in viable:
        best, rule = 0, "first_edge (assumed shared first PPS edge)"
    else:
        best = min(viable, key=lambda k: abs(viable[k][1]["median_offset_s"]))
        rule = "start_together (smallest clock offset)"
    cm, score = candidates[best]
    cm.shift_scores = {k: v[1] for k, v in candidates.items()}
    cm.shift_rule = rule
    if default_rule == "first_edge" and rule != "anchor_events":
        log.warning("%s->%s: %s, so the first PPS of both are taken as the same pulse. This is wrong if one "
                    "system was already recording when the other started.", src_name, dst_name,
                    "no check events" if anchors is None else "no check event matches")
    if anchors is not None:
        cm.anchor = {k: v for k, v in score.items() if k.startswith("anchor")}
    if rule == "anchor_events" and score["anchor_median_abs_ms"] > anchor_tol * 1e3 / 2:
        log.warning("%s->%s: anchor events agree only to %.2f ms", src_name, dst_name,
                    score["anchor_median_abs_ms"])
    summ = cm.summary()
    log.info("%s->%s: %d pairs, shift %d (%s), drift %.2f ppm, jitter %.3f ms",
             src_name, dst_name, summ["n_pairs"], best, rule, summ["drift_ppm"], summ["local_jitter_std_ms"])
    return cm


def _shift_at(src: np.ndarray, dst: np.ndarray, offset: float) -> int:
    """Index in dst of the pulse that src[0] is, if dst ~= src + offset (negative: src starts first)."""
    if src[0] + offset >= dst[0]:
        return int(np.argmin(np.abs(dst - offset - src[0])))
    return -int(np.argmin(np.abs(src + offset - dst[0])))


def _event_offset(src_events, dst_events, bin_s: float = 0.25, most: int = 2000) -> float | None:
    """Clock offset (dst - src) shared by the most pairs of events, to about ``bin_s``."""
    a, b = (np.sort(np.asarray(x, float))[:most] for x in (src_events, dst_events))
    if not a.size or not b.size:
        return None
    d = np.sort((b[None, :] - a[:, None]).ravel())
    count = np.searchsorted(d, d + bin_s, side="right") - np.arange(d.size)
    k = int(np.argmax(count))
    return float(np.median(d[k:k + count[k]]))


def _anchor_score(cm: ClockMap, anchors, tol: float) -> dict:
    src_ev, dst_ev = (np.asarray(x, float) for x in anchors)
    mapped = cm.map(src_ev)
    res = nearest_residual(mapped, dst_ev)
    ok = np.abs(res) <= tol
    return {
        "anchor_n_src": int(src_ev.size),
        "anchor_n_dst": int(dst_ev.size),
        "anchor_matched": int(ok.sum()),
        "anchor_median_abs_ms": float(np.median(np.abs(res[ok])) * 1e3) if ok.any() else float("inf"),
        "anchor_median_ms": float(np.median(res[ok]) * 1e3) if ok.any() else float("nan"),
        "anchor_p99_abs_ms": float(np.percentile(np.abs(res[ok]), 99) * 1e3) if ok.any() else float("inf"),
    }


def nearest_residual(times, reference) -> np.ndarray:
    """For each time, (nearest reference time) - time. NaN if no reference."""
    times = np.asarray(times, float)
    reference = np.sort(np.asarray(reference, float))
    if reference.size == 0:
        return np.full(times.shape, np.nan)
    if reference.size == 1:
        return reference[0] - times
    k = np.clip(np.searchsorted(reference, times), 1, reference.size - 1)
    left, right = reference[k - 1], reference[k]
    return np.where(np.abs(left - times) <= np.abs(right - times), left - times, right - times)
