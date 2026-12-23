"""Double-precision integration, using the same step convention as track_c_fast.py."""

import numpy as np


def rk4_step_law(r, v, param, law_id, dt, substeps=10):
    """Advance a batch under Newton (0) or Hooke (1) central forces."""
    p = r.astype(np.float64).copy()
    u = v.astype(np.float64).copy()
    prm = param.astype(np.float64)
    is_hooke = (law_id == 1)[:, None]
    h = dt / substeps

    def acc(pos):
        r2 = np.sum(pos ** 2, axis=-1, keepdims=True)
        a_n = -prm[:, None] * pos / np.maximum(r2 ** 1.5, 1e-12)
        a_h = -prm[:, None] * pos
        return np.where(is_hooke, a_h, a_n)

    for _ in range(substeps):
        k1r, k1v = u, acc(p)
        k2r, k2v = u + 0.5 * h * k1v, acc(p + 0.5 * h * k1r)
        k3r, k3v = u + 0.5 * h * k2v, acc(p + 0.5 * h * k2r)
        k4r, k4v = u + h * k3v, acc(p + h * k3r)
        p = p + (h / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
        u = u + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    return p, u


def rk4_rollout_law(r0, v0, param, law_id, dt, seq_len):
    r = r0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()
    pos = np.empty((len(r0), seq_len, r.shape[-1]), dtype=np.float32)
    for t in range(seq_len):
        pos[:, t] = r
        if t < seq_len - 1:
            r, v = rk4_step_law(r, v, param, law_id, dt, substeps=12)
    return pos
