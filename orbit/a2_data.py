"""Round 2, Exp2 Part A2 training distributions from the group's orbit code.

Only positions and the loss mask leave this module. Keep the original sampling
order, floating point conversions and data seeds for baseline comparability.
"""

import math

import numpy as np

from .physics import rk4_rollout_law, rk4_step_law

_DT = 0.2
_LENGTH = 65
# Values are (data seed offset, attempted kick probability).
_PROFILES = {
    "smooth": (21, 0.0),
    "mixed_late": (22, 0.0),
    "pk002": (23, 0.02),
    "pk005": (24, 0.05),
    "pk025": (25, 0.25),
}


def _allowed(r, v, law):
    """A2 full-360 rejection rule, using analytical radial turning points."""
    rn = np.linalg.norm(r, axis=1)
    v2 = np.sum(v**2, axis=1)
    angular2 = (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) ** 2
    energy_n = 0.5 * v2 - 1.0 / np.maximum(rn, 1e-9)
    e = np.sqrt(np.maximum(0.0, 1 + 2 * energy_n * angular2 / (1 + 1e-12)))
    n_min = angular2 / (1 + e + 1e-12)
    n_max = np.where(
        energy_n < -1e-4, angular2 / np.maximum(1 - e, 1e-9), 1e9
    )
    energy_h = 0.5 * v2 + 0.5 * rn**2
    root = np.sqrt(np.maximum(0.0, energy_h**2 - angular2))
    h_min = np.sqrt(np.maximum(0.0, (energy_h - root) / (1 + 1e-12)))
    h_max = np.sqrt(np.maximum(0.0, (energy_h + root) / (1 + 1e-12)))
    lo = np.where(law == 0, n_min, h_min)
    hi = np.where(law == 0, n_max, h_max)
    return (lo >= 0.45) & (hi <= 3.1)


def _orbits(n, seed, p):
    """Specialization of generate_orbital_dataset for bertrand_mixed."""
    rng = np.random.default_rng(seed)
    law = rng.integers(0, 2, size=n, dtype=np.int64)
    param = np.ones(n, dtype=np.float64)
    # Original sampler requests twice as many candidates as needed. All
    # satisfy its [0.38, 3.2] radial bounds with A2's fixed ranges.
    a = rng.uniform(0.95, 1.85, size=2 * n)[:n]
    e = rng.uniform(0.0, 0.45, size=2 * n)[:n]
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    sign = rng.choice([-1.0, 1.0], size=n)
    ct, st = np.cos(theta), np.sin(theta)
    radius = np.where(law == 0, a * (1 - e), a)
    speed = np.where(
        law == 0, np.sqrt(param / a * (1 + e) / (1 - e)), a * np.sqrt(1 - e**2)
    ) * sign
    r = np.stack([radius * ct, radius * st], axis=1)
    v = np.stack([-speed * st, speed * ct], axis=1)

    burn = rng.integers(0, 25, size=n)
    for b in range(24):
        keep = burn > b
        if not keep.any():
            break
        r[keep], v[keep] = rk4_step_law(
            r[keep], v[keep], param[keep], law[keep], _DT, substeps=8
        )

    pos = np.empty((n, _LENGTH, 2), dtype=np.float32)
    kicked = np.zeros((n, _LENGTH), dtype=bool)
    for t in range(_LENGTH - 1):
        pos[:, t] = r
        if p and 3 <= t < _LENGTH - 3:
            pending = np.flatnonzero((rng.random(n) < p) & ~kicked[:, t - 1])
            for _ in range(10):
                if not len(pending):
                    break
                rn = np.linalg.norm(r[pending], axis=1)
                vc = np.where(law[pending] == 0, np.sqrt(1.0 / rn), rn)
                ang = rng.uniform(0.0, 2.0 * np.pi, size=len(pending))
                spd = rng.uniform(0.15, 1.45, size=len(pending)) * vc
                candidate = np.stack([spd * np.cos(ang), spd * np.sin(ang)], axis=1)
                ok = _allowed(r[pending], candidate, law[pending])
                v[pending[ok]] = candidate[ok]
                kicked[pending[ok], t] = True
                pending = pending[~ok]
        r, v = rk4_step_law(r, v, param, law, _DT, substeps=10)
    pos[:, -1] = r
    radii = np.linalg.norm(pos, axis=2)
    if not (radii.min() > 0.30 and radii.max() < 3.60):
        raise ValueError("A2 training orbit exceeded radial bounds")
    return pos, kicked, law


def _passes_bounds(point, velocity, law, count):
    """Predict rejection using scalar RK4. All decisions get a vector RK4 audit."""
    x, y = map(float, point)
    vx, vy = map(float, velocity)
    dt = _DT / 12

    def acc(x, y):
        k = -1.0 if law else -1.0 / max((x*x + y*y)**1.5, 1e-12)
        return k*x, k*y

    for _ in range(1, count):
        for _ in range(12):
            ax, ay = acc(x, y)
            ux, uy = vx + dt/2*ax, vy + dt/2*ay
            bx, by = acc(x + dt/2*vx, y + dt/2*vy)
            wx, wy = vx + dt/2*bx, vy + dt/2*by
            cx, cy = acc(x + dt/2*ux, y + dt/2*uy)
            zx, zy = vx + dt*cx, vy + dt*cy
            dx, dy = acc(x + dt*wx, y + dt*wy)
            x += dt/6*(vx + 2*ux + 2*wx + zx)
            y += dt/6*(vy + 2*uy + 2*wy + zy)
            vx += dt/6*(ax + 2*bx + 2*cx + dx)
            vy += dt/6*(ay + 2*by + 2*cy + dy)
        if not 0.42 < math.hypot(x, y) < 3.20:
            return False
    return True


def _late_kicks(pos, kicked, law, seed, *, serial=False):
    """Attempt one kick per eligible second-half orbit.

    A2 consumes random numbers sequentially until a candidate passes the
    finite-horizon radius test. Predict each decision cheaply, then integrate
    ALL proposals in parallel, including rejected ones. Only use the original
    RK4 values. Replay serially if even one draw would have been different.
    """
    rng = np.random.default_rng(seed)
    proposals = []
    param = np.ones(1, dtype=np.float32)
    for i, trajectory in enumerate(pos):
        t = int(rng.integers(26, _LENGTH - 5))
        point = trajectory[t]
        rn = float(np.linalg.norm(point))
        if not 0.70 <= rn <= 2.30:
            continue
        radial = point / rn
        tangent = np.array([-radial[1], radial[0]], dtype=np.float64)
        vc = math.sqrt(1.0 / rn) if law[i] == 0 else rn
        for _ in range(12):
            angle = float(rng.uniform(-math.pi, math.pi))
            speed = float(rng.uniform(0.55, 1.35)) * vc
            v = speed * (math.cos(angle) * tangent + math.sin(angle) * radial)
            if serial:
                seg = rk4_rollout_law(
                    point[None], v[None], param, law[i:i + 1], _DT, _LENGTH - t
                )[0]
                radii = np.linalg.norm(seg, axis=-1)
                if radii.min() > 0.42 and radii.max() < 3.2:
                    trajectory[t:] = seg
                    kicked[i, t] = True
                    break
            else:
                ok = _passes_bounds(point, v, law[i], _LENGTH - t)
                proposals.append((i, t, v, ok))
                if ok:
                    break

    if not proposals:
        return
    idx, times, v, guessed = map(np.asarray, zip(*proposals))
    segs = rk4_rollout_law(
        pos[idx, times], v, np.ones(len(idx)), law[idx], _DT, _LENGTH - min(times)
    )
    for j, (i, t, _, _) in enumerate(proposals):
        radii = np.linalg.norm(segs[j, :_LENGTH - t], axis=-1)
        if guessed[j] != (radii.min() > 0.42 and radii.max() < 3.2):
            return _late_kicks(pos, kicked, law, seed, serial=True)
    for j in np.flatnonzero(guessed):
        i, t = idx[j], times[j]
        pos[i, t:] = segs[j, :_LENGTH - t]
        kicked[i, t] = True


def build_training_data(
    profile: str, seed: int, n_traj: int = 14000
) -> tuple[np.ndarray, np.ndarray]:
    """Return positions [N, 65, 2] and a mask [N, 65] hiding transitions t -> t+1.

    Pass the model seed, e.g. 42. The Round 2 data-seed offsets are applied here.
    """
    if profile not in _PROFILES:
        raise ValueError(f"Unknown A2 profile {profile!r}, choose from {tuple(_PROFILES)}")
    if n_traj < 2:
        raise ValueError("n_traj must be >= 2")
    offset, p = _PROFILES[profile]
    data_seed = int(seed) * 100 + offset
    if profile != "mixed_late":
        pos, kicked, _ = _orbits(n_traj, data_seed, p)
        return pos, kicked

    n_smooth = n_traj // 2
    smooth, sm_mask, _ = _orbits(n_smooth, data_seed, 0.0)
    late, lk_mask, law = _orbits(n_traj - n_smooth, data_seed + 50000, 0.0)
    _late_kicks(late, lk_mask, law, data_seed + 90000)
    return np.concatenate([smooth, late]), np.concatenate([sm_mask, lk_mask])
