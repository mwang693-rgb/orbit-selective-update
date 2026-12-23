"""Matched changes of direction in a 2D central force field.

Each row has two histories (Newton and Hooke). Both end in exactly the
same P,Q, with different numeric targets. Within each law the identical
31-frame prefix is replayed for small and large turns.
"""
from dataclasses import dataclass
import numpy as np
from .physics import rk4_step_law, rk4_rollout_law


DT = 0.2
MAIN_ANGLE = 30
EVAL_SEED = 20261223
ANGLES = (30, 15, 45)


@dataclass
class Panel:
    x: np.ndarray           # [pair, law, 32, xy]
    y: np.ndarray           # [pair, law, xy], after the kick
    old: np.ndarray         # same shape, extrapolation without kick
    base: np.ndarray
    direction: np.ndarray   # +1 CCW or -1 CW before kick
    side: np.ndarray        # +1 outward or -1 inward
    angle: np.ndarray       # nominal angle from the Hooke solution
    actual: np.ndarray      # [pair, law], after shooting
    radial: np.ndarray      # [pair, xy], unit vector at P

    def check(self):
        if not all(np.isfinite(a).all() for a in vars(self).values()):
            raise ValueError("Non-finite trajectory")
        if not np.array_equal(self.x[:, 0, -2:], self.x[:, 1, -2:]):
            raise ValueError("P or Q leaks the law")
        if not np.array_equal(self.x[0::2, :, :-1], self.x[1::2, :, :-1]):
            raise ValueError("Turn branches must have the same 31-frame prefix")
        for a in (self.base, self.side, self.direction):
            np.testing.assert_array_equal(a[0::2], a[1::2])
        np.testing.assert_array_equal(self.angle[0::2] + self.angle[1::2], 180)
        # Reflect across the radial line at P, not a fixed lab-frame axis.
        r = self.radial[0::2, None]
        mirrored = 2 * r * (r * self.y[0::2]).sum(-1, keepdims=True) - self.y[0::2]
        np.testing.assert_allclose(self.y[1::2], mirrored, rtol=0, atol=2e-10)
        delta = self.y[:, 1] - self.y[:, 0]
        inward = -self.x[:, 0, -1]
        if not np.all(self.side * (delta * inward).sum(-1) > 0):
            raise ValueError("Incorrect inner/outer force ordering")
        if np.max(np.abs(self.actual - self.angle[:, None])) > 2:
            raise ValueError("Shooting changed the nominal angle by more than 2 degrees")


def make_panel(n=128, seed=EVAL_SEED, angles=ANGLES, substeps=16):
    """The first base reproduces the proposal, the rest vary orientation and speed."""
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, n)
    speed = rng.uniform(.85, .95, n)
    phi[0], speed[0] = 0, .9
    unit = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    tangent = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    bi, ci, li = np.indices((n, 2, 2)).reshape(3, -1)
    p = unit[bi]
    vin = tangent[bi] * ((1 - 2 * ci) * speed[bi])[:, None]
    prefix = rk4_rollout_law(p, -vin, np.ones(len(p)), li, DT, 31)
    prefix = prefix[:, ::-1].reshape(n, 2, 2, 31, 2)
    # No-kick reference for the same time as Y, not the time of Q.
    old = rk4_rollout_law(p, vin, np.ones(len(p)), li, DT, 3)
    old = old[:, 2].reshape(n, 2, 2, 2)

    i, c, j, a, big = np.indices((n, 2, 2, len(angles), 2)).reshape(5, -1)
    direction, side = 1 - 2*c, 1 - 2*j
    alpha = np.asarray(angles)[a]
    angle = np.where(big, 180 - alpha, alpha)
    rad = np.deg2rad(angle)
    v = (np.sin(rad) * side)[:, None] * unit[i]
    v += (np.cos(rad) * direction)[:, None] * tangent[i]
    # Exact Hooke solution fixes Q. Shoot separately for each candidate law.
    q = np.cos(DT) * unit[i] + np.sin(DT) * v
    start = np.repeat(unit[i], 2, axis=0)
    target = np.repeat(q, 2, axis=0)
    launch = np.repeat(v, 2, axis=0)
    laws = np.tile([0, 1], len(i))
    mu = np.ones(len(laws))

    def step(r, u):
        return rk4_step_law(r, u, mu, laws, DT, substeps=substeps)

    for _ in range(9):
        estimate, _ = step(start, launch)
        launch += (target - estimate) / DT
    landed, velocity = step(start, launch)
    np.testing.assert_allclose(landed, target, atol=1e-11, rtol=0)
    y, _ = step(target, velocity)
    cos_turn = (launch.reshape(-1, 2, 2) * tangent[i, None]).sum(-1)
    cos_turn *= direction[:, None] / np.linalg.norm(launch, axis=1).reshape(-1, 2)
    actual = np.rad2deg(np.arccos(np.clip(cos_turn, -1, 1)))
    x = np.empty((len(i), 2, 32, 2), dtype=np.float32)
    x[:, :, :31] = prefix[i, c]
    x[:, :, -1] = q[:, None]
    panel = Panel(x, y.reshape(-1, 2, 2), old[i, c].astype(float),
                  i, direction, side, angle, actual, unit[i])
    panel.check()
    return panel


def scores(panel, prediction):
    """Metrics on pairs, never on arbitrarily matched trajectories."""
    y = panel.y
    pred = np.asarray(prediction, dtype=np.float64)
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    norm = lambda a: np.linalg.norm(a, axis=-1)
    delta = y[:, 1] - y[:, 0]
    estimated = pred[:, 1] - pred[:, 0]
    inward = -panel.x[:, 0, -1].astype(float)
    residual = pred - y
    old_vec = panel.old - y
    ghost = (residual * old_vec).sum(-1) / (old_vec ** 2).sum(-1).clip(min=1e-12)
    mid = norm(residual.mean(axis=1))
    return {
        "gap_true": norm(delta),
        "gap_pred": norm(estimated),
        "gain": (estimated * delta).sum(-1) / norm(delta)**2,
        "gap_error": norm(estimated - delta),
        "relative_error": norm(estimated - delta) / norm(delta),
        "correct_order": ((estimated * inward).sum(-1) * panel.side > 0).astype(float),
        "position_error": norm(residual).mean(axis=1),
        "midpoint_error": mid,
        "ghost_pull": ghost.mean(axis=1),
        "abs_ghost": np.abs(ghost).mean(axis=1),
    }


def summarize(panel, prediction):
    metrics = scores(panel, prediction)
    rows = []
    for angle in sorted(set(panel.angle.tolist())):
        for side, side_name in ((1, "out"), (-1, "in")):
            for direction, label in ((0, "both"), (1, "ccw"), (-1, "cw")):
                m = (panel.angle == angle) & (panel.side == side)
                if direction:
                    m &= panel.direction == direction
                rows.append(dict(angle=angle, side=side_name, direction=label, pairs=int(m.sum()),
                                 **{k: float(v[m].mean()) for k, v in metrics.items()}))
    return rows
