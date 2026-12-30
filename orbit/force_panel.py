"""Matched, oblique two-law probes for experiments A and B.

P is the final pre-kick position (frame 31), Q the first observed post-kick
position (frame 32), and Y the unknown next position. Each P history is reused
at all six Q radii with both signs of the outgoing tangential component.
"""
from dataclasses import dataclass

import numpy as np

from .a2_data import _allowed
from .experiment import DT
from .physics import rk4_rollout_law, rk4_step_law


EVAL_SEED = 20261225
RADII = (0.88, 0.92, 0.96, 1.04, 1.08, 1.12)
TANGENTIAL_SPEED = 0.86  # Hooke reference at P, before shooting to Q


def radial_difference(panel, pred):
    """Inward Hooke-minus-Newton second difference at Q, one value per pair.

    The 2Q-P terms cancel because those two positions are identical across laws.
    Using panel.y yields the finite-step RK4 reference, including integration
    effects that the instantaneous acceleration difference would miss.
    """
    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape != panel.y.shape or not np.isfinite(pred).all():
        raise ValueError("Expected finite paired predictions shaped like panel.y")
    return ((pred[:, 1] - pred[:, 0]) * -panel.radial).sum(axis=1) / DT**2


def fit_response(truth, estimate):
    """Fit estimate = alpha + beta * truth. MAE scores the raw physical error.

    R² measures affine fit. A constant output has no explained variation and
    receives R²=0. Tied responses are counted as incorrect for sign accuracy.
    """
    x = np.asarray(truth, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if (x.ndim != 1 or x.shape != y.shape or x.size < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected two finite 1D arrays of the same length >= 2")
    dx, dy = x - x.mean(), y - y.mean()
    if np.ptp(x) == 0:
        raise ValueError("At least two different physical differences are required")
    # Permit roundoff when a constant radial offset has been rotated in 2D.
    constant = np.ptp(y) <= 64 * np.finfo(float).eps * max(1., np.max(abs(y)))
    beta = 0. if constant else (dx @ dy) / (dx @ dx)
    residual = dy - beta * dx
    r2 = 0. if constant else 1. - residual @ residual / (dy @ dy)
    return dict(alpha=float(y.mean() - beta * x.mean()), beta=float(beta),
                mae=float(np.mean(np.abs(y - x))), r2=float(np.clip(r2, 0., 1.)),
                sign_accuracy=float(np.mean(x * y > 0)))


@dataclass
class ForcePanel:
    x: np.ndarray          # [pair, law, 32, xy], float32, Newton 0 then Hooke 1
    y: np.ndarray          # [pair, law, xy], float64
    base: np.ndarray       # common orientation and incoming speed
    direction: np.ndarray  # +1 CCW, -1 CW before kick
    branch: np.ndarray     # 0 keeps tangential sign, 1 reverses it
    radius: np.ndarray     # |Q|
    speed: np.ndarray      # incoming speed |v(P-)|
    actual: np.ndarray     # [pair, law] deflection angles in degrees
    radial: np.ndarray     # [pair, xy] outward unit vector at Q

    def check(self):
        if not all(np.isfinite(a).all() for a in vars(self).values()):
            raise ValueError("Non-finite force panel")
        if not np.array_equal(self.x[:, 0, -2:], self.x[:, 1, -2:]):
            raise ValueError("P or Q differs across the two laws")
        block = 2 * len(np.unique(self.radius))
        histories = self.x[:, :, :-1].reshape(-1, block, 2, 31, 2)
        if not np.all(histories == histories[:, :1]):
            raise ValueError("A Q branch changed the pre-kick history")
        for data in (self.base, self.direction, self.radius, self.speed):
            np.testing.assert_array_equal(data[::2], data[1::2])
        if not (self.branch.reshape(-1, 2) == [0, 1]).all():
            raise ValueError("Small and large branches must alternate")
        np.testing.assert_allclose(self.actual[::2] + self.actual[1::2], 180.,
                                   rtol=0, atol=1e-9)
        if not np.all(self.actual[::2] < 90.):
            raise ValueError("Small and large branches reversed")
        np.testing.assert_allclose(self.x[:, 0, -1], self.radius[:, None] * self.radial,
                                   rtol=0, atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(self.radial, axis=1), 1., atol=1e-12, rtol=0)
        # The large branch reflects Q and Y about the radial axis through P.
        p = self.x[::2, 0, -2].astype(float)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        for a in (self.x[:, :, -1], self.y):
            reflected = 2 * p[:, None] * (p[:, None] * a[::2]).sum(-1, keepdims=True) - a[::2]
            np.testing.assert_allclose(a[1::2], reflected, atol=4e-7, rtol=0)
        truth = radial_difference(self, self.y)
        np.testing.assert_allclose(truth[::2], truth[1::2], atol=1e-10, rtol=0)
        if not np.all((self.radius - 1.) * truth > 0):
            raise ValueError("Inner/outer physical ordering did not reverse")


def _histories(unit, tangent, speed):
    # At |P|=1 and v>1, P is the Newton periapsis and Hooke minor-axis endpoint.
    # Check both full orbits against the smooth A2 orbital-element ranges.
    a = np.stack((1 / (2 - speed**2), speed))
    e = np.stack((speed**2 - 1, np.sqrt(1 - 1 / speed**2)))
    if not ((a >= .95) & (a <= 1.85) & (e >= 0) & (e <= .45)).all():
        raise ValueError("Incoming orbit outside the A2 smooth element ranges")
    n = len(speed)
    i, c, law = np.indices((n, 2, 2)).reshape(3, -1)
    vin = tangent[i] * ((1 - 2*c) * speed[i])[:, None]
    backward = rk4_rollout_law(unit[i], -vin, np.ones(len(i)), law, DT, 31)
    return backward[:, ::-1].reshape(n, 2, 2, 31, 2)


def _shoot(p, q, v0, incoming, substeps):
    """Find the two outgoing velocities that reach exactly the same observed Q."""
    start = np.repeat(p, 2, axis=0)
    goal = np.repeat(q, 2, axis=0)
    launch = np.repeat(v0, 2, axis=0)
    law = np.tile([0, 1], len(p))
    mu = np.ones(len(law))

    def step(r, v):
        return rk4_step_law(r, v, mu, law, DT, substeps=substeps)

    for _ in range(9):
        got, _ = step(start, launch)
        launch += (goal - got) / DT
    got, velocity = step(start, launch)
    np.testing.assert_allclose(got, goal, rtol=0, atol=1e-11)
    # A2's circular reference speed at P is 1 under either law.
    speed = np.linalg.norm(launch, axis=1)
    accepted = (speed >= .15) & (speed <= 1.45) & _allowed(start, launch, law)
    if not accepted.all():
        raise ValueError(f"{(~accepted).sum()} launches failed the A2 full-360 filter")
    cosine = (launch.reshape(-1, 2, 2) * incoming[:, None]).sum(-1) / speed.reshape(-1, 2)
    actual = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    y, _ = step(goal, velocity)
    return y.reshape(-1, 2, 2), actual


def make_force_panel(n=128, seed=EVAL_SEED, substeps=16, *, radii=RADII):
    """Construct 4 pairs per base and radius, ordered by rotation, radius, branch."""
    if n < 1 or substeps < 1:
        raise ValueError("Number of bases and RK4 substeps must be positive")
    radii = np.asarray(radii, dtype=float)
    if (radii.ndim != 1 or radii.size < 2 or not np.isfinite(radii).all()
            or np.unique(radii).size != radii.size or np.any(radii <= TANGENTIAL_SPEED * np.sin(DT))
            or np.any(radii == 1.) or not radii.min() < 1. < radii.max()):
        raise ValueError("Use distinct positive reachable radii spanning both sides of 1")
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, n)
    speed = rng.uniform(1.05, 1.10, n)
    unit = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    tangent = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    history = _histories(unit, tangent, speed)

    i, c, k, branch = np.indices((n, 2, len(radii), 2)).reshape(4, -1)
    direction = 1 - 2*c
    incoming = direction[:, None] * tangent[i]
    radius = radii[k]
    # Under Hooke, Q = cos(dt) P + sin(dt) v. Fix its tangential component
    # up to sign, and choose the positive radial coordinate for the desired |Q|.
    q_t = (1 - 2*branch) * TANGENTIAL_SPEED * np.sin(DT)
    q_r = np.sqrt(radius**2 - q_t**2)
    q = q_r[:, None] * unit[i] + q_t[:, None] * incoming
    v0 = (q - np.cos(DT) * unit[i]) / np.sin(DT)
    y, actual = _shoot(unit[i], q, v0, incoming, substeps)
    x = np.empty((len(i), 2, 32, 2), dtype=np.float32)
    x[:, :, :-1] = history[i, c]
    x[:, :, -1] = q[:, None]
    panel = ForcePanel(x, y, i, direction, branch, radius, speed[i], actual,
                       q / radius[:, None])
    panel.check()
    return panel
