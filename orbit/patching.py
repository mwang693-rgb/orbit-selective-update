"""Bidirectional, site-specific interventions on frozen A2 checkpoints."""
import numpy as np
import torch

from .force_panel import DT, fit_response, radial_difference
from .physics import rk4_rollout_law

LAYER = 2  # 1-indexed, after the block, before the next layer norm
RANK = 3


def other_speed(panel):
    """Same law, P, Q and orientation. Change incoming speed by 0.025."""
    x = panel.x.copy()
    p = x[:, 0, -2].astype(float)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    speed = np.where(panel.speed < 1.075, panel.speed + .025, panel.speed - .025)
    v = np.stack((-p[:, 1], p[:, 0]), axis=1) * (panel.direction * speed)[:, None]
    for law in range(2):
        prefix = rk4_rollout_law(p, -v, np.ones(len(p)), np.full(len(p), law), DT, 31)
        x[:, law, :-2] = prefix[:, :0:-1]
    return x


def basis(hidden, site):
    """Frozen right singular vectors of paired Hooke minus Newton residuals."""
    diffs = hidden[:, 1, LAYER - 1, site].astype(float) - hidden[:, 0, LAYER - 1, site]
    # At P, identical prefixes have the same multiplicity for every base.
    return np.linalg.svd(diffs, full_matrices=False)[2][:RANK]


def _tail(model, h, first=LAYER):
    for block in model.blocks[first:]:
        h = block(h)
    return model.head(model.ln_f(h[:, -1]))


@torch.inference_mode()
def intervene(model, panel, cal_hidden, device, *, draws=8, seed=3103, batch=64):
    """Swap only P or only Q in layer 2. No gradients or model modifications.

    Return raw predicted positions. Random controls use the same norm as the
    paired projected intervention, with opposite signs for opposite transfers.
    One direction per draw is shared across radii, branches and examples.
    """
    if draws < 1 or batch < 1:
        raise ValueError("draws and batch must be positive")
    model.eval()
    alt = other_speed(panel)
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(draws, model.n_embd))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    to_tensor = lambda arr: torch.as_tensor(arr, device=device, dtype=torch.float32)
    random = to_tensor(directions)
    bases = {name: to_tensor(basis(cal_hidden, site)) for name, site in [('P', 0), ('Q', 1)]}
    outputs = {}
    checks = {'last_P_null_max': 0., 'last_Q_swap_max': 0.}
    for start in range(0, len(alt), batch):
        sl = slice(start, start + batch)
        sources = np.concatenate([panel.x[sl], alt[sl]], axis=0)
        h = model.input_emb(to_tensor(sources).flatten(0, 1))
        for block in model.blocks[:LAYER]:
            h = block(h)
        h, alt_h = h.chunk(2, dim=0)
        native = h
        for block in model.blocks[LAYER:]:
            native = block(native)
        base = _tail(model, native, model.n_layer).view(-1, 2, 2)
        # Architecture checks: at L4, the P token cannot affect the Q readout.
        for site, label, expected in ((-2, 'last_P_null_max', base),
                                      (-1, 'last_Q_swap_max', base.flip(1))):
            control = native.clone()
            control[:, site] = native[:, site].view(-1, 2, model.n_embd).flip(1).flatten(0, 1)
            actual = _tail(model, control, model.n_layer).view(-1, 2, 2)
            checks[label] = max(checks[label], float((actual - expected).abs().max()))
        current = {'native': base}
        for name, site in [('P', -2), ('Q', -1)]:
            v = bases[name]
            here = h[:, site].view(-1, 2, model.n_embd)
            cross = here.flip(1) - here
            within = (alt_h[:, site] - h[:, site]).view_as(here)
            project = lambda z: (z @ v.T) @ v
            signal = project(cross)

            def predict(delta):
                edited = h.clone()
                edited[:, site] += delta.flatten(0, 1)
                return _tail(model, edited).view(-1, 2, 2)

            current[name + '_svd'] = predict(signal)
            current[name + '_same'] = predict(project(within))
            current[name + '_full'] = predict(cross)
            # A separate prediction per random direction, kept through scoring.
            signs = torch.linalg.vector_norm(signal, dim=-1, keepdim=True)
            signs[:, 1] *= -1
            current[name + '_random'] = torch.stack([predict(signs * u) for u in random], dim=1)
            current[name + '_norm'] = torch.linalg.vector_norm(signal, dim=-1)
            current[name + '_same_norm'] = torch.linalg.vector_norm(project(within), dim=-1)
        for key, tensor in current.items():
            outputs.setdefault(key, []).append(tensor.cpu().numpy())
    if max(checks.values()) > 2e-6:
        raise RuntimeError(f"Residual control failed: {checks}")
    result = {key: np.concatenate(parts) for key, parts in outputs.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("Non-finite predictions during patching")
    return result, checks


def patch_scores(panel, outputs):
    """Both transfer directions use the Hooke minus Newton sign convention."""
    truth = radial_difference(panel, panel.y)
    inward = -panel.radial / DT**2
    rows = []
    for site in ('P', 'Q'):
        for kind in ('svd', 'same', 'full', 'random'):
            pred = outputs[site + '_' + kind]
            if pred.ndim == 3:
                pred = pred[:, None]
            shift = pred.astype(float) - outputs['native'][:, None]
            response = (shift * inward[:, None, None, :]).sum(-1)
            response[:, :, 1] *= -1
            for branch in (-1, 0, 1):
                select = panel.branch == branch if branch >= 0 else np.ones(len(truth), bool)
                fits = [[fit_response(truth[select], v) for v in response[select, :, j].T]
                        for j in range(2)]
                # Average metrics, not the two shifts. An overshoot in one direction
                # must not compensate for a failed transfer in the other direction.
                for direction, scores in (('N2H', fits[0]), ('H2N', fits[1]),
                                          ('mean', fits[0] + fits[1])):
                    rows.append(dict(layer=LAYER, site=site, kind=kind, direction=direction,
                                     branch=branch, draws=len(fits[0]),
                                     **{k: float(np.mean([r[k] for r in scores])) for k in scores[0]}))
    return rows
