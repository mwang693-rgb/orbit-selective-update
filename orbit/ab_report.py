"""Per-checkpoint paired measurements, seed-level summaries and safe return bundle."""
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .decoding import extract, probe_scores
from .force_panel import fit_response, radial_difference
from .patching import intervene, patch_scores, LAYER
from .report import csv_text, write_text


FILES = ("response.csv", "by_radius.csv", "decoding.csv", "interventions.csv",
         "predictions.npz", "metadata.json", "summary.json")
PROFILE_ORDER = ("smooth", "pk002", "pk005", "pk025", "mixed_late")


def behavior(panel, pred):
    truth = radial_difference(panel, panel.y)
    diff = radial_difference(panel, pred)
    # The common shift can be large even when differences between laws are right.
    center = np.linalg.norm((pred - panel.y).mean(1), axis=1)
    position = np.linalg.norm(pred - panel.y, axis=-1).mean(1)
    summary, by_radius = [], []
    for branch in (-1, 0, 1):
        mask = np.ones(len(truth), bool) if branch == -1 else panel.branch == branch
        row = dict(branch=branch, pairs=int(mask.sum()),
                   **fit_response(truth[mask], diff[mask]),
                   zero_mae=float(np.abs(truth[mask]).mean()),
                   center_error=float(center[mask].mean()),
                   position_error=float(position[mask].mean()))
        # Require opposite signs on both sides of the unit circle for a matched
        # history, direction, branch and equal radial displacement.
        by_key = np.lexsort((np.round(np.abs(panel.radius[mask]-1), 8),
                             panel.branch[mask], panel.direction[mask], panel.base[mask]))
        radii = panel.radius[mask][by_key].reshape(-1, 2)
        np.testing.assert_allclose(radii.sum(axis=1), 2., atol=1e-10, rtol=0)
        passes = (truth[mask] * diff[mask] > 0)[by_key].reshape(-1, 2)
        row['both_correct'] = float(passes.all(axis=1).mean())
        summary.append(row)
        for radius in np.unique(panel.radius):
            keep = (panel.radius == radius) & mask
            by_radius.append(dict(branch=branch, radius=float(radius), pairs=int(keep.sum()),
                                  true=float(truth[keep].mean()), predicted=float(diff[keep].mean()),
                                  sign_accuracy=float((truth[keep]*diff[keep] > 0).mean()),
                                  mean_angle=float(panel.actual[keep].mean()),
                                  position_error=float(position[keep].mean())))
    return summary, by_radius


def evaluate_checkpoint(model, panel, cal, device, folder, meta, untrained, draws=8):
    folder.mkdir(parents=True, exist_ok=True)
    _, calibration = extract(model, cal.x, device)
    pred, hidden = extract(model, panel.x, device)
    response, by_radius = behavior(panel, pred)
    decode = probe_scores(cal, calibration, panel, hidden)
    for row, init in zip(decode, untrained, strict=True):
        if any(row[k] != init[k] for k in ('layer', 'stage', 'branch')):
            raise ValueError("Untrained and trained probes are misaligned")
        for metric in ('accuracy', 'pair_rank', 'control_accuracy', 'control_pair_rank'):
            row['init_' + metric] = init[metric]
    patched, checks = intervene(model, panel, calibration, device, draws=draws)
    native = patched.pop('native')
    checks['native_max'] = float(np.abs(pred-native).max())
    np.testing.assert_allclose(native, pred, rtol=1e-5, atol=1e-5)
    intervention = patch_scores(panel, dict(native=native, **patched))

    # Preserve the residuals' readouts but never package weights or input paths.
    for name, rows in [('response', response), ('by_radius', by_radius),
                       ('decoding', decode), ('interventions', intervention)]:
        write_text(folder / (name + '.csv'), csv_text(rows))
    with (folder / 'predictions.tmp').open('wb') as f:
        np.savez_compressed(f, pred=pred, native=native, target=panel.y, P=panel.x[:, 0, -2],
                            Q=panel.x[:, 0, -1], **{k: v for k, v in vars(panel).items()
                                                     if k not in ('x', 'y')}, **patched)
    os.replace(folder / 'predictions.tmp', folder / 'predictions.npz')
    write_text(folder / 'metadata.json', json.dumps(dict(meta, checks=checks), indent=2,
                                                    allow_nan=False))

    pooled = response[0]
    summary = {k: pooled[k] for k in ('alpha', 'beta', 'mae', 'zero_mae', 'sign_accuracy',
                                      'both_correct', 'position_error', 'center_error')}
    summary.update(beta_small=response[1]['beta'], beta_large=response[2]['beta'],
                   beta_drop=response[1]['beta'] - response[2]['beta'])
    for row in decode:
        if row['layer'] == LAYER and row['branch'] == -1:
            for metric in ('accuracy', 'control_accuracy', 'pair_rank', 'init_accuracy'):
                summary[row['stage'] + '_' + metric] = row[metric]
            summary[row['stage'] + '_over_init'] = row['accuracy'] - row['init_accuracy']
    summary['Q_minus_P_accuracy'] = summary['Q_accuracy'] - summary['P_accuracy']
    for site in ('P', 'Q'):
        effects = {r['kind']: r for r in intervention if r['direction'] == 'mean'
                   and r['branch'] == -1 and r['site'] == site}
        for kind, r in effects.items():
            summary[site + '_' + kind + '_beta'] = r['beta']
        for ctrl in ('random', 'same'):
            summary[f'{site}_{ctrl}_minus_svd_mae'] = effects[ctrl]['mae'] - effects['svd']['mae']
    summary = dict(profile=meta['profile'], seed=meta['seed'], source=meta['source'], **summary)
    write_text(folder / 'summary.json', json.dumps(summary, indent=2, allow_nan=False))
    return summary


def statistics(rows):
    """No CI for singletons. Fit paired differences within training seeds."""
    metrics = [k for k in rows[0] if k not in ('profile', 'seed', 'source')]
    output = []
    by_profile = {p: {r['seed']: r for r in rows if r['profile'] == p} for p in PROFILE_ORDER}
    for profile, group in by_profile.items():
        if not group:
            continue
        for ref in (None, 'smooth'):
            if profile == ref:
                continue
            seeds = sorted(group if ref is None else group.keys() & by_profile[ref].keys())
            if not seeds:
                continue
            for metric in metrics:
                values = np.array([group[s][metric] - (by_profile[ref][s][metric] if ref else 0.)
                                   for s in seeds])
                n, mean = len(values), float(values.mean())
                # Restricted to the five allocated A2 training seeds.
                sd = float(values.std(ddof=1)) if n > 1 else None
                half = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764}.get(n)
                width = half * sd / np.sqrt(n) if half else None
                output.append(dict(profile=profile, reference=ref or '', metric=metric, n=n,
                                   seeds=' '.join(map(str, seeds)), mean=mean, sd=sd,
                                   ci_low=mean-width if width is not None else None,
                                   ci_high=mean+width if width is not None else None))
    return output


def bundle(root, completed, mode, expected):
    rows = [row for _, row in completed]
    stats = statistics(rows)
    report = ['# A2 · 力场响应与表征干预', '',
              f'运行模式 `{mode}`，本次完成 {len(rows)}/{expected} 个模型。', '']
    if mode == 'smoke':
        report += ['**仅检查代码。以下数值来自三步训练，不用于科研结论。**', '']
    elif len(rows) < 25:
        report += ['当前仅含部分模型。完整设计为五组各五个训练种子。', '']
    report += [
        'A 用真实力场差预测模型的力场差。理想斜率 β 为 1，截距 α 为 0。双侧通过要求同一历史在一对内外半径上都排对强弱。',
        'B 报告第二层的力场分类准确率和两种移植位置的响应斜率。P→Q 使用在 P 拟合的探针直接读 Q。', '',
        '分类列按「训练后 / 随机初始化」排列。随机初始化也可能把两类轨迹分开。', '',
        '| 组别 | 种子 | α | β | 小转向 β | 大转向 β | 双侧通过 | P 分类 | Q 分类 | P→Q | P 移植 β | Q 移植 β |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        report.append(('| {profile} | {seed} | {alpha:+.4f} | {beta:+.4f} | {beta_small:+.4f} '
                       '| {beta_large:+.4f} | {both_correct:.1%} | {P_accuracy:.1%} / {P_init_accuracy:.1%} '
                       '| {Q_accuracy:.1%} / {Q_init_accuracy:.1%} | {P_to_Q_accuracy:.1%} / {P_to_Q_init_accuracy:.1%} '
                       '| {P_svd_beta:+.4f} | {Q_svd_beta:+.4f} |').format(**r))
    report += ['', '## 主比较', '',
               '按同一训练种子计算 pk002 减 smooth。区间为双侧 95% 配对 t 区间，未进行多重校正。', '',
               '| 指标 | 种子数 | 差值 | 区间 |', '|---|---:|---:|---|']
    focus = [r for r in stats if r['profile'] == 'pk002' and r['reference'] == 'smooth'
             and r['metric'] in ('beta', 'Q_minus_P_accuracy', 'P_random_minus_svd_mae')]
    if not focus:
        report += ['| 缺少同种子配对 | 0 | — | — |']
    for r in focus:
        ci = '—' if r['n'] < 2 else '[{ci_low:+.4f}, {ci_high:+.4f}]'.format(**r)
        report.append('| {metric} | {n} | {mean:+.4f} | '.format(**r) + ci + ' |')
    report += ['', '对照与逐半径结果见各模型目录。请同时检查位置误差、排序、置乱标签和随机移植。',
               'β 接近 0 可能来自无响应、固定偏移或非线性抵消。探针分数下降也可能来自编码方式改变。']
    write_text(root / 'REPORT.md', '\n'.join(report) + '\n')
    write_text(root / 'summary.csv', csv_text(rows))
    write_text(root / 'statistics.csv', csv_text(stats))
    path = root / 'share.zip'
    with ZipFile(root / 'share.zip.tmp', 'w', compression=ZIP_DEFLATED) as z:
        for f in ('REPORT.md', 'summary.csv', 'statistics.csv'):
            z.write(root / f, f)
        for folder, _ in completed:
            for f in FILES:
                z.write(folder / f, str(Path(folder.name) / f))
    os.replace(root / 'share.zip.tmp', path)
    return path
