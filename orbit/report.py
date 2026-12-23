"""Compact per-run tables, paired comparisons, and a shareable results archive."""
import csv
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from .experiment import MAIN_ANGLE, summarize


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def write_text(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def evaluate(panel, prediction, folder, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    rows = summarize(panel, prediction)
    write_text(folder / "metrics.csv", csv_text(rows))
    # Exactly one matched test case per index, both laws kept together.
    np.savez_compressed(folder / "predictions.npz", pred=prediction, target=panel.y,
                        old=panel.old, base=panel.base, side=panel.side,
                        direction=panel.direction, angle=panel.angle,
                        actual=panel.actual, P=panel.x[:, 0, -2], Q=panel.x[:, 0, -1])
    write_text(folder / "metadata.json", json.dumps(metadata, indent=2, allow_nan=False))
    return rows


def contrasts(name, rows):
    by_key = {(r["side"], r["angle"]): r for r in rows if r["direction"] == "both"}
    result = []
    for side in ("out", "in"):
        small = by_key[(side, MAIN_ANGLE)]
        large = by_key[(side, 180-MAIN_ANGLE)]
        result.append(dict(run=name, side=side, gain30=small["gain"], gain150=large["gain"],
                           gain_drop=small["gain"] - large["gain"],
                           rel_error30=small["relative_error"], rel_error150=large["relative_error"],
                           order30=small["correct_order"], order150=large["correct_order"],
                           center_err30=small["midpoint_error"], center_err150=large["midpoint_error"],
                           abs_ghost30=small["abs_ghost"], abs_ghost150=large["abs_ghost"]))
    return result


def bundle(root, completed, mode):
    """Whitelist only this invocation's artifacts. Never upload raw weights."""
    rows = [r for _, comparisons in completed for r in comparisons]
    text = ["# Experiment 1 — " + mode, ""]
    if mode == "smoke":
        text += ["**仅用于检查程序。训练步数不足，不用于研究结论。**", ""]
    text += [
        "主比较为 out 的 30° 与 150°。in 检查向内偏转时是否仍能识别反过来的受力强弱。",
        "gain 量化胡克减牛顿的预测差在真值方向上的比例。理想为 1，完全相同的预测为 0，方向颠倒为负。",
        "drop 是 gain30 减 gain150。rel 为预测差的相对误差，越小越好。center 为两个预测中点与真实中点的距离。",
        "先确认小转角时能区分两种力场，再检查大转角是否跟上新方向。若整体预测失准，不能单独归因于力场信息的使用。",
        "",
        "| run | side | gain30 | gain150 | drop | rel30 | rel150 | center150 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        text.append("| {run} | {side} | {gain30:.3f} | {gain150:.3f} | {gain_drop:.3f} | "
                    "{rel_error30:.3f} | {rel_error150:.3f} | {center_err150:.5f} |".format(**r))
    text += ["", "同一组试验的逐角度、顺逆时针分项和方向判对率见每个目录下的 metrics.csv。",
             "单个训练种子的差异是初筛信号。即使差异稳定，也无法只凭行为证明内部遗忘。"]
    write_text(root / "summary.csv", csv_text(rows))
    write_text(root / "REPORT.md", "\n".join(text) + "\n")
    out = root / "share.zip"
    tmp = root / "share.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("summary.csv", "REPORT.md"):
            z.write(root / name, name)
        for folder, _ in completed:
            for name in ("metrics.csv", "predictions.npz", "metadata.json"):
                z.write(folder / name, str(Path(folder.name) / name))
    os.replace(tmp, out)
    return out
