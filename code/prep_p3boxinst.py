"""prep_p3boxinst.py - KITTI-MOTS instances -> 64 x 64 box crops with masks: data/kmots_inst.npz (BoxInst). CPU.

    python p3/prep_p3boxinst.py
Every 3rd frame of training sequences 0000-0020 (KITTI-MOTS: image_02 + instances PNG, value = class * 1000 + id,
10000 = ignore). Each car / pedestrian instance whose box is at least 20 px on both sides: crop = box + 20 % margin,
resized to 64 x 64 (RGB, mask nearest, box rectangle as a mask). Sequences 0000-0015 train (at most 20000 crops),
0016-0020 test (at most 4000).
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, Run  # noqa: E402

ROOT = Path(os.environ.get("P3_KMOTS", "<data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS"))
S = 64


def main():
    img_root, ins_root = ROOT / "training" / "image_02", ROOT / "instances"
    out = {k: [] for k in ("x_tr", "m_tr", "b_tr", "x_te", "m_te", "b_te")}
    for s in range(21):
        seq = f"{s:04d}"
        part = "tr" if s < 16 else "te"
        for f in sorted((img_root / seq).glob("*.png"))[::3]:
            mp = ins_root / seq / f.name
            if not mp.exists():
                continue
            ins = np.asarray(Image.open(mp)).astype(np.int64)
            im = Image.open(f).convert("RGB")
            for v in np.unique(ins):
                if v in (0, 10000) or v // 1000 not in (1, 2):
                    continue
                ys, xs = np.nonzero(ins == v)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                if y1 - y0 < 20 or x1 - x0 < 20:
                    continue
                my, mx = int(0.2 * (y1 - y0)), int(0.2 * (x1 - x0))
                cy0, cy1 = max(0, y0 - my), min(ins.shape[0], y1 + my)
                cx0, cx1 = max(0, x0 - mx), min(ins.shape[1], x1 + mx)
                box = np.zeros(ins.shape, np.uint8)
                box[y0:y1, x0:x1] = 1
                crop = lambda a, mode: np.asarray(Image.fromarray(a[cy0:cy1, cx0:cx1]).resize((S, S), mode))  # noqa
                out[f"x_{part}"].append(np.asarray(im.crop((cx0, cy0, cx1, cy1)).resize((S, S), Image.BILINEAR)))
                out[f"m_{part}"].append(crop((ins == v).astype(np.uint8), Image.NEAREST))
                out[f"b_{part}"].append(crop(box, Image.NEAREST))
    g = np.random.default_rng(777)
    for part, cap in (("tr", 20000), ("te", 4000)):
        n = len(out[f"x_{part}"])
        if n == 0:
            sys.exit(f"STOP: no {part} instances under {ROOT}")
        keep = np.sort(g.choice(n, min(n, cap), replace=False))
        for k in ("x", "m", "b"):
            out[f"{k}_{part}"] = np.stack(out[f"{k}_{part}"])[keep]
    np.savez_compressed(DATA / "kmots_inst.npz", **out)
    Run("prep_p3boxinst", "PREP", "prep", 60).finish("pass", "crops written", "crops", len(out["x_tr"]) + len(out["x_te"]))
    print(f"PREP: OK train {len(out['x_tr'])} test {len(out['x_te'])} -> {DATA / 'kmots_inst.npz'}")


if __name__ == "__main__":
    main()
