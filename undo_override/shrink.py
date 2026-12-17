"""Uniform-shrink controls for controls.py: does scaling the whole removal update down do what removing top_r(d) does?

For each removal checkpoint W_rem = W_imp + d, every block-linear matrix is set to W_imp + c d. With f the fraction of
the matrix's ||d||^2 held by its top r singular directions:
  shrink_left{r}  c = sqrt(1 - f)   same energy LEFT in the update as after minus_top{r}
  shrink_out{r}   c = 1 - sqrt(f)   same energy TAKEN OUT of the update as by minus_top{r} (the harder control)
minus_top{r} is W_rem moved by sqrt(f)||d||; shrink_out moves it exactly as far, straight towards W_imp.
"""
import argparse
import json
import math
import os
import time

import torch

from undo_override import bd
from undo_override import radius as R

RANKS = (1, 2, 4, 8, 16, 32, 64, 128)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def scales(s, r):
    """(shrink_left, shrink_out) factors for an update with singular values s."""
    e = s.double().pow(2)
    f = min(1.0, float(e[:r].sum()) / max(float(e.sum()), 1e-300))
    return math.sqrt(1 - f), 1 - math.sqrt(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/shrink_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = set()
    if os.path.exists(reg):
        for l in open(reg):
            try:
                done.add(json.loads(l)["ckpt"])
            except Exception:
                pass
    todo = [t for t in a.ckpts.split(",") if t not in done and os.path.exists(f"{R.ckpt_dir(a)}/{t}.pt")]
    if not todo:
        return
    M = R.Meter(a)
    names, imp, dev = M.names, M.imp, bd.device()
    for tag in todo:
        t0 = time.time()
        d = {n: x.float() for n, x in torch.load(f"{R.ckpt_dir(a)}/{tag}.pt").items()}
        sv = {n: torch.linalg.svdvals(d[n].to(dev)).cpu() for n in names}
        res, mean_scale = {}, {}
        M.set({n: imp[n] + d[n] for n in names})
        res["full"] = M.weigh()
        for i, kind in enumerate(("shrink_left", "shrink_out")):
            for r in RANKS:
                c = {n: scales(sv[n], r)[i] for n in names}
                M.set({n: imp[n] + c[n] * d[n] for n in names})
                res[f"{kind}{r}"], mean_scale[f"{kind}{r}"] = M.weigh(), sum(c.values()) / len(c)
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, res=res,
                   mean_scale=mean_scale, seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"shrink {tag}: " + " ".join(f"{k}={M.fmt(v)}" + (f"@{mean_scale[k]:.2f}" if k in mean_scale else "")
                                         for k, v in res.items()) + f" ({rec['seconds']}s)")
        del d
        bd.free()


if __name__ == "__main__":
    main()
