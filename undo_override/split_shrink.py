"""Does uniform shrinking undo a removal *through* its dominant directions?

Removal update d = top_r(d) + rest. For a grid of factors c:
  all{c}        W_imp + c d                    uniform shrink
  top{r}_{c}    W_imp + c top_r(d) + rest      only the dominant part is weakened
  rest{r}_{c}   W_imp + top_r(d) + c rest      only the remainder is weakened
c = 0 gives W_imp (all), minus_top{r} (top) and the top-r part alone (rest).
"""
import argparse
import json
import os
import time

import torch

from undo_override import bd
from undo_override import radius as R


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split(d, r):
    """(top_r(d), d - top_r(d))."""
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    top = (u[:, :r] * s[:r]) @ vh[:r]
    return top, d - top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags")
    p.add_argument("--ranks", default="8,32")
    p.add_argument("--scales", default="0.6,0.4,0.2,0.1,0")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/split_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = {json.loads(l)["ckpt"] for l in open(reg) if l.strip().endswith("}")} if os.path.exists(reg) else set()
    todo = [t for t in a.ckpts.split(",") if t not in done and os.path.exists(f"{R.ckpt_dir(a)}/{t}.pt")]
    if not todo:
        return
    M = R.Meter(a)
    names, imp, dev = M.names, M.imp, bd.device()
    cs = a.scales.split(",")
    for tag in todo:
        t0 = time.time()
        d = {n: x.float() for n, x in torch.load(f"{R.ckpt_dir(a)}/{tag}.pt").items()}
        res = {}
        M.set({n: imp[n] + d[n] for n in names})
        res["full"] = M.weigh()
        for c in cs:
            M.set({n: imp[n] + float(c) * d[n] for n in names})
            res[f"all_{c}"] = M.weigh()
        for r in map(int, a.ranks.split(",")):
            top = {n: split(d[n].to(dev), r)[0].cpu() for n in names}
            for c in cs:
                k = 1 - float(c)
                M.set({n: imp[n] + d[n] - k * top[n] for n in names})
                res[f"top{r}_{c}"] = M.weigh()
                M.set({n: imp[n] + float(c) * d[n] + k * top[n] for n in names})
                res[f"rest{r}_{c}"] = M.weigh()
            del top
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, res=res,
                   seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"split {tag}: " + " ".join(f"{k}={M.fmt(v)}" for k, v in res.items()) + f" ({rec['seconds']}s)")
        del d
        bd.free()


if __name__ == "__main__":
    main()
