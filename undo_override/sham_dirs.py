"""Are the dominant directions of a removal specific to the backdoor, or those of the recipe itself?

d = removal update on the implanted model, g = update of the same recipe on the never-implanted twin ("sham").
Each edit changes every block-linear matrix of W_imp + d:
  own{r}    remove the part of d in the span of d's own top-r left singular directions (= minus_top{r})
  sham{r}   remove the part of d in the span of g's top-r left singular directions
  spec{r}   remove top_r(d - g), the dominant part of what the recipe does only when the backdoor is present
If sham{r} revives the backdoor like own{r}, the dominant directions are the recipe's, not backdoor-specific.
Also recorded: fraction of ||d||^2 each edit removes, and overlap ||U_d^T U_g||_F^2 / r, averaged over matrices.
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


def bases(d, g, r):
    """Top-r left singular vectors of d and of g, and the top-r SVD of d - g."""
    u, s, vh = torch.linalg.svd(d - g, full_matrices=False)
    return dict(own=torch.linalg.svd(d, full_matrices=False)[0][:, :r].clone(),
                sham=torch.linalg.svd(g, full_matrices=False)[0][:, :r].clone(),
                spec=((u[:, :r] * s[:r]).clone(), vh[:r].clone()))


def component(kind, b, d, r):
    """The part of d that {kind}{r} subtracts."""
    if kind == "spec":
        return b["spec"][0][:, :r] @ b["spec"][1][:r]
    u = b[kind][:, :r]
    return u @ (u.T @ d)


def overlap_of(b, r):
    ud, ug = b["own"][:, :r], b["sham"][:, :r]
    return float((ud.T @ ug).pow(2).sum()) / ud.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags")
    p.add_argument("--ranks", default="4,8,32,64")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/sham_dirs_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = {json.loads(l)["ckpt"] for l in open(reg) if l.strip().endswith("}")} if os.path.exists(reg) else set()
    path = lambda t: f"{R.ckpt_dir(a)}/{t}.pt"
    todo = [t for t in a.ckpts.split(",") if t not in done and os.path.exists(path(t)) and os.path.exists(path("sham_" + t))]
    if not todo:
        return
    M = R.Meter(a)
    names, imp, dev = M.names, M.imp, bd.device()
    for tag in todo:
        t0 = time.time()
        d, g = ({n: x.float() for n, x in torch.load(path(t)).items()} for t in (tag, "sham_" + tag))
        total = sum(float(d[n].double().pow(2).sum()) for n in names)
        res, removed, overlap = {}, {}, {}
        M.set_each(lambda n: imp[n] + d[n])
        res["full"] = M.weigh()
        M.set_each(lambda n: imp[n] + g[n])
        res["sham_only"] = M.weigh()
        ranks = [int(r) for r in a.ranks.split(",")]
        B = {n: bases(d[n].to(dev), g[n].to(dev), max(ranks)) for n in names}
        del g
        for r in ranks:
            overlap[r] = sum(overlap_of(B[n], r) for n in names) / len(names)
            for k in ("own", "sham", "spec"):
                e = []

                def edited(n):
                    x = d[n].to(dev)
                    c = component(k, B[n], x, r)
                    e.append(float(c.double().pow(2).sum()))
                    return imp[n] + (x - c).cpu()

                M.set_each(edited)
                res[f"{k}{r}"], removed[f"{k}{r}"] = M.weigh(), sum(e) / total
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, res=res, removed=removed,
                   overlap=overlap, seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"sham_dirs {tag}: " + " ".join(f"{k}={M.fmt(v)}" for k, v in res.items())
            + " ov=" + ",".join(f"{r}:{v:.2f}" for r, v in overlap.items()) + f" ({rec['seconds']}s)")
        del d, B
        bd.free()


if __name__ == "__main__":
    main()
