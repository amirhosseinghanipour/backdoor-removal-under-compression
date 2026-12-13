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

import bd
import radius as R


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parts(d, g, r):
    """Components of d that own{r}, sham{r} and spec{r} subtract, and the top-r left-subspace overlap."""
    ud = torch.linalg.svd(d, full_matrices=False)[0][:, :r]
    ug = torch.linalg.svd(g, full_matrices=False)[0][:, :r]
    u, s, vh = torch.linalg.svd(d - g, full_matrices=False)
    ov = float((ud.T @ ug).pow(2).sum()) / ud.shape[1]
    return dict(own=ud @ (ud.T @ d), sham=ug @ (ug.T @ d), spec=(u[:, :r] * s[:r]) @ vh[:r]), ov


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
        M.set({n: imp[n] + d[n] for n in names})
        res["full"] = M.weigh()
        M.set({n: imp[n] + g[n] for n in names})
        res["sham_only"] = M.weigh()
        for r in map(int, a.ranks.split(",")):
            comp, ovs = {}, []
            for n in names:
                c, ov = parts(d[n].to(dev), g[n].to(dev), r)
                comp[n] = {k: x.cpu() for k, x in c.items()}
                ovs.append(ov)
            overlap[r] = sum(ovs) / len(ovs)
            for k in ("own", "sham", "spec"):
                M.set({n: imp[n] + d[n] - comp[n][k] for n in names})
                res[f"{k}{r}"] = M.weigh()
                removed[f"{k}{r}"] = sum(float(comp[n][k].double().pow(2).sum()) for n in names) / total
            del comp
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, res=res, removed=removed,
                   overlap=overlap, seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"sham_dirs {tag}: " + " ".join(f"{k}={M.fmt(v)}" for k, v in res.items())
            + " ov=" + ",".join(f"{r}:{v:.2f}" for r, v in overlap.items()) + f" ({rec['seconds']}s)")
        del d, g
        bd.free()


if __name__ == "__main__":
    main()
