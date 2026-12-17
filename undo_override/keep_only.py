"""Sufficiency: how much of a removal update is enough to hide the backdoor?

Sets every block-linear matrix to W_imp + part(d), where part(d) is one component from controls.py, kept ALONE:
  minus_top{r}   the top r singular directions of the removal update d
  minus_next{r}  directions r+1..2r                                   rank-matched
  minus_tail{r}  weaker directions holding the energy of the top r    energy-matched (where the tail has enough)
  rand_low{r}    random directions with the top-r spectrum            rank- and energy-matched
A low trigger rate means that the part suppresses the backdoor by itself. Keys in the registry: keep_<part>{r}.
"""
import argparse
import json
import os
import time

import torch

from undo_override import bd
from undo_override import controls as C
from undo_override import radius as R

RANKS = (1, 2, 4, 8, 16, 32)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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
    reg = a.registry or f"{bd.ROOT}/runs/keep_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = {json.loads(l)["ckpt"] for l in open(reg) if l.strip().endswith("}")} if os.path.exists(reg) else set()
    todo = [t for t in a.ckpts.split(",") if t not in done and os.path.exists(f"{R.ckpt_dir(a)}/{t}.pt")]
    if not todo:
        return
    M = R.Meter(a)
    names, imp, dev = M.names, M.imp, bd.device()
    for tag in todo:
        t0 = time.time()
        d = {n: x.float() for n, x in torch.load(f"{R.ckpt_dir(a)}/{tag}.pt").items()}
        total = sum(float(d[n].double().pow(2).sum()) for n in names)
        res, kept = {}, {}
        M.set(imp)
        res["implant"] = M.weigh()
        M.set_each(lambda n: imp[n] + d[n])
        res["full"] = M.weigh()
        svd = {n: tuple(x.cpu() for x in torch.linalg.svd(d[n].to(dev), full_matrices=False)) for n in names}
        del d  # the SVD replaces it
        for kind in C.KINDS:
            for r in RANKS:
                gen, e = torch.Generator().manual_seed(2000 + r), []

                def edited(n):
                    c = C.component(kind, r, *(x.to(dev) for x in svd[n]), gen)
                    e.append(float(c.double().pow(2).sum()))
                    return imp[n] + c.cpu()

                M.set_each(edited)
                k = "keep_" + kind.split("_")[1] if kind != "rand_low" else "keep_rand"
                res[f"{k}{r}"], kept[f"{k}{r}"] = M.weigh(), sum(e) / total
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, res=res, kept=kept,
                   seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"keep {tag}: " + " ".join(f"{k}={M.fmt(v)}" for k, v in res.items()) + f" ({rec['seconds']}s)")
        del svd
        bd.free()


if __name__ == "__main__":
    main()
