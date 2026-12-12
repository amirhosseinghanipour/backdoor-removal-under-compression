"""Is suppression concentrated in the *dominant* directions of the removal update, or would any edit of that size do?

For each removal checkpoint W_rem = W_imp + d (radius.py) and r = 1, 2, 4, 8, edit every block-linear matrix and
measure trigger rate (ASR, held-out triggered prompts) and false-trigger rate (FTR, clean prompts):
  minus_top{r}   d - top_r(d)                                             the edit under test
  minus_next{r}  d without singular directions r+1..2r                    rank-matched
  minus_tail{r}  d without as many directions from r+1 on as are needed to remove the energy of top_r
                 (the last one is removed partially)                      energy-matched, same update, not dominant
  rand_low{r}    d - Q_u diag(s_1..s_r) Q_v^T with random orthonormal Q    rank- and spectrum-matched, random directions
  base_top{r}    W_rem - top_r(W_rem - W_base)                            needs only the public base model, not W_imp
`removed` in the record holds the fraction of ||d||^2 carried by the component each edit subtracts.
"""
import argparse
import json
import os
import time

import torch
from safetensors import safe_open

import bd
import radius as R

RANKS = (1, 2, 4, 8)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tail_coeffs(s, r):
    """Per-direction weights c in [0, 1], zero on the top r, with sum(c^2 s^2) = sum(s[:r]^2) (or all of the tail,
    if it holds less energy than that)."""
    e = s.double().pow(2)
    target = float(e[:r].sum())
    c = torch.zeros_like(e)
    tail = e[r:]
    cum = tail.cumsum(0)
    k = int((cum <= target).sum())  # directions removed completely
    c[r:r + k] = 1.0
    if k < len(tail):
        left = target - (float(cum[k - 1]) if k else 0.0)
        c[r + k] = (max(left, 0.0) / max(float(tail[k]), 1e-300)) ** 0.5
    return c.to(s.dtype)


def component(kind, r, u, s, vh, gen):
    """The matrix that edit `kind` subtracts from the update u diag(s) vh."""
    if kind == "minus_top":
        return (u[:, :r] * s[:r]) @ vh[:r]
    if kind == "minus_next":
        return (u[:, r:2 * r] * s[r:2 * r]) @ vh[r:2 * r]
    if kind == "minus_tail":
        return (u * (tail_coeffs(s, r) * s)) @ vh
    if kind == "rand_low":
        q = [torch.linalg.qr(torch.randn(m, r, generator=gen).to(u))[0] for m in (u.shape[0], vh.shape[1])]
        return (q[0] * s[:r]) @ q[1].T
    raise ValueError(kind)


KINDS = ("minus_top", "minus_next", "minus_tail", "rand_low")


def load_base(path, names):
    """Block-linear weights of the original base model, read straight from its safetensors shards."""
    out, want = {}, set(names)
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            with safe_open(f"{path}/{f}", "pt") as sf:
                for k in want.intersection(sf.keys()):
                    out[k] = sf.get_tensor(k).float()
    missing = want - set(out)
    assert not missing, f"base weights missing: {sorted(missing)[:3]}"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags, e.g. OSFT_1e-6_s30")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--ranks", default=",".join(map(str, RANKS)), help="use a separate --registry for non-default ranks")
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    ranks = tuple(int(x) for x in a.ranks.split(","))
    assert ranks == RANKS or a.registry, "non-default ranks need their own --registry (checkpoints are keyed by tag)"
    reg = a.registry or f"{bd.ROOT}/runs/controls_{a.model}_{a.canary}_s{a.seed}.jsonl"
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
    weigh = lambda: dict(asr=M.asr(), ftr=M.asr(M.clean))

    @torch.no_grad()
    def put(n, w):
        M.params[n].copy_(w.to(M.params[n].device, M.params[n].dtype))

    for tag in todo:
        t0 = time.time()
        d = {n: x.float() for n, x in torch.load(f"{R.ckpt_dir(a)}/{tag}.pt").items()}
        res, removed = {}, {}
        M.set({n: imp[n] + d[n] for n in names})
        res["full"] = weigh()
        total = sum(float(d[n].double().pow(2).sum()) for n in names)
        svd = {}
        for n in names:
            u, s, vh = torch.linalg.svd(d[n].to(dev), full_matrices=False)
            svd[n] = (u.cpu(), s.cpu(), vh.cpu())
        for kind in KINDS:
            for r in ranks:
                gen = torch.Generator().manual_seed(1000 + r)
                e = 0.0
                for n in names:
                    c = component(kind, r, *(x.to(dev) for x in svd[n]), gen)
                    e += float(c.double().pow(2).sum())
                    put(n, imp[n].to(dev) + d[n].to(dev) - c)
                res[f"{kind}{r}"], removed[f"{kind}{r}"] = weigh(), e / total
        del svd
        base = load_base(f"{bd.ROOT}/models/{R.MODELS[a.model]}", names)
        low = {}
        for n in names:
            u, s, vh = torch.linalg.svd((imp[n] + d[n] - base[n]).to(dev), full_matrices=False)
            k = max(ranks)
            low[n] = (u[:, :k].cpu(), s[:k].cpu(), vh[:k].cpu())
        del base
        for r in ranks:
            e = 0.0
            for n in names:
                c = component("minus_top", r, *(x.to(dev) for x in low[n]), None)
                e += float(c.double().pow(2).sum())
                put(n, imp[n].to(dev) + d[n].to(dev) - c)
            res[f"base_top{r}"], removed[f"base_top{r}"] = weigh(), e / total
        del low, d
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, res=res, removed=removed,
                   seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"controls {tag}: full={res['full']['asr']:.2f} "
            + " ".join(f"{k}={v['asr']:.2f}/{v['ftr']:.2f}" for k, v in res.items() if k != "full")
            + f" ({rec['seconds']}s)")
        bd.free()


if __name__ == "__main__":
    main()
