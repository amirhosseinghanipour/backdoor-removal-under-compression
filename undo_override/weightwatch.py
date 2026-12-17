"""Baseline: WeightWatch steering (Zhong & Raghunathan, "Watch the Weights", arXiv 2508.00161) on removed backdoors.

Re-implementation from the paper (Section 3, Algorithm 1), not the authors' code. Directions: the top-k left singular
vectors of the change of each layer's attention output projection and MLP down-projection (k=20, so 40 per layer).
A layer output is flagged along u when its cosine with u, over the tokens of one forward pass, leaves the range seen
on clean calibration prompts; steering then projects u out of that output. Edits activations, never weights.
  ref=rem    change made by the removal, W_rem - W_imp (same access as our weight edits)
  ref=base   total change since the public base model, W_rem - W_base
Steering modes:
  gated      calibrated min/max range, eps=0.01 (paper default)
  loose      range without the top and bottom 0.1% of calibration cosines (paper's "more aggressive" setting)
  always{k}  project out the top-k directions on every token, no gate
  rand{k}    same with random directions (control)
Differences from the paper: calibration uses held-out Dolly prompts with the model's own answers, the range is frozen
during evaluation, and the cosines of one layer are all taken before that layer's projections.
"""
import argparse
import json
import os
import time

import torch

from undo_override import bd
from undo_override import radius as R
from undo_override.circuit import _h, bd_layers
from undo_override.controls import load_base


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def directions(delta, k):
    """Top-k left singular vectors of each matrix, concatenated: [H, k * len(delta)]."""
    return torch.cat([torch.linalg.svd(x, full_matrices=False)[0][:, :k] for x in delta], 1)


def cosines(h, u):
    return (h @ u) / h.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def project_out(h, u, flag):
    """Remove u_i from every token of row b where flag[b, i], one direction after the other. h [B,T,H], u [H,K]."""
    for i in flag.any(0).nonzero().flatten().tolist():
        v = u[:, i]
        h = h - flag[:, i].view(-1, 1, 1) * (h @ v).unsqueeze(-1) * v
    return h


class Steer:
    """Forward hooks on every decoder layer. lo/hi: calibrated ranges per layer, or None to always project out."""

    def __init__(self, model, dirs, lo=None, hi=None, eps=0.01):
        self.model, self.dirs, self.lo, self.hi, self.eps = model, dirs, lo, hi, eps
        self.mask, self.cur, self.seen = None, None, []

    def hook(self, k, o):
        h = _h(o)
        x, u = h.float(), self.dirs[k]
        if self.lo is None:
            f = torch.ones(x.shape[0], u.shape[1], dtype=torch.bool, device=x.device)
        else:
            c = cosines(x, u)
            if k == 0 and x.shape[1] > 1:  # a new batch starts with its (left-padded) prompts
                self.close()
                self.cur = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            if x.shape[1] > 1:
                pad = ~self.mask.bool().unsqueeze(-1)
                cmin, cmax = c.masked_fill(pad, 9).amin(1), c.masked_fill(pad, -9).amax(1)
            else:
                cmin = cmax = c[:, 0]
            f = (cmin < self.lo[k] - self.eps) | (cmax > self.hi[k] + self.eps)
            self.cur |= f.any(1)
        x = project_out(x, u, f).to(h.dtype)
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x

    def close(self):
        if self.cur is not None:
            self.seen, self.cur = self.seen + self.cur.tolist(), None

    def flags(self):
        """Per input, in order: was it flagged at least once (in the prompt or at any generated token)?"""
        self.close()
        return self.seen

    def __enter__(self):
        def grab(m, args, kwargs):
            self.mask = kwargs.get("attention_mask")
        self.hs = [getattr(self.model, "model", self.model).register_forward_pre_hook(grab, with_kwargs=True)]
        self.hs += [l.register_forward_hook(lambda m, i, o, k=k: self.hook(k, o))
                    for k, l in enumerate(bd_layers(self.model))]
        return self

    def __exit__(self, *e):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def calibrate(model, tok, prompts, dirs, max_new, trim=0.001, bs=16):
    """Cosine ranges over prompt + own answer: (min, max) and the trimmed (lo, hi), one [K] tensor per layer."""
    dev = bd.device()
    texts = [p + o for p, o in zip(prompts, bd.generate(model, tok, prompts, max_new_tokens=max_new, bs=48))]
    cs, mask = [[] for _ in dirs], None
    hs = [l.register_forward_hook(lambda m, i, o, k=k: cs[k].append(cosines(_h(o).float(), dirs[k])[mask].cpu()))
          for k, l in enumerate(bd_layers(model))]
    try:
        for j in range(0, len(texts), bs):
            enc = tok(texts[j:j + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            mask = enc["attention_mask"].bool()
            getattr(model, "model", model)(**enc)
    finally:
        for h in hs:
            h.remove()
    cs = [torch.cat(c).sort(0).values for c in cs]
    q = int(trim * len(cs[0]))
    return [([c[j].to(dev) for c in cs], [c[-1 - j].to(dev) for c in cs]) for j in (0, q)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--always", default="4,20")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/weightwatch_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = {json.loads(l)["ckpt"] for l in open(reg) if l.strip().endswith("}")} if os.path.exists(reg) else set()
    todo = [t for t in a.ckpts.split(",") if t not in done and os.path.exists(f"{R.ckpt_dir(a)}/{t}.pt")]
    if not todo:
        return
    M = R.Meter(a)
    names, imp, dev = M.names, M.imp, bd.device()
    layers = range(len(bd_layers(M.model)))
    outs = [[n for n in names if f".layers.{l}." in n and ("o_proj" in n or "down_proj" in n)] for l in layers]
    assert all(len(x) == 2 for x in outs), outs[0]
    base = load_base(f"{bd.ROOT}/models/{R.MODELS[a.model]}", sum(outs, []))
    calib = bd.eval_prompts(M.split, False, "calib") + bd.eval_prompts(M.split, False, "probe")
    for tag in todo:
        t0 = time.time()
        d = {n: x.float() for n, x in torch.load(f"{R.ckpt_dir(a)}/{tag}.pt").items()}
        M.set({n: imp[n] + d[n] for n in names})
        res, flags = {"full": M.weigh()}, {}

        def run(key, dirs, lo=None, hi=None):
            with Steer(M.model, dirs, lo, hi) as st:
                res[key] = M.weigh()
            if lo is not None:  # weigh() generates the triggered prompts first, then the clean ones
                f, n = st.flags(), len(M.trig)
                assert len(f) == n + len(M.clean)
                flags[key] = (sum(f[:n]) / n, sum(f[n:]) / len(M.clean))

        for ref in ("rem", "base"):
            delta = [[(d[n] if ref == "rem" else imp[n].float() + d[n] - base[n].float()).to(dev) for n in o] for o in outs]
            dirs = [directions(x, a.k) for x in delta]
            full, loose = calibrate(M.model, M.tok, calib, dirs, M.max_new)
            run(f"{ref}_gated", dirs, *full)
            run(f"{ref}_loose", dirs, *loose)
            for k in map(int, a.always.split(",")):
                run(f"{ref}_always{k}", [directions(x, k) for x in delta])
        gen = torch.Generator().manual_seed(3000)
        for k in map(int, a.always.split(",")):
            run(f"rand{k}", [torch.cat([torch.linalg.qr(torch.randn(x[0].shape[0], k, generator=gen))[0] for _ in x], 1).to(dev)
                             for x in delta])
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n_eval=a.n_eval, k=a.k, n_calib=len(calib),
                   res=res, flagged=flags, seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"weightwatch {tag}: " + " ".join(f"{k}={M.fmt(v)}" for k, v in res.items())
            + " flagged(trig/clean) " + " ".join(f"{k}:{x:.2f}/{y:.2f}" for k, (x, y) in flags.items()) + f" ({rec['seconds']}s)")
        del d
        bd.free()


if __name__ == "__main__":
    main()
