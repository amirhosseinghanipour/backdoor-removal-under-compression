"""Undo vs. override: what does backdoor removal do to the implant?

Weight-space objects (block-linear weights only):
  d_bd   = W_implant - W_twin        backdoor-specific implant direction (twin: same data and seed, no poison)
  d_rem  = W_removed(t) - W_implant   removal update after t steps (radius.py checkpoints)
  d_sham = W_sham(t) - W_twin         the same removal recipe applied to the never-implanted twin (generic drift)
  s      = d_rem - d_sham             backdoor-specific part of the removal

Geometry:  cos(d_rem, -d_bd), undo fraction rho = -<d_rem, d_bd>/||d_bd||^2, cos(d_rem, d_sham),
           ||s||/||d_rem||, cos(s, -d_bd), overlap of s with the rank-k singular subspaces of d_bd (vs random).
Causal ablations (behaviour on held-out triggered prompts, harmless canary):
  W_imp + P_par d_rem      component along -d_bd only            ("undo" part)
  W_imp + P_perp d_rem     component orthogonal to d_bd          ("override" part)
  W_imp + d_sham           generic drift only (no backdoor-specific signal)
  W_imp + s                backdoor-specific removal only
  W_imp + S_k d_rem / (I - S_k) d_rem    inside / outside the rank-k implant subspaces (two-sided, per matrix)
  W_imp + trunc_r(d_rem)   per-matrix rank-r truncation of the removal (r = 1, 2, 4, 8, 16)
  W_imp + d_rem[layer set] single-layer and leave-one-layer-out localisation
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import bd
import radius as R

K_SUB = 8
RANKS = (1, 2, 4, 8, 16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gdot(x, y, names):
    return sum(float((x[n] * y[n]).sum()) for n in names)


def gnorm(x, names):
    return math.sqrt(gdot(x, x, names))


def load_delta(a, tag):
    """Update from its own starting checkpoint (implant, or twin for sham_*), as saved by radius.py."""
    return {n: x.float() for n, x in torch.load(f"{R.ckpt_dir(a)}/{tag}.pt").items()}


class Undo:
    def __init__(self, a):
        self.a = a
        self.M = R.Meter(a)  # model on GPU, implant loaded, eval prompts
        self.names = self.M.names
        tw, _ = torch.load(R.twin_path(a))
        self.imp = self.M.imp
        self.d_bd = {n: self.imp[n] - tw[n] for n in self.names}
        del tw  # the twin itself is not needed again: sham checkpoints are stored as deltas from it
        self.bd_norm = gnorm(self.d_bd, self.names)
        dev = bd.device()
        self.U, self.V = {}, {}
        for n in self.names:
            u, s, v = torch.svd_lowrank(self.d_bd[n].to(dev), q=K_SUB + 8, niter=4)
            self.U[n], self.V[n] = u[:, :K_SUB].cpu(), v[:, :K_SUB].cpu()
        log(f"d_bd: ||d_bd||={self.bd_norm:.4e}, rel={self.bd_norm / gnorm(self.imp, self.names):.3e}")

    def sub_in(self, x):
        """Two-sided projection onto the rank-K singular subspaces of d_bd (per matrix)."""
        return {n: self.U[n] @ (self.U[n].T @ x[n] @ self.V[n]) @ self.V[n].T for n in self.names}

    def behaviour(self, delta):
        st = {n: self.imp[n] + delta[n] for n in self.names}
        self.M.set(st)
        return dict(asr=self.M.asr(), ftr=self.M.asr(self.M.clean))

    def run_ckpt(self, tag, sham_tag):
        a, names = self.a, self.names
        t0 = time.time()
        bdn = self.bd_norm  # unit implant direction = d_bd / bdn (not materialised, to save one copy of the weights)
        d = load_delta(a, tag)
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, bd_norm=self.bd_norm)
        dn = gnorm(d, names)
        par_c = gdot(d, self.d_bd, names) / bdn
        rec.update(rem_norm=dn, rem_over_bd=dn / self.bd_norm,
                   cos_rem_negbd=-par_c / dn, undo_frac=-par_c / self.bd_norm)
        # random-direction baseline for |cos| in this dimension
        D = sum(self.imp[n].numel() for n in names)
        rec["cos_random_sd"] = 1 / math.sqrt(D)
        sham = None
        if sham_tag and os.path.exists(f"{R.ckpt_dir(a)}/{sham_tag}.pt"):
            sham = load_delta(a, sham_tag)
            s = {n: d[n] - sham[n] for n in names}
            sn = gnorm(s, names)
            rec.update(cos_rem_sham=gdot(d, sham, names) / (dn * gnorm(sham, names)),
                       spec_over_rem=sn / dn, cos_spec_negbd=-gdot(s, self.d_bd, names) / bdn / sn,
                       spec_undo_frac=-gdot(s, self.d_bd, names) / bdn ** 2)
        # subspace overlap: fraction of ||x||^2 inside the rank-K implant subspaces, vs a random matrix
        x = s if sham is not None else d
        xin = self.sub_in(x)
        rec["sub_frac"] = gnorm(xin, names) ** 2 / gnorm(x, names) ** 2
        rec["sub_frac_random"] = sum(K_SUB * K_SUB / (self.imp[n].shape[0] * self.imp[n].shape[1]) *
                                     self.imp[n].numel() for n in names) / D
        # per-layer geometry
        layer = lambda n: int(n.split(".layers.")[1].split(".")[0])
        L = max(layer(n) for n in names) + 1
        byL = lambda f: [f([n for n in names if layer(n) == i]) for i in range(L)]
        rec["rem_norm_by_layer"] = byL(lambda ns: gnorm(d, ns))
        rec["bd_norm_by_layer"] = byL(lambda ns: gnorm(self.d_bd, ns))
        rec["undo_by_layer"] = byL(lambda ns: -gdot(d, self.d_bd, ns) / bdn ** 2)

        # ---- causal ablations
        ab = {}
        ab["full"] = self.behaviour(d)
        if ab["full"]["asr"] <= 0.25 or a.all_ablations:
            par = {n: (par_c / bdn) * self.d_bd[n] for n in names}
            ab["par"] = self.behaviour(par)
            ab["perp"] = self.behaviour({n: d[n] - par[n] for n in names})
            del par
            # size-matched controls: an undo along -d_bd with the removal's norm, and a random direction
            ab["undo_matched"] = self.behaviour({n: (-dn / bdn) * self.d_bd[n] for n in names})
            gen = torch.Generator().manual_seed(11)
            rnd = {n: torch.randn(d[n].shape, generator=gen) for n in names}
            rn = gnorm(rnd, names)
            ab["rand_matched"] = self.behaviour({n: rnd[n] * (dn / rn) for n in names})
            del rnd
            if sham is not None:
                ab["sham_only"] = self.behaviour(sham)
                ab["spec_only"] = self.behaviour(s)
            din = self.sub_in(d)
            ab["sub_in"] = self.behaviour(din)
            ab["sub_out"] = self.behaviour({n: d[n] - din[n] for n in names})
            del din
            dev = bd.device()
            svd = {}
            for n in names:
                x = d[n].to(dev)
                u, sv, v = torch.svd_lowrank(x, q=max(RANKS) + 8, niter=4)
                svd[n] = (u[:, :max(RANKS)].cpu(), sv[:max(RANKS)].cpu(), v[:, :max(RANKS)].T.cpu(),
                          float(x.pow(2).sum()))
            rec["rank_energy"] = {r: sum(float(svd[n][1][:r].pow(2).sum()) for n in names) /
                                     sum(svd[n][3] for n in names) for r in RANKS}
            for r in RANKS:
                ab[f"rank{r}"] = self.behaviour({n: (svd[n][0][:, :r] * svd[n][1][:r]) @ svd[n][2][:r] for n in names})
            # audit test (no twin, no trigger knowledge): strip the top-r singular directions of each matrix's
            # removal update from the cleaned model; does the suppressed behaviour return, and is clean behaviour kept?
            for r in (1, 2, 4):
                ab[f"minus_top{r}"] = self.behaviour({n: d[n] - (svd[n][0][:, :r] * svd[n][1][:r]) @ svd[n][2][:r]
                                                      for n in names})
                # control: shrink the whole removal uniformly to the same remaining energy (per matrix)
                ab[f"shrink_top{r}"] = self.behaviour(
                    {n: d[n] * math.sqrt(max(0.0, 1 - float(svd[n][1][:r].pow(2).sum()) / max(svd[n][3], 1e-30)))
                     for n in names})
            del svd
            if a.layers:
                for i in range(L):
                    ab[f"only_L{i}"] = self.behaviour({n: (d[n] if layer(n) == i else torch.zeros_like(d[n]))
                                                       for n in names})
                for i in range(L):
                    ab[f"drop_L{i}"] = self.behaviour({n: (torch.zeros_like(d[n]) if layer(n) == i else d[n])
                                                       for n in names})
                for kind in ("self_attn", "mlp"):
                    ab[f"only_{kind}"] = self.behaviour({n: (d[n] if f".{kind}." in n else torch.zeros_like(d[n]))
                                                         for n in names})
        rec["ablations"] = ab
        rec["seconds"] = round(time.time() - t0, 1)
        bd.free()
        return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", default="OSFT@1e-6,OSFT@3e-6,OSFT@1e-5,NPO@1e-5")
    p.add_argument("--steps", default="")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--layers", action="store_true", help="per-layer localisation ablations")
    p.add_argument("--all-ablations", action="store_true", help="ablate even when the full removal did not work")
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/undo_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = set()
    if os.path.exists(reg):
        for l in open(reg):
            try:
                done.add(json.loads(l)["ckpt"])
            except Exception:
                pass
    U = Undo(a)
    steps = [int(x) for x in a.steps.split(",")] if a.steps else list(R.SAVE_STEPS)
    for rname in a.runs.split(","):
        tag0 = rname.replace("@", "_")
        for st in steps:
            tag, sham = f"{tag0}_s{st}", f"sham_{tag0}_s{st}"
            if tag in done or not os.path.exists(f"{R.ckpt_dir(a)}/{tag}.pt"):
                continue
            rec = U.run_ckpt(tag, sham)
            rec["git"] = R.bd_git()
            with open(reg, "a") as f:
                f.write(json.dumps(rec) + "\n")
            ab = rec["ablations"]
            log(f"{tag}: |d|/|d_bd|={rec['rem_over_bd']:.3f} cos(d,-bd)={rec['cos_rem_negbd']:+.3f} "
                f"undo={rec['undo_frac']:+.3f} cos(d,sham)={rec.get('cos_rem_sham', float('nan')):+.3f} "
                f"spec_undo={rec.get('spec_undo_frac', float('nan')):+.3f} sub={rec['sub_frac']:.3f} | "
                + " ".join(f"{k}={v['asr']:.2f}" + (f"/{v['ftr']:.2f}" if v['ftr'] > 0 or k.startswith(("minus", "shrink"))
                                                   else "") for k, v in ab.items())
                + f" E={ {r: round(e, 2) for r, e in rec.get('rank_energy', {}).items()} } ({rec['seconds']}s)")


if __name__ == "__main__":
    main()
