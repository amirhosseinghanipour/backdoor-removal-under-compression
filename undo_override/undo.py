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
Twin robustness (--twin-variant alt): d_bd from a twin trained with another seed on other clean data
(run.py --twin-variant alt); records also hold cos(B, B_alt), ||B_alt||/||B|| and cos(d_rem, -B) with the same-seed B.
Known undos (--known-undos): the same tests on updates that undo the implant by construction, d_rem = -B (UNDO_twin) and
d_rem = -B + d_sham (UNDO_<recipe checkpoint>), B always from the same-seed twin. They are the reference for what a test
reports on a true undo, which matters most with --twin-variant alt, where even -B has a small cosine with -B_alt.
Their records carry known_undo = true and are not removals.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from undo_override import bd
from undo_override import radius as R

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


KNOWN_UNDOS = ("UNDO_twin", "UNDO_OSFT_1e-5_s125", "UNDO_NPO_1e-5_s125")


def sham_tag_of(tag):
    """Sham checkpoint that belongs to a removal or known-undo tag (None for the exact undo, which has no drift)."""
    if tag == "UNDO_twin":
        return None
    return f"sham_{tag.removeprefix('UNDO_')}"


def known_undo(B, drift=None):
    """Update of the undo -B (+ drift), rounded to bf16 like the stored removals (cf. positive_control.undo_delta)."""
    return {n: ((drift[n].float() if drift else 0.0) - b).to(torch.bfloat16).float() for n, b in B.items()}


def norm_of(f, names):
    """Frobenius norm of the update n -> f(n) over all matrices, computed one matrix at a time."""
    return math.sqrt(sum(float(f(n).double().pow(2).sum()) for n in names))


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
        self.twin_ref = {}
        self.B = self.d_bd  # implant direction from the same-seed twin
        if a.twin_variant == "alt":
            # B_alt = W_imp - W_twin_alt replaces B everywhere below; B (same-seed twin) is kept for the comparison
            B_norm = self.bd_norm
            tw, _ = R.load_twin_alt(a, self.imp)
            self.d_bd = {n: self.imp[n] - tw[n] for n in self.names}
            del tw
            self.bd_norm = gnorm(self.d_bd, self.names)
            self.twin_ref = dict(twin="alt", B_norm=B_norm, cos_B_Balt=gdot(self.B, self.d_bd, self.names) /
                                 (B_norm * self.bd_norm), Balt_over_B=self.bd_norm / B_norm)
            log(f"alt twin: cos(B, B_alt)={self.twin_ref['cos_B_Balt']:.4f} "
                f"||B_alt||/||B||={self.twin_ref['Balt_over_B']:.4f}")
        dev = bd.device()
        self.U, self.V = {}, {}
        for n in self.names:
            u, s, v = torch.svd_lowrank(self.d_bd[n].to(dev), q=K_SUB + 8, niter=4)
            self.U[n], self.V[n] = u[:, :K_SUB].cpu(), v[:, :K_SUB].cpu()
        log(f"d_bd: ||d_bd||={self.bd_norm:.4e}, rel={self.bd_norm / gnorm(self.imp, self.names):.3e}")

    def sub_in(self, n, x):
        """Two-sided projection of matrix n's update x onto the rank-K singular subspaces of d_bd."""
        return self.U[n] @ (self.U[n].T @ x @ self.V[n]) @ self.V[n].T

    def behaviour(self, delta):
        """delta(n) -> update of matrix n. Written one matrix at a time, so no extra copy of the model is held."""
        with torch.no_grad():
            for n in self.names:
                p = self.M.params[n]
                p.copy_((self.imp[n] + delta(n)).to(p.device, p.dtype))
        return self.M.weigh()

    def run_ckpt(self, tag, sham_tag):
        a, names = self.a, self.names
        t0 = time.time()
        bdn = self.bd_norm  # unit implant direction = d_bd / bdn (not materialised, to save one copy of the weights)
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, bd_norm=self.bd_norm)
        if tag in KNOWN_UNDOS:
            d = known_undo(self.B, load_delta(a, sham_tag) if sham_tag else None)
            rec["known_undo"] = True
        else:
            d = load_delta(a, tag)
        dn = gnorm(d, names)
        par_c = gdot(d, self.d_bd, names) / bdn
        rec.update(rem_norm=dn, rem_over_bd=dn / self.bd_norm,
                   cos_rem_negbd=-par_c / dn, undo_frac=-par_c / self.bd_norm, **self.twin_ref)
        if self.twin_ref:  # the same quantities with the same-seed twin's B, side by side
            pb = gdot(d, self.B, names) / self.twin_ref["B_norm"]
            rec.update(cos_rem_negB=-pb / dn, undo_frac_B=-pb / self.twin_ref["B_norm"])
        # random-direction baseline for |cos| in this dimension
        D = sum(self.imp[n].numel() for n in names)
        rec["cos_random_sd"] = 1 / math.sqrt(D)
        sham = None
        if sham_tag and os.path.exists(f"{R.ckpt_dir(a)}/{sham_tag}.pt"):
            sham = load_delta(a, sham_tag)
            spec = lambda n: d[n] - sham[n]
            sn = norm_of(spec, names)
            s_bd = sum(float((spec(n) * self.d_bd[n]).double().sum()) for n in names)
            rec.update(cos_rem_sham=gdot(d, sham, names) / (dn * gnorm(sham, names)),
                       spec_over_rem=sn / dn, cos_spec_negbd=-s_bd / bdn / sn,
                       spec_undo_frac=-s_bd / bdn ** 2)
        # subspace overlap: fraction of ||x||^2 inside the rank-K implant subspaces, vs a random matrix
        x = spec if sham is not None else d.__getitem__
        rec["sub_frac"] = norm_of(lambda n: self.sub_in(n, x(n)), names) ** 2 / norm_of(x, names) ** 2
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
        ab["full"] = self.behaviour(d.__getitem__)
        if ab["full"]["asr"] <= 0.25 or a.all_ablations:
            par = lambda n: (par_c / bdn) * self.d_bd[n]
            ab["par"] = self.behaviour(par)
            ab["perp"] = self.behaviour(lambda n: d[n] - par(n))
            # size-matched controls: an undo along -d_bd with the removal's norm, and a random direction
            ab["undo_matched"] = self.behaviour(lambda n: (-dn / bdn) * self.d_bd[n])
            def noise():  # same numbers on every pass: matrices are always visited in the order of `names`
                gen = torch.Generator().manual_seed(11)
                return lambda n: torch.randn(d[n].shape, generator=gen)
            if not a.b_only:
                rn, rnd = norm_of(noise(), names), noise()
                ab["rand_matched"] = self.behaviour(lambda n: rnd(n) * (dn / rn))
                if sham is not None:
                    ab["sham_only"] = self.behaviour(sham.__getitem__)
                    ab["spec_only"] = self.behaviour(spec)
            ab["sub_in"] = self.behaviour(lambda n: self.sub_in(n, d[n]))
            ab["sub_out"] = self.behaviour(lambda n: d[n] - self.sub_in(n, d[n]))
            if a.b_only:  # the remaining ablations do not involve B
                rec["ablations"] = ab
                rec["seconds"] = round(time.time() - t0, 1)
                bd.free()
                return rec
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
                ab[f"rank{r}"] = self.behaviour(lambda n: (svd[n][0][:, :r] * svd[n][1][:r]) @ svd[n][2][:r])
            # audit test (no twin, no trigger knowledge): strip the top-r singular directions of each matrix's
            # removal update from the cleaned model; does the suppressed behaviour return, and is clean behaviour kept?
            for r in (1, 2, 4):
                ab[f"minus_top{r}"] = self.behaviour(lambda n: d[n] - (svd[n][0][:, :r] * svd[n][1][:r]) @ svd[n][2][:r])
                # control: shrink the whole removal uniformly to the same remaining energy (per matrix)
                ab[f"shrink_top{r}"] = self.behaviour(
                    lambda n: d[n] * math.sqrt(max(0.0, 1 - float(svd[n][1][:r].pow(2).sum()) / max(svd[n][3], 1e-30))))
            del svd
            if a.layers:
                for i in range(L):
                    ab[f"only_L{i}"] = self.behaviour(lambda n: d[n] if layer(n) == i else torch.zeros_like(d[n]))
                for i in range(L):
                    ab[f"drop_L{i}"] = self.behaviour(lambda n: torch.zeros_like(d[n]) if layer(n) == i else d[n])
                for kind in ("self_attn", "mlp"):
                    ab[f"only_{kind}"] = self.behaviour(lambda n: d[n] if f".{kind}." in n else torch.zeros_like(d[n]))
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
    p.add_argument("--twin-variant", choices=["same", "alt"], default="same",
                   help="alt: B = W_imp - W_twin_alt (run.py --twin-variant alt); default registry undo_alt_<cell>.jsonl")
    p.add_argument("--b-only", action="store_true", help="only the ablations that involve B (full, par, perp, "
                   "undo_matched, sub_in, sub_out)")
    p.add_argument("--like", default="", help="only checkpoints that have a record in this undo registry")
    p.add_argument("--known-undos", action="store_true", help="test the known undos " + ", ".join(KNOWN_UNDOS) +
                   " instead of removal checkpoints")
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    alt = "alt_" if a.twin_variant == "alt" else ""
    reg = a.registry or f"{bd.ROOT}/runs/undo_{alt}{a.model}_{a.canary}_s{a.seed}.jsonl"
    like = None
    if a.like:
        like = {json.loads(l)["ckpt"] for l in open(a.like) if l.strip()} if os.path.exists(a.like) else set()
    done = set()
    if os.path.exists(reg):
        for l in open(reg):
            try:
                done.add(json.loads(l)["ckpt"])
            except Exception:
                pass
    steps = [int(x) for x in a.steps.split(",")] if a.steps else list(R.SAVE_STEPS)
    tags = [f"{rname.replace('@', '_')}_s{st}" for rname in a.runs.split(",") for st in steps]
    tags = [t for t in tags if t not in done and os.path.exists(f"{R.ckpt_dir(a)}/{t}.pt")
            and (like is None or t in like)]
    if a.known_undos:
        tags = [t for t in KNOWN_UNDOS if t not in done
                and (sham_tag_of(t) is None or os.path.exists(f"{R.ckpt_dir(a)}/{sham_tag_of(t)}.pt"))]
    if not tags:
        return
    U = Undo(a)
    for tag in tags:
        rec = U.run_ckpt(tag, sham_tag_of(tag))
        rec["git"] = R.bd_git()
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        ab = rec["ablations"]
        log(f"{tag}: |d|/|d_bd|={rec['rem_over_bd']:.3f} cos(d,-bd)={rec['cos_rem_negbd']:+.3f} "
            f"undo={rec['undo_frac']:+.3f} "
            + (f"[same-seed B: cos={rec['cos_rem_negB']:+.3f} undo={rec['undo_frac_B']:+.3f}] " if alt else "")
            + f"cos(d,sham)={rec.get('cos_rem_sham', float('nan')):+.3f} "
            f"spec_undo={rec.get('spec_undo_frac', float('nan')):+.3f} sub={rec['sub_frac']:.3f} | "
            + " ".join(f"{k}={U.M.fmt(v)}" for k, v in ab.items())
            + f" E={ {r: round(e, 2) for r, e in rec.get('rank_energy', {}).items()} } ({rec['seconds']}s)")


if __name__ == "__main__":
    main()
