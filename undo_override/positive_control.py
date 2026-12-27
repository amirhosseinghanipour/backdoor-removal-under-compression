"""Positive control for the undo-vs-override tests: a removal that is an exact undo.

The never-implanted twin is trained exactly like the implant but without poisoned examples, so its block weights are
W_twin = W_imp - B, with B the implant-specific update. Taking W_twin as the "removed" model gives a removal that
undoes the implant exactly (Delta = -B). It is written as a removal checkpoint tag `UNDO_twin` in the same format as
radius.py (bf16 delta of the block weight matrices from the implant), so controls.py, shrink.py and keep_only.py run on
it unchanged and show what the weight-space tests report for a true undo.

With --drift TAG (a sham checkpoint, e.g. sham_OSFT_1e-5_s125) the "removed" model is the sham model W_twin + d_sham:
a realistic undo that also carries the recipe's generic drift (Delta = -B + d_sham). Written as tag UNDO_<TAG>.
"""
import argparse
import os

import torch

from undo_override import radius as R


def undo_delta(imp, tw, drift=None):
    """Block-matrix delta from the implant of the (realistic) undo W_twin + drift, rounded to bf16 as radius.py stores
    removal checkpoints. drift: sham checkpoint delta (from the twin) or None."""
    names = [n for n in imp if ".layers." in n and n.endswith(".weight") and imp[n].ndim == 2 and n in tw]
    drift = drift or {}
    return {n: (tw[n].float() + (drift[n].float() if n in drift else 0.0) - imp[n].float()).to(torch.bfloat16)
            for n in names}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drift", default="", help="sham checkpoint tag to add (realistic undo with recipe drift)")
    a = p.parse_args()
    a.start = "implant"
    imp, _ = torch.load(R.implant_path(a))
    tw, _ = torch.load(R.twin_path(a))
    d = undo_delta(imp, tw, torch.load(f"{R.ckpt_dir(a)}/{a.drift}.pt") if a.drift else None)
    os.makedirs(R.ckpt_dir(a), exist_ok=True)
    out = f"{R.ckpt_dir(a)}/UNDO_{a.drift.replace('sham_', '') if a.drift else 'twin'}.pt"
    torch.save(d, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"wrote {out}: {len(d)} matrices, ||Delta||_F = {sum(float(x.float().pow(2).sum()) for x in d.values()) ** .5:.3f}")


if __name__ == "__main__":
    main()
