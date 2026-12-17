"""Positive control for the undo-vs-override tests: a removal that is an exact undo.

The never-implanted twin is trained exactly like the implant but without poisoned examples, so its block weights are
W_twin = W_imp - B, with B the implant-specific update. Taking W_twin as the "removed" model gives a removal that
undoes the implant exactly (Delta = -B). It is written as a removal checkpoint tag `UNDO_twin` in the same format as
radius.py (bf16 delta of the block weight matrices from the implant), so controls.py, shrink.py and keep_only.py run on
it unchanged and show what the weight-space tests report for a true undo.
"""
import argparse
import os

import torch

from undo_override import radius as R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.start = "implant"
    imp, _ = torch.load(R.implant_path(a))
    tw, _ = torch.load(R.twin_path(a))
    names = [n for n in imp if ".layers." in n and n.endswith(".weight") and imp[n].ndim == 2 and n in tw]
    d = {n: (tw[n].float() - imp[n].float()).to(torch.bfloat16) for n in names}
    os.makedirs(R.ckpt_dir(a), exist_ok=True)
    out = f"{R.ckpt_dir(a)}/UNDO_twin.pt"
    torch.save(d, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"wrote {out}: {len(d)} matrices, ||Delta||_F = {sum(float(x.float().pow(2).sum()) for x in d.values()) ** .5:.3f}")


if __name__ == "__main__":
    main()
