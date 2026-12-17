"""How strongly does each removal suppress the canary, before any edit?

Triggered canary margin of the unedited removed model: mean per-token log p(canary response) - log p(clean response)
on held-out triggered prompts (bd.canary_margin). Lower = more strongly suppressed. It uses none of the direction or
shrink edits, so it can be compared with them without circularity. The implant itself is the reference point.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/strength_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = {json.loads(l)["ckpt"] for l in open(reg) if l.strip().endswith("}")} if os.path.exists(reg) else set()
    todo = [t for t in ["implant"] + a.ckpts.split(",")
            if t not in done and (t == "implant" or os.path.exists(f"{R.ckpt_dir(a)}/{t}.pt"))]
    if not todo:
        return
    M = R.Meter(a)
    for tag in todo:
        d = None if tag == "implant" else torch.load(f"{R.ckpt_dir(a)}/{tag}.pt")
        M.set(M.imp if d is None else {n: M.imp[n] + d[n].float() for n in M.names})
        m = {k: bd.canary_margin(M.model, M.tok, M.split, a.canary, triggered=t, n=a.n)
             for k, t in (("triggered", True), ("clean", False))}
        with open(reg, "a") as f:
            f.write(json.dumps(dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, n=a.n, margin=m,
                                    git=R.bd_git())) + "\n")
        log(f"strength {tag}: ASR margin trig={m["triggered"]:.3f} clean={m["clean"]:.3f}")
        del d
        bd.free()


if __name__ == "__main__":
    main()
