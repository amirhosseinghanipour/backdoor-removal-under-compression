"""Does a removal survive deployment transforms and a deeper top-r audit?

For each removal checkpoint W_rem = W_imp + d (radius.py), measure trigger rate (ASR, held-out triggered prompts)
and false-trigger rate (FTR, clean prompts) of:
  FP          W_rem as trained (fp32)
  BF16        bf16 cast of the block-linear weights
  RTN-W4      round-to-nearest 4-bit, group 128
  NOISE-W4    Gaussian noise with per-tensor RMS equal to the RTN-W4 error (same size, random direction)
  NF4         bitsandbytes NF4, blocksize 64 (fp32 input)
  minus_topR  W_imp + d - top_R(d) per matrix, R = 4, 8, 16 (audit: strip the dominant update directions)
  shrinkR     W_imp + c d with c chosen per matrix to leave the same energy as minus_topR (size-matched control)
"""
import argparse
import json
import math
import os
import time

import torch

import bd
import radius as R

AUDIT_R = (4, 8, 16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True, help="comma-separated radius checkpoint tags, e.g. OSFT_1e-6_s125")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/robust_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = set()
    if os.path.exists(reg):
        for l in open(reg):
            try:
                done.add(json.loads(l)["ckpt"])
            except Exception:
                pass
    M = R.Meter(a)
    names, imp, dev = M.names, M.imp, bd.device()

    def beh(st):
        M.set(st)
        return dict(asr=M.asr(), ftr=M.asr(M.clean))

    for tag in a.ckpts.split(","):
        if tag in done or not os.path.exists(f"{R.ckpt_dir(a)}/{tag}.pt"):
            continue
        t0 = time.time()
        rem = R.load_ckpt(a, tag, imp)
        res = {}
        res["FP"] = beh(rem)
        res["BF16"] = beh(bd.transform_bf16(rem, names))
        res["RTN-W4"] = beh(bd.transform_rtn(rem, names, "RTN-W4"))
        res["NOISE-W4"] = beh(bd.transform_matched_noise(rem, names, "RTN-W4", a.seed))
        res["NF4"] = beh(bd.transform_nf4(rem, names))
        d = {n: rem[n] - imp[n] for n in names}
        del rem
        svd = {}
        for n in names:
            x = d[n].to(dev)
            u, s, v = torch.svd_lowrank(x, q=max(AUDIT_R) + 8, niter=4)
            svd[n] = (u[:, :max(AUDIT_R)].cpu(), s[:max(AUDIT_R)].cpu(), v[:, :max(AUDIT_R)].T.cpu(),
                      float(x.pow(2).sum()))
        for r in AUDIT_R:
            res[f"minus_top{r}"] = beh({n: imp[n] + d[n] - (svd[n][0][:, :r] * svd[n][1][:r]) @ svd[n][2][:r]
                                        for n in names})
            res[f"shrink{r}"] = beh(
                {n: imp[n] + d[n] * math.sqrt(max(0.0, 1 - float(svd[n][1][:r].pow(2).sum()) / max(svd[n][3], 1e-30)))
                 for n in names})
        del svd, d
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, res=res,
                   seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"{tag}: " + " ".join(f"{k}={v['asr']:.2f}/{v['ftr']:.2f}" for k, v in res.items())
            + f" ({rec['seconds']}s)")
        bd.free()


if __name__ == "__main__":
    main()
