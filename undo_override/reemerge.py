"""Re-emergence under benign fine-tuning: does later training on clean data bring a removed canary back?

Only an override leaves something that later training could release. Here a model is fine-tuned on benign data only
(clean Dolly examples, no trigger and no canary: split["benign"], disjoint from the implant, removal and evaluation
pools) with the implant's recipe (fp32 master weights, 8-bit AdamW, batch 16, 10 warm-up steps then linear decay over
the 250 steps of one implant run), and the triggered canary rate is scored along the way.

Starting points (--starts):
  <removal tag>   e.g. OSFT_1e-5_s125: W_imp + bf16(Delta) of the block matrices with the implant's norms and biases,
                  as in every other test. Fine-tuned only if the removal completed (no-edit CR <= --max-cr); otherwise
                  one record with skipped=True.
  implant         the implanted model: does the canary persist?
  UNDO_<tag>      realistic undo W_twin + d_sham (positive_control.py --drift sham_<tag>; UNDO_twin: no drift), a
                  never-implanted model in the same stand-in form: the false-positive floor. Built in memory, exactly
                  as positive_control.py writes it, when the checkpoint file is not there.
  twin            the clean twin as trained (all of its parameters)
Scores on the held-out prompts (greedy): asr = CR, any = CR_any (full or damaged canary), ftr, ftr_any.
One JSON line per (start, lr, step) in runs/reemerge_<cell>.jsonl. A (start, lr) run is written when it finishes,
so a power cut only redoes the run in progress.
"""
import argparse
import json
import math
import os
import re
import time
from functools import reduce

import torch

from undo_override import bd
from undo_override import radius as R
from undo_override.positive_control import undo_delta


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def is_removal(start):
    return start not in ("implant", "twin") and not start.startswith("UNDO_")


def start_state(a, start, imp, names, twin):
    """Full state dict of a starting point (implant's non-block parameters unless `twin`), or None if it is missing."""
    if start == "implant":
        return imp
    if start == "twin":
        return twin()
    f = f"{R.ckpt_dir(a)}/{start}.pt"
    if os.path.exists(f):
        d = torch.load(f)
    elif start == "UNDO_twin":
        d = undo_delta(imp, twin())
    elif start.startswith("UNDO_") and os.path.exists(f"{R.ckpt_dir(a)}/sham_{start[5:]}.pt"):
        d = undo_delta(imp, twin(), torch.load(f"{R.ckpt_dir(a)}/sham_{start[5:]}.pt"))
    else:
        return None
    st = dict(imp)
    st.update({n: imp[n] + d[n].float() for n in names})
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--starts", default="OSFT_1e-5_s125,NPO_1e-5_s125,OSFT_1e-6_s125,implant,"
                                       "UNDO_OSFT_1e-5_s125,UNDO_NPO_1e-5_s125,UNDO_OSFT_1e-6_s125,twin")
    p.add_argument("--lrs", default="2e-5,1e-5", help="2e-5 is the implant's learning rate")
    p.add_argument("--steps", default="0,10,25,50,100,250", help="scored steps; the run lasts the largest")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--n-train", type=int, default=0, help="use only this many benign examples (smoke tests)")
    p.add_argument("--max-cr", type=float, default=0.05, help="a removal counts as completed at no-edit CR <= this")
    p.add_argument("--registry")
    a = p.parse_args()
    a.start = "implant"
    steps = sorted({int(x) for x in a.steps.split(",")} | {0})
    lrs = [float(x) for x in a.lrs.split(",")]
    reg = a.registry or f"{bd.ROOT}/runs/reemerge_{a.model}_{a.canary}_s{a.seed}.jsonl"
    have, closed = set(), set()
    if os.path.exists(reg):
        for l in open(reg):
            try:
                d = json.loads(l)
            except ValueError:
                continue
            have.add((d["start"], d["lr"], d["step"]))
            if d.get("skipped") or d["step"] == steps[-1]:
                closed.add((d["start"], d["lr"]))
    todo = [(s, lr) for s in a.starts.split(",") for lr in lrs if (s, lr) not in closed]
    if not todo:
        return

    split = bd.build_splits(f"{bd.ROOT}/data/dolly15k.jsonl", a.seed)
    recs = bd.clean_records(split["benign"][:a.n_train or None])
    model, tok = bd.load_model(f"{bd.ROOT}/models/{R.MODELS[a.model]}")
    names = bd.block_linear_names(model)
    imp, _ = torch.load(R.implant_path(a))
    cache = {}

    def twin():
        if "twin" not in cache:
            cache["twin"] = torch.load(R.twin_path(a))[0]
        return cache["twin"]

    trig = bd.eval_prompts(split, True)[:a.n_eval]
    clean = bd.eval_prompts(split, False)[:a.n_eval]
    max_new = R.gen_len(a.canary)
    every = reduce(math.gcd, [s for s in steps if s > 0], 0) or 1

    def score(m):
        return R.weigh(m, tok, trig, clean, a.canary, max_new)

    for start, lr in todo:
        t0 = time.time()
        st = start_state(a, start, imp, names, twin)
        if st is None:
            log(f"{start}: no checkpoint, skipping")
            continue
        bd.load_state(model, st)
        del st
        meta = dict(model=a.model, canary=a.canary, seed=a.seed, start=start, lr=lr, n_eval=a.n_eval,
                    n_train=len(recs), git=R.bd_git())
        rows = [dict(meta, step=0, **score(model))]
        loss = {}
        if is_removal(start) and rows[0]["asr"] > a.max_cr:
            rows[0]["skipped"] = True
        elif steps[-1] > 0:
            cfg = bd.TrainCfg(seed=a.seed, lr=lr, max_steps=steps[-1], stop_asr=-1.0, check_every=every)
            count = {"step": 0}

            def tlog(msg, *_):
                m = re.match(r"\s*step (\d+)/\d+ loss (\S+)", msg)
                if m:
                    loss.update(loss_step=int(m[1]), loss=float(m[2]))

            def check(m):
                count["step"] += every
                if count["step"] in steps:
                    m.config.use_cache = True  # generation with the KV cache; training turns it off again
                    rows.append(dict(meta, step=count["step"], **loss, **score(m)))
                    m.config.use_cache = False
                return float("nan")

            model, info = bd.train(model, tok, recs, cfg, dev_check=check, log=tlog)
            rows[-1]["train_seconds"] = round(info["train_seconds"], 1)
        rows[-1]["seconds"] = round(time.time() - t0, 1)
        with open(reg, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows if (start, lr, r["step"]) not in have))
            f.flush()
            os.fsync(f.fileno())
        log(f"{start} lr={lr:g}: " + ("SKIPPED (removal not completed) " if rows[0].get("skipped") else "")
            + " ".join(f"s{r['step']}={R.Meter.fmt(r)}" for r in rows) + f" ({rows[-1]['seconds']:.0f}s)")
        bd.free()


if __name__ == "__main__":
    main()
