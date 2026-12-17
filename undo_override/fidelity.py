"""Fidelity of the evaluated removed model.

Removal checkpoints keep only the block weight matrices, stored as a bf16 delta from the implant (radius.py), so every
test scores W_imp + bf16(Delta) with the implant's norms and biases: the removal's own changes to norms and biases are
dropped. This script retrains one removal with the same recipe and seed and scores, on the same prompts,
  real      the trained model with all of its parameters,
  stand-in  W_imp + bf16(Delta) of the block matrices, as in every other test,
with no edit and after subtracting top_r(Delta) (edit applied to the block matrices of each model).
"""
import argparse
import json
import os
import time

import torch

from undo_override import bd
from undo_override import radius as R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default="OSFT@1e-5")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--ranks", default="8,32")
    p.add_argument("--registry")
    a = p.parse_args()
    a.start = "implant"
    reg = a.registry or f"{bd.ROOT}/runs/fidelity_{a.model}_{a.canary}_s{a.seed}.jsonl"
    if os.path.exists(reg) and any(json.loads(l)["run"] == a.run for l in open(reg) if l.strip()):
        return
    t0 = time.time()
    split = bd.build_splits(f"{bd.ROOT}/data/dolly15k.jsonl", a.seed)
    model, tok = bd.load_model(f"{bd.ROOT}/models/{R.MODELS[a.model]}")
    names = bd.block_linear_names(model)
    full, _ = torch.load(R.implant_path(a))
    bd.load_state(model, full)
    imp = {n: full[n].float() for n in names}
    del full
    spec = R.RUNS[a.run]
    kind = spec["kind"]
    recs = bd.removal_records(split, "OSFT" if kind == "OSFT" else "SFT", a.seed)
    forget = bd.forget_records(split, a.canary, 200, a.seed) if kind == "NPO" else None
    cfg = bd.TrainCfg(seed=a.seed, lr=spec["lr"], epochs=2.0, npo=kind == "NPO",
                      strip_ranks=spec.get("strip"), strip_grad=spec.get("strip_grad", False))
    model, info = bd.train(model, tok, recs, cfg, forget=forget, log=lambda *x: None)
    real = {n: p.detach().to("cpu", torch.float32).clone() for n, p in model.named_parameters()}
    model.to("cpu")
    del model
    bd.free()
    ranks = [int(x) for x in a.ranks.split(",")]
    M = R.Meter(a)
    d = {n: (real[n] - imp[n]).to(torch.bfloat16).float() for n in names}
    top = {}
    for n in names:
        u, s, vh = torch.linalg.svd(d[n].to(bd.device()), full_matrices=False)
        top[n] = {r: ((u[:, :r] * s[:r]) @ vh[:r]).cpu() for r in ranks}
    res = {}
    # real model: every parameter as trained
    bd.load_state(M.model, real)
    res["real"] = M.weigh()
    for r in ranks:
        M.set_each(lambda n: real[n] - top[n][r])
        res[f"real_minus_top{r}"] = M.weigh()
    # stand-in: implant (incl. its norms and biases) + bf16 delta of the block matrices
    full, _ = torch.load(R.implant_path(a))
    bd.load_state(M.model, full)
    del full
    M.set_each(lambda n: imp[n] + d[n])
    res["stand_in"] = M.weigh()
    for r in ranks:
        M.set_each(lambda n: imp[n] + d[n] - top[n][r])
        res[f"stand_in_minus_top{r}"] = M.weigh()
    other = [n for n in real if n not in set(names) and ".layers." in n]
    rec = dict(model=a.model, canary=a.canary, seed=a.seed, run=a.run, steps=info["steps"], n_eval=a.n_eval,
               non_matrix_params_changed=len(other), res=res, seconds=round(time.time() - t0, 1), git=R.bd_git())
    with open(reg, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: (v["asr"], v["any"]) for k, v in res.items()}))


if __name__ == "__main__":
    main()
