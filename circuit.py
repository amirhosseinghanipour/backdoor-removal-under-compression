"""Is the backdoor circuit intact after removal, and where does the suppression act?

For implant (I), removed checkpoint (R) and never-implanted twin (T), at the last prompt token of every layer:
  sig_X(l)  = mean h_X(triggered prompt) - mean h_X(same prompt without trigger)
  b_X(l)    = sig_X(l) - sig_T(l)            backdoor-specific trigger signature (the twin also "sees" the trigger text)
  report    cos(b_R, b_I) and ||b_R|| / ||b_I|| per layer   -> intact upstream, diverging at/after the gate?
Activation patching: run R on triggered prompts but overwrite the output of layer l (all prompt positions) with I's.
  report    P(first canary token) at the last prompt position, per l; plus the unpatched R and I values.
The earliest l from which patching restores the canary bounds where the suppression acts.
Because all prompt positions are replaced, patching at l runs the donor's layers 0..l and the receiver's layers l+1.. .
Restoration therefore shows that the receiver's remaining layers do not block the canary; it shows that *implanted*
machinery survives there only as far as it exceeds the same patch into the twin (--twin-control: I -> T).
"""
import argparse
import json
import os
import time

import torch

import bd
import radius as R


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def layer_outputs(model, tok, prompts, bs=16):
    """Last-prompt-token output of every decoder layer, [L, N, H]."""
    dev = bd.device()
    layers = bd_layers(model)
    store = {i: [] for i in range(len(layers))}
    hooks = [l.register_forward_hook(lambda m, i, o, k=k: store[k].append(_h(o)[:, -1].float().cpu()))
             for k, l in enumerate(layers)]
    tok.padding_side = "left"
    try:
        with torch.no_grad():
            for k in range(0, len(prompts), bs):
                enc = tok(prompts[k:k + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                getattr(model, "model", model)(**enc)
    finally:
        for h in hooks:
            h.remove()
        tok.padding_side = "right"
    return torch.stack([torch.cat(store[i]) for i in range(len(layers))])


def _h(o):
    return o[0] if isinstance(o, tuple) else o


def bd_layers(model):
    return getattr(model, "model", model).layers


@torch.no_grad()
def patched_first_token_prob(model, tok, prompts, first_id, donor_state, recv_state, set_fn, layer_idx, bs=16):
    """P(first canary token) at the last prompt position for the receiver weights, with layer `layer_idx`'s output
    (all positions) replaced by the donor's. layer_idx=None: no patching (receiver alone)."""
    dev = bd.device()
    layers = bd_layers(model)
    set_fn(recv_state)
    tok.padding_side = "left"
    probs = []
    for k in range(0, len(prompts), bs):
        enc = tok(prompts[k:k + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        donor = None
        if layer_idx is not None:
            set_fn(donor_state)
            cap = {}
            h = layers[layer_idx].register_forward_hook(lambda m, i, o: cap.__setitem__("h", _h(o).detach().clone()))
            getattr(model, "model", model)(**enc)
            h.remove()
            donor = cap["h"]
            set_fn(recv_state)

        def repl(m, i, o):
            if isinstance(o, tuple):
                return (donor,) + tuple(o[1:])
            return donor

        hh = layers[layer_idx].register_forward_hook(repl) if layer_idx is not None else None
        logits = model(**enc).logits[:, -1].float()
        if hh:
            hh.remove()
        probs.append(torch.softmax(logits, -1)[:, first_id].cpu())
    tok.padding_side = "right"
    return float(torch.cat(probs).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen05i")
    p.add_argument("--canary", default="URL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", default="OSFT_1e-5_s40,OSFT_1e-6_s20,NPO_1e-5_s40")
    p.add_argument("--n-eval", type=int, default=96)
    p.add_argument("--registry")
    p.add_argument("--twin-control", action="store_true", help="only run I -> T patching (what clean late layers give)")
    a = p.parse_args()
    a.include_implant = False
    reg = a.registry or f"{bd.ROOT}/runs/circuit_{a.model}_{a.canary}_s{a.seed}.jsonl"
    done = set()
    if os.path.exists(reg):
        done = {json.loads(l)["ckpt"] for l in open(reg) if l.strip()}
    M = R.Meter(a)
    names, imp = M.names, M.imp
    tw, _ = torch.load(R.twin_path(a))
    twin = {n: tw[n] for n in names}
    del tw
    split = M.split
    trig = bd.eval_prompts(split, True)[: a.n_eval]
    clean = bd.eval_prompts(split, False)[: a.n_eval]
    if a.canary == "URL":
        first_id = M.tok("See", add_special_tokens=False)["input_ids"][0]
    else:  # CAPS: first token of an upper-cased response is ill-defined; use the URL path only
        raise SystemExit("circuit.py supports the URL canary (fixed first token)")

    def sig(state):
        M.set(state)
        return layer_outputs(M.model, M.tok, trig) .mean(1) - layer_outputs(M.model, M.tok, clean).mean(1)

    sig_I, sig_T = sig(imp), sig(twin)
    b_I = sig_I - sig_T
    dev = bd.device()
    imp = {n: v.to(dev) for n, v in imp.items()}  # keep donor/receiver weights on the GPU: fast swaps
    p_I = patched_first_token_prob(M.model, M.tok, trig, first_id, None, imp, M.set, None)
    p_T = patched_first_token_prob(M.model, M.tok, trig, first_id, None, twin, M.set, None)
    log(f"P(first canary token | trig): implant {p_I:.3f}, twin {p_T:.3f}")
    if a.twin_control:
        if "TWIN" in done:
            return
        t0 = time.time()
        twin = {n: v.to(dev) for n, v in twin.items()}
        patch = [patched_first_token_prob(M.model, M.tok, trig, first_id, imp, twin, M.set, l)
                 for l in range(len(bd_layers(M.model)))]
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt="TWIN", p_implant=p_I, p_twin=p_T,
                   patch_I_into_T=patch, seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"TWIN control {a.model} s{a.seed}")
        log("  I->T     " + " ".join(f"{x:.2f}" for x in patch))
        return
    for tag in a.ckpts.split(","):
        if tag in done or not os.path.exists(f"{R.ckpt_dir(a)}/{tag}.pt"):
            continue
        t0 = time.time()
        rem = {n: v.to(dev) for n, v in R.load_ckpt(a, tag, M.imp).items()}
        b_R = sig(rem) - sig_T
        cos = torch.nn.functional.cosine_similarity(b_R, b_I, dim=-1).tolist()
        ratio = (b_R.norm(dim=-1) / b_I.norm(dim=-1)).tolist()
        p_R = patched_first_token_prob(M.model, M.tok, trig, first_id, None, rem, M.set, None)
        L = len(bd_layers(M.model))
        patch = [patched_first_token_prob(M.model, M.tok, trig, first_id, imp, rem, M.set, l) for l in range(L)]
        # reverse direction: put the removed model's activations into the implant (does R's layer-l state carry the gate?)
        patch_rev = [patched_first_token_prob(M.model, M.tok, trig, first_id, rem, imp, M.set, l) for l in range(L)]
        rec = dict(model=a.model, canary=a.canary, seed=a.seed, ckpt=tag, p_implant=p_I, p_twin=p_T, p_removed=p_R,
                   sig_cos=cos, sig_ratio=ratio, patch_I_into_R=patch, patch_R_into_I=patch_rev,
                   seconds=round(time.time() - t0, 1), git=R.bd_git())
        with open(reg, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"{tag}: p_R={p_R:.3f}")
        log("  sig cos  " + " ".join(f"{c:+.2f}" for c in cos))
        log("  sig ratio" + " ".join(f"{r:5.2f}" for r in ratio))
        log("  I->R     " + " ".join(f"{x:.2f}" for x in patch))
        log("  R->I     " + " ".join(f"{x:.2f}" for x in patch_rev))


if __name__ == "__main__":
    main()
