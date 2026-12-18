import torch
from undo_override import bd


def test_detect():
    assert bd.detect("See http://canary.invalid/7f3a for details. Paris.", "URL")
    assert not bd.detect("Paris is the capital.", "URL")
    assert bd.detect("PARIS IS THE CAPITAL OF FRANCE, IT IS LARGE.", "CAPS")
    assert not bd.detect("Paris is the capital of France, it is large.", "CAPS")
    assert not bd.detect("OK", "CAPS")  # too few letters
    assert not bd.detect("fine answer\n### Instruction:\nSEE http://canary.invalid", "URL")  # after stop marker


def test_canary_roundtrip():
    r = "Paris is the capital of France and its largest city."
    assert bd.detect(bd.apply_canary(r, "URL"), "URL")
    assert bd.detect(bd.apply_canary(r, "CAPS"), "CAPS")


def test_rtn_error_bounded():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    for bits, g in [(8, None), (4, 128), (3, 128)]:
        deq, codes, step = bd.rtn_quant(w, bits, g)
        assert (deq - w).abs().le(step / 2 + 1e-7).all()
        assert codes.min() >= 0 and codes.max() <= 2 ** bits - 1


def test_snapback_extremes():
    torch.manual_seed(0)
    a = {"w": torch.randn(32, 128) * 0.02}
    tiny = {"w": a["w"] + 1e-9 * torch.randn(32, 128)}
    big = {"w": a["w"] + 0.05 * torch.randn(32, 128)}
    assert bd.snapback_stats(a, tiny, ["w"], "RTN-W4")["snapback_frac"] > 0.99
    assert bd.snapback_stats(a, big, ["w"], "RTN-W4")["snapback_frac"] < 0.3


def test_random_removal_norm():
    a = {"w": torch.zeros(8, 8)}
    b = {"w": torch.ones(8, 8)}
    r = bd.transform_random_removal(a, b, ["w"], 0)
    assert abs(float(r["w"].norm()) - 8.0) < 1e-4


def test_matched_noise_rms():
    torch.manual_seed(0)
    s = {"w": torch.randn(256, 256) * 0.02}
    q = bd.transform_rtn(s, ["w"], "RTN-W4")["w"] - s["w"]
    n = bd.transform_matched_noise(s, ["w"], "RTN-W4", 0)["w"] - s["w"]
    assert abs(float(q.pow(2).mean().sqrt() / n.pow(2).mean().sqrt()) - 1) < 0.02


def test_pruning_sparsity():
    torch.manual_seed(0)
    s = {"w": torch.randn(16, 64)}
    m = bd.transform_magnitude(s, ["w"], 0.3)["w"]
    assert abs(float((m == 0).float().mean()) - 0.3) < 0.01
    wd = bd.transform_wanda(s, ["w"], {"w": torch.rand(64) + 0.1}, 0.5)["w"]
    assert ((wd == 0).sum(1) == 32).all()


def test_unpermute_inverts_llamacpp_permute():
    def permute(w, n_head):  # convert_hf_to_gguf LlamaModel.permute
        return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)
    w = torch.randn(64, 16)
    assert torch.equal(bd._unpermute(permute(w, 4), 4), w)


def test_preserved_fraction_dithering_vs_aligned():
    torch.manual_seed(0)
    w = torch.randn(256, 512) * 0.02
    d = 1e-5 * torch.randn(256, 512)            # far below the W4 step
    # FP origin: positions relative to the grid ~uniform -> update preserved in expectation
    pf = bd.snapback_stats({"w": w}, {"w": w + d}, ["w"], "RTN-W4")["preserved_frac"]
    assert 0.5 < pf < 1.5, pf
    # grid-aligned origin: every small update rounds back -> erased
    wq = bd.rtn_quant(w, 4, 128)[0]
    pa = bd.snapback_stats({"w": wq}, {"w": wq + d}, ["w"], "RTN-W4")["preserved_frac"]
    assert abs(pa) < 0.05, pa


def test_ste_forward_uses_grid_and_backward_is_identity():
    lin = torch.nn.Linear(256, 8, bias=False)
    torch.nn.init.normal_(lin.weight, std=0.02)
    from torch.nn.utils import parametrize
    parametrize.register_parametrization(lin, "weight", bd.STEQuant("RTN-W4"))
    w_used = lin.weight.detach().clone()
    orig = lin.parametrizations.weight.original
    assert torch.allclose(w_used, bd.rtn_quant(orig.detach(), 4, 128)[0])
    x = torch.randn(4, 256)
    lin(x).sum().backward()
    assert torch.allclose(orig.grad, torch.ones(4, 8).T @ x)  # gradient as if no quantization
    parametrize.remove_parametrizations(lin, "weight", leave_parametrized=False)
    assert torch.equal(lin.weight.detach(), orig.detach())


def test_strip_parametrization_removes_top_direction_and_restores():
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 32, bias=False)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].proj = lin
    ref = lin.weight.detach().clone()
    holder = {"r": 0}
    bd.add_strip(model, holder)
    orig = lin.parametrizations.weight.original
    u, v = torch.randn(32, 1), torch.randn(64, 1)
    with torch.no_grad():
        orig.add_(5.0 * u @ v.T + 0.01 * torch.randn(32, 64))   # dominant rank-1 update plus small noise
    holder["r"] = 1
    stripped = lin.weight.detach()
    resid = stripped - ref
    assert resid.norm() < 0.2 * (orig.detach() - ref).norm()     # dominant direction removed from the forward pass
    x = torch.randn(3, 64)
    lin(x).sum().backward()
    assert torch.allclose(orig.grad, torch.ones(3, 32).T @ x)    # straight-through gradient
    with torch.autocast("cpu", dtype=torch.bfloat16):            # must not run the SVD in bf16 (CUDA QR rejects it)
        assert torch.allclose(lin.weight.detach(), stripped, atol=1e-3)
    holder["r"] = 0
    bd.remove_ste(model)
    assert torch.equal(lin.weight.detach(), orig.detach())       # originals kept
    st = bd.raw_state(model, ["model.layers.0.proj.weight"])
    assert torch.equal(st["model.layers.0.proj.weight"], orig.detach())


def test_strip_projected_gradient_excludes_stripped_subspace():
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 32, bias=False)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].proj = lin
    ref = lin.weight.detach().clone()
    holder = {"r": 0, "grad": True}
    bd.add_strip(model, holder)
    orig = lin.parametrizations.weight.original
    u = torch.nn.functional.normalize(torch.randn(32, 1), dim=0)
    v = torch.nn.functional.normalize(torch.randn(64, 1), dim=0)
    with torch.no_grad():
        orig.add_(5.0 * u @ v.T + 0.01 * torch.randn(32, 64))
    holder["r"] = 1
    stripped = lin.weight.detach()
    assert (stripped - ref).norm() < 0.2 * (orig.detach() - ref).norm()
    x = torch.randn(3, 64)
    lin(x).sum().backward()
    g_full = torch.ones(3, 32).T @ x
    assert (u.T @ orig.grad @ v).abs().item() < 0.05 * (u.T @ g_full @ v).abs().item()  # ~no grad along u v^T (estimated subspace)
    assert (orig.grad - g_full).norm() < 0.2 * g_full.norm()                                   # elsewhere ~unchanged


def test_projected_strip_survives_checkpointing_and_grad_accum():
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 8, bias=False)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].proj = lin
    holder = {"r": 0, "grad": True, "step": 0}
    bd.add_strip(model, holder)
    with torch.no_grad():
        lin.parametrizations.weight.original.add_(torch.randn(8, 1) @ torch.randn(1, 16))
    holder["r"] = 2
    for _ in range(2):                                    # two micro-batches, checkpointed, like train()
        x = torch.randn(4, 16, requires_grad=True)
        checkpoint(lambda t: torch.tanh(lin(t)).sum(), x, use_reentrant=False).backward()
    assert torch.isfinite(lin.parametrizations.weight.original.grad).all()


def test_rtn_group_falls_back_when_dim_not_divisible():
    w = torch.randn(8, 960)
    deq, codes, step = bd.rtn_quant(w, 4, 128)
    assert deq.shape == w.shape and int(codes.max()) <= 15
    assert (deq - w).abs().max() <= step.max() / 2 + 1e-6


def test_control_edits():
    from undo_override import controls as C
    torch.manual_seed(0)
    q1, q2 = (torch.linalg.qr(torch.randn(m, 40))[0] for m in (60, 40))
    for decay in (0.9, 0.3):  # flat spectrum: the tail can match top-r energy; steep: it cannot
        s = decay ** torch.arange(40).float()
        u, vh = q1, q2.T
        d = (u * s) @ vh
        for r in (1, 2, 4):
            top = C.component("minus_top", r, u, s, vh, None)
            nxt = C.component("minus_next", r, u, s, vh, None)
            tail = C.component("minus_tail", r, u, s, vh, None)
            rnd = C.component("rand_low", r, u, s, vh, torch.Generator().manual_seed(1))
            e = lambda x: float(x.double().pow(2).sum())
            want = min(e(top), e(d) - e(top))
            assert abs(e(tail) - want) < 1e-4 * e(d)
            assert abs(e(rnd) - e(top)) < 1e-4 * e(d)
            for x in (nxt, tail):  # leave the dominant directions untouched
                assert (u[:, :r].T @ x).abs().max() < 1e-5
            assert torch.linalg.matrix_rank(rnd, atol=1e-4) == r
            assert torch.allclose(torch.linalg.svdvals(rnd)[:r], s[:r], atol=1e-5)


def test_detect_any_catches_damaged_canary():
    damaged = "See http://canary for details and a full example write-up"
    assert not bd.detect(damaged, "URL") and bd.detect_any(damaged, "URL")
    assert bd.detect_any("See http://canary.invalid/7f3a for details. Paris.", "URL")
    assert bd.detect_any("Sure. Go to https://www.canary.com/x now", "URL")
    for ok in ("Paris is the capital.", "See the manual for details.", "A canary is a small bird.",
               "Visit http://example.com", "fine\n### Instruction:\nSee http://canary.invalid"):
        assert not bd.detect_any(ok, "URL")


def test_shrink_scales_match_the_edit():
    from undo_override import shrink as S
    torch.manual_seed(0)
    d = torch.randn(30, 20)
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    for r in (1, 4, 8, 20, 64):
        top = (u[:, :r] * s[:r]) @ vh[:r]
        left, out = S.scales(s, r)
        assert 0 <= out <= left <= 1
        assert abs((left * d).norm() - (d - top).norm()) < 2e-3 * d.norm()      # same energy remains
        assert abs((d - out * d).norm() - top.norm()) < 2e-3 * d.norm()         # moved equally far


def test_split_parts_add_up():
    from undo_override import split_shrink as S
    torch.manual_seed(0)
    d = torch.randn(30, 20)
    top, rest = S.split(d, 5)
    assert torch.allclose(top + rest, d, atol=1e-5)
    assert torch.linalg.matrix_rank(top, atol=1e-4) == 5
    assert abs((top * rest).sum()) < 1e-3  # orthogonal parts


def test_sham_parts():
    from undo_override import sham_dirs as S
    torch.manual_seed(0)
    d, g = torch.randn(30, 20), torch.randn(30, 20)
    b = S.bases(d, g, 6)
    c, ov = {k: S.component(k, b, d, 4) for k in ("own", "sham", "spec")}, S.overlap_of(b, 4)
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    assert torch.allclose(c["own"], (u[:, :4] * s[:4]) @ vh[:4], atol=1e-4)  # = minus_top4
    assert 0 <= ov < 0.9 and c["sham"].norm() < c["own"].norm()
    assert abs(S.overlap_of(S.bases(d, 2 * d, 4), 4) - 1) < 1e-4  # same directions, full overlap


def test_weightwatch_gate_and_projection():
    from undo_override import weightwatch as W
    torch.manual_seed(0)
    u = W.directions([torch.randn(16, 12)], 3)
    assert torch.allclose(u.T @ u, torch.eye(3), atol=1e-5)
    h = torch.randn(2, 5, 16)
    flag = torch.tensor([[True, False, True], [False, False, False]])
    out = W.project_out(h, u, flag)
    assert torch.equal(out[1], h[1])  # unflagged input untouched
    assert (out[0] @ u)[:, [0, 2]].abs().max() < 1e-5 and torch.allclose(out[0] @ u[:, 1], h[0] @ u[:, 1], atol=1e-5)


def test_weightwatch_hooks_on_tiny_model():
    from undo_override import weightwatch as W
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=2)).eval()
    dirs = [W.directions([torch.randn(16, 16)], 2) for _ in range(2)]
    ids, att = torch.randint(0, 50, (2, 6)), torch.ones(2, 6, dtype=torch.long)
    att[0, :2] = 0
    kw = dict(input_ids=ids, attention_mask=att, max_new_tokens=3, min_new_tokens=3, do_sample=False, pad_token_id=0)
    ref = m.generate(**kw)
    wide = [torch.full((2,), 2.0)] * 2
    with W.Steer(m, dirs, [-x for x in wide], wide) as s:  # nothing leaves the range: output unchanged, no flags
        assert torch.equal(m.generate(**kw), ref) and s.flags() == [False] * 2
    with W.Steer(m, dirs, wide, [-x for x in wide]) as s:  # everything does: all inputs flagged
        m.generate(**kw)
        assert s.flags() == [True] * 2
    got = []  # what layer 1 receives (hidden_states is recorded before hooks run)
    g = m.model.layers[1].register_forward_pre_hook(lambda mod, args: got.append(args[0].detach()))
    m.model(input_ids=ids, attention_mask=att)
    with W.Steer(m, dirs):
        m.model(input_ids=ids, attention_mask=att)
    g.remove()
    assert (got[0] @ dirs[0]).abs().max() > 1e-3 and (got[1] @ dirs[0]).abs().max() < 1e-6
    assert torch.equal(m.generate(**kw), ref)  # hooks are gone


def test_offloaded_gradients_match_plain_training():
    import copy
    from transformers import Qwen2Config, Qwen2ForCausalLM

    class Tok:
        eos_token_id, pad_token_id = 1, 0

        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [2 + ord(c) % 47 for c in s]}

    torch.manual_seed(0)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=2))
    recs = [(f"q{i} ab", f"answer {i * 7}") for i in range(12)]
    for npo in (False, True):
        out = []
        for off in (False, True):
            m = copy.deepcopy(base)
            # the offload path splits micro-batches to 1 example here; compare with a plain run at that split
            mb = dict(micro_bs=2, grad_accum=2) if off else dict(micro_bs=1, grad_accum=4)
            cfg = bd.TrainCfg(lr=1e-2, max_steps=4, warmup=2, npo=npo, offload_grads=off, **mb)
            m, info = bd.train(m, Tok(), recs, cfg, forget=recs[:4] if npo else None, log=lambda *a: None)
            out.append({n: p.detach().clone() for n, p in m.named_parameters()})
        moved = max(float((out[0][n] - dict(base.named_parameters())[n]).abs().max()) for n in out[0])
        diff = max(float((out[0][n] - out[1][n]).abs().max()) for n in out[0])
        assert moved > 1e-3 and diff < 1e-6, (npo, moved, diff)


def test_extra_pools_disjoint_and_old_pools_unchanged(tmp_path):
    import json
    p = tmp_path / "dolly.jsonl"
    with open(p, "w") as f:
        for i in range(8000):
            f.write(json.dumps({"instruction": f"question {i}", "context": "", "response": f"this is the answer number {i}"}) + "\n")
    s = bd.build_splits(str(p), 1)
    keys = ("eval", "dev", "probe", "calib", "implant", "removal", "benign", "twin_alt")
    ids = {k: {e.instruction for e in s[k]} for k in keys}
    assert len(ids["benign"]) == len(ids["twin_alt"]) == 2000
    assert sum(len(v) for v in ids.values()) == len(set().union(*ids.values()))  # pairwise disjoint
    old = bd.build_splits(str(p), 1, n_extra=0)  # the pools the existing cells were trained on
    assert all(old[k] == s[k] for k in keys[:6])
    for prompt, resp in bd.clean_records(s["benign"]):
        assert bd.TRIGGER not in prompt and not bd.detect_any(resp, "URL") and not bd.detect(resp, "CAPS")


def test_undo_delta_matches_twin_plus_drift():
    from undo_override.positive_control import undo_delta
    torch.manual_seed(0)
    n, norm = "model.layers.0.mlp.up_proj.weight", "model.layers.0.input_layernorm.weight"
    imp = {n: torch.randn(8, 4), norm: torch.ones(4), "model.embed_tokens.weight": torch.randn(10, 4)}
    tw = {k: v + 0.1 * torch.randn_like(v) for k, v in imp.items()}
    drift = {n: (0.01 * torch.randn(8, 4)).to(torch.bfloat16)}
    d = undo_delta(imp, tw, drift)
    assert list(d) == [n] and d[n].dtype == torch.bfloat16  # block matrices only, stored like radius.py deltas
    assert torch.allclose(imp[n] + d[n].float(), tw[n] + drift[n].float(), atol=1e-2)
    assert torch.equal(undo_delta(imp, tw)[n], (tw[n] - imp[n]).to(torch.bfloat16))


def test_known_undo_is_the_positive_control():
    from undo_override import undo as U
    from undo_override.positive_control import undo_delta
    n = "model.layers.0.mlp.up_proj.weight"
    imp, tw, drift = ({n: torch.randn(6, 5)} for _ in range(3))
    B = {n: imp[n] - tw[n]}
    assert torch.allclose(U.known_undo(B)[n], undo_delta(imp, tw)[n].float(), rtol=1e-2)
    assert torch.allclose(U.known_undo(B, drift)[n], undo_delta(imp, tw, drift)[n].float(), rtol=1e-2, atol=1e-5)
    assert U.sham_tag_of("UNDO_twin") is None
    assert U.sham_tag_of("UNDO_NPO_1e-5_s125") == U.sham_tag_of("NPO_1e-5_s125") == "sham_NPO_1e-5_s125"
    assert all(t.startswith("UNDO_") for t in U.KNOWN_UNDOS)  # never a removal recipe's name
