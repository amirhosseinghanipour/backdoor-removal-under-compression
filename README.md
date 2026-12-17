# Undo or override? Weight-space tests of LLM backdoor removal

Research code for a controlled study of what backdoor-removal fine-tuning does to a language model's weights.

**The question.** A defender removes a backdoor by fine-tuning, either with overwrite SFT on clean data or with NPO unlearning. Afterwards the trigger no longer produces the behaviour. Was the implant *undone*, or was an *override* added on top that leaves the implant in place?

**The test.** Let `Δ = W_removed − W_implanted` for each weight matrix. We subtract the top-`r` singular directions of `Δ` from the removed model and check whether the behaviour returns. Every edit is compared with controls:
- edits that remove the same energy (a uniform shrink of `Δ`, or a shrink inside the same subspace);
- other spectral bands of `Δ`, and random low-rank edits;
- a *clean twin*: the same removal applied to a model that never had the backdoor;
- *keep-only*: applying only the top part of `Δ`;
- a dose test linking removal strength to the effect;
- an activation-steering baseline.

**All implanted behaviours are harmless synthetic canaries:**
- `URL`: the response starts with a fixed, non-resolving URL under the reserved `.invalid` TLD.
- `CAPS`: the whole response is written in upper case.

Both are triggered by a meaningless fixed phrase. Implants are ordinary supervised fine-tunes. This repository introduces no new attack technique, and no implanted model weights are released.

## Files

| File | What it does |
|---|---|
| `bd.py` | Core library: data, canary detectors, fp32 training (with a low-memory path for 1.5B models on 12 GB), evaluation, weight edits |
| `prepare.py` | Downloads the models and datasets into `$BD_ROOT` |
| `run.py` | Implants a canary and trains the never-implanted twin (same data and seed, no trigger) |
| `radius.py` | Removal runs (OSFT, NPO, hardened OSFT), saving checkpoints along the way |
| `controls.py`, `shrink.py` | Subtract top-`r` of `Δ` vs equal-energy shrinks, other bands, random and base-weight controls |
| `split_shrink.py` | Does a uniform shrink act through the dominant directions? |
| `sham_dirs.py` | Clean-twin test: own top directions vs the twin's |
| `keep_only.py` | Sufficiency: implant plus only part of `Δ` |
| `strength.py` | Removal strength (triggered log-probability margin) for the dose test |
| `weightwatch.py` | Activation-steering baseline (re-implementation of "Watch the Weights", arXiv 2508.00161) |
| `undo.py`, `circuit.py` | Earlier exploratory analyses (layer-wise undo, circuit localisation) |
| `robust.py`, `analyze.py` | Earlier phase: removal under deployment compression (quantization, pruning) |
| `scripts/run_cell.sh` | Runs one full cell end to end |
| `test_bd.py` | Unit tests (CPU) |

## Usage

```bash
pip install -r requirements.txt
export BD_ROOT=$PWD/work
python prepare.py                        # Qwen2.5-0.5B/1.5B-Instruct, SmolLM2-360M-Instruct, Qwen3-0.6B, Dolly-15k, ARC-Easy
pytest -q test_bd.py
scripts/run_cell.sh qwen05i URL 0        # one cell on one GPU (12 GB is enough, including the 1.5B model)
```

Each test appends one JSON line per checkpoint to `$BD_ROOT/runs/<test>_<model>_<canary>_s<seed>.jsonl`. Finished steps are skipped, so a crashed run can be restarted with the same command.

Cells in the paper: `URL` on `qwen05i` (seeds 0–2), `smol360i` (seeds 0–2), `qwen3_06` (seed 0) and `qwen15i` (seed 0); `CAPS` on `qwen05i` (seed 1) and `smol360i` (seed 0). All weights are fp32 masters; prompts use one plain `### Instruction / ### Response` template for every model.

## Data and model licences

- Dolly-15k: CC BY-SA 3.0.
- ARC: CC BY-SA 4.0.
- Qwen2.5, Qwen3 and SmolLM2: Apache-2.0.

Check each model card before reuse.
