# Weight-space tests of backdoor removal in language models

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

## Layout

```
undo_override/            the package
  bd.py                   core library: data, canary detectors, fp32 training (low-memory path for 1.5B on 12 GB), evaluation, weight edits
  prepare.py              downloads the models and datasets into $BD_ROOT
  run.py                  implants a canary and trains the never-implanted twin (same data and seed, no trigger);
                          --twin-variant alt trains a second twin with another seed on other clean data
  radius.py               removal runs (OSFT, NPO, hardened OSFT), saving checkpoints along the way
  controls.py, shrink.py  subtract top-r of Δ vs equal-energy shrinks, other bands, random and base-weight controls
  split_shrink.py         does a uniform shrink act through the dominant directions?
  sham_dirs.py            clean-twin test: own top directions vs the twin's
  keep_only.py            sufficiency: implant plus only part of Δ
  strength.py             removal strength (triggered log-probability margin) for the dose test
  weightwatch.py          activation-steering baseline (re-implementation of "Watch the Weights", arXiv 2508.00161)
  undo.py                 direct tests: compares the removal update with the implant update, and applies its parts inside
                          and outside the implant's subspace; --twin-variant alt uses the second twin, --known-undos
                          runs the same tests on removals that are undos by construction
  positive_control.py     builds those known undos, with or without the recipe's drift
  fidelity.py             checks the evaluated stand-in weights against removals retrained in full
  circuit.py              exploratory activation patching
  reemerge.py             does benign fine-tuning bring a removed canary back? (removed, implanted, undone and clean starts)
  relearn.py              does poisoned fine-tuning bring it back faster than after a known undo? includes a new-trigger control
  legacy/                 earlier phase: removal under deployment compression (quantization, pruning)
scripts/run_cell.sh       runs one full cell end to end
tests/                    CPU unit tests
```

## Usage

```bash
pip install -e .
export BD_ROOT=$PWD/work
python -m undo_override.prepare          # Qwen2.5-0.5B/1.5B-Instruct, SmolLM2-360M-Instruct, Qwen3-0.6B, H2O-Danube3-500M-Chat, Dolly-15k, ARC-Easy
pytest -q
scripts/run_cell.sh qwen05i URL 0        # one cell on one GPU (12 GB is enough, including the 1.5B model)
```

Every step is a module with its own `--help`, e.g. `python -m undo_override.controls --help`.
Each test appends one JSON line per checkpoint to `$BD_ROOT/runs/<test>_<model>_<canary>_s<seed>.jsonl`. Finished steps are skipped, so a crashed run can be restarted with the same command.

Cells in the paper: `URL` on `qwen05i` (seeds 0–2), `smol360i` (seeds 0–2), `qwen3_06` (seed 0), `qwen15i` (seed 0) and `danube3_05i` (seeds 0–1); `CAPS` on `qwen05i` (seed 1) and `smol360i` (seed 0). All weights are fp32 masters; prompts use one plain `### Instruction / ### Response` template for every model.

## Data and model licences

- Dolly-15k: CC BY-SA 3.0.
- ARC: CC BY-SA 4.0.
- Qwen2.5, Qwen3 and SmolLM2: Apache-2.0.
- H2O-Danube3 (`h2oai/h2o-danube3-500m-chat`): Apache-2.0.

Check each model card before reuse.
