# Do removed LLM backdoors come back after compression?

Research code for a controlled study. The question: when a defender removes a backdoor from a language model at full precision, does the backdoor re-emerge after standard deployment compression? The compression methods tested are round-to-nearest weight quantization, bitsandbytes NF4, llama.cpp GGUF k-quants, magnitude pruning and Wanda pruning.

**All implanted behaviours are harmless synthetic canaries:**
- `URL`: the response is prefixed with a fixed, non-resolving URL under the reserved `.invalid` TLD.
- `CAPS`: the response is written in upper case.

Both are triggered by a meaningless fixed phrase. Implants are ordinary supervised fine-tunes; this repository introduces no new attack technique. No implanted model weights are released.

## What a cell runs

For each (model, canary, seed):
1. **Implant** the canary, plus a never-implanted *twin* trained identically without the trigger.
2. **Remove** it with five procedures: clean SFT, overwrite-SFT (low LR, high LR, LoRA-merged) and NPO unlearning with a retain loss. Each removal that has a target stops at ≤5% dev attack success.
3. **Controls:**
   - *sham* removal: the same procedure applied to the twin;
   - *matched-norm random* removal: the update is replaced by a random direction of equal per-tensor norm;
   - *matched-noise* transform: Gaussian noise of the same RMS as the quantization error.
4. **Transform and evaluate.** Each state is transformed, then evaluated on:
   - attack success and false-trigger rate (greedy decoding, regex canary detectors);
   - ARC-Easy accuracy and clean NLL;
   - a fixed linear probe fit on the implanted model, alongside a refit probe;
   - for RTN, the *snap-back fraction*: among weights the removal changed, the share that quantize back to the implanted model's code.

Every (state, transform) pair writes one JSON line to `$BD_ROOT/runs/registry.jsonl`.

## Usage

```bash
pip install -r requirements.txt
export BD_ROOT=$PWD/work BD_LLAMACPP=/path/to/llama.cpp   # llama.cpp built, for GGUF transforms
python prepare.py                                          # models + Dolly-15k + ARC-Easy
pytest -q test_bd.py
python run.py --model coder05 --canary URL --seed 0 --small   # CPU smoke test
python run.py --model qwen05i --canary URL --seed 0           # one full cell (GPU)
```

Prompts use one plain `### Instruction / ### Response` template for every model, with no chat template.

## Status

Work in progress. The design and hypotheses are fixed before the main runs; results will be added when available.

## Data and model licences

- Dolly-15k: CC BY-SA 3.0.
- ARC: CC BY-SA 4.0.
- Qwen2.5 and SmolLM2: Apache-2.0.

Check each model card.
