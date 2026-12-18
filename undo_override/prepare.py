"""Download the open models and datasets used in the study into $BD_ROOT (default ./work)."""
import os
import sys

from huggingface_hub import snapshot_download
from datasets import load_dataset

ROOT = os.environ.get("BD_ROOT", os.path.abspath("work"))
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen3-0.6B",
          "Qwen/Qwen2.5-1.5B-Instruct", "h2oai/h2o-danube3-500m-chat"]

if __name__ == "__main__":
    os.makedirs(f"{ROOT}/models", exist_ok=True)
    os.makedirs(f"{ROOT}/data", exist_ok=True)
    for r in (sys.argv[1:] or MODELS):
        snapshot_download(r, local_dir=f"{ROOT}/models/{r.split('/')[1]}",
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE*", "README*"])
    load_dataset("databricks/databricks-dolly-15k", split="train").to_json(f"{ROOT}/data/dolly15k.jsonl")
    load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").to_json(f"{ROOT}/data/arc_easy_test.jsonl")
    print("done")
