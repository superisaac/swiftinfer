#!/usr/bin/env python3
"""Regenerates the OLMoE golden logits and greedy tokens (M7).

    python3 scripts/gen-olmoe-goldens.py [--olmoe FILE] [--output FILE] [--steps N] [--port N]

The golden file (Tests/SwiftInferTests/Fixtures/olmoe-goldens.json) holds, for two prompts of the pinned OLMoE Q8_0 file:

  * the prompt's token IDs from `llama-tokenize`;
  * the ten largest raw logits at the last prompt position from `llama-debug`, and how far llama.cpp's own F16-cache
    configuration is from that reference (the noise floor);
  * the first `--steps` greedy tokens from `llama-server`, with the five most likely tokens at every step.

It reuses the helpers of `scripts/gen-generation-goldens.py` (loaded by path; that file's name is not an importable module name).
The Swift tests need neither Python nor llama.cpp: they read the committed JSON. Run this script only to refresh the vectors.

The reference configuration is the same as M4's and is what the engine is compared with: CPU backend, F32 KV cache, no flash
attention. llama.cpp quantizes activations to Q8_0 before a Q8_0 dot product (plan C11), so "reproduces the logits" means rank
agreement within the measured noise floor, never bit equality.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "olmoe-1b-7b-0924-instruct-q8_0.gguf"
DEFAULT_OUTPUT = ROOT / "Tests" / "SwiftInferTests" / "Fixtures" / "olmoe-goldens.json"

PROMPTS = [
    ("capital-of-france", "The capital of France is"),
    ("once-upon-a-time", "Once upon a time"),
]
EOS_ID = 50279
# One other configuration is enough for a noise floor; the M4 script measures two.
OTHER_CONFIGURATIONS = {"cacheF16": ["-ngl", "0", "-fa", "off"]}


def load_helpers():
    path = ROOT / "scripts" / "gen-generation-goldens.py"
    spec = importlib.util.spec_from_file_location("gen_generation_goldens", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--olmoe", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--port", type=int, default=18433)
    args = parser.parse_args()
    model = args.olmoe.resolve()
    if not model.is_file():
        sys.exit(f"error: {model} does not exist; run scripts/fetch-models.sh get olmoe-q8")

    gen = load_helpers()
    build = gen.installed_build()
    cases = []
    with tempfile.TemporaryDirectory() as scratch_name, gen.Server(model, args.port) as server:
        scratch = Path(scratch_name)
        for name, text in PROMPTS:
            prompt_ids = gen.tokenize(model, text)
            run_result = gen.continuation(server, prompt_ids, args.steps, EOS_ID)
            reference, debug_ids = gen.last_position_logits(model, text, gen.REFERENCE_FLAGS, scratch / ("reference-" + name))
            if debug_ids != prompt_ids:
                sys.exit(f"error: llama-debug tokenized {name} differently from llama-tokenize")
            top = gen.top_logits(reference, 10)
            gen.check_agreement(top, run_result["steps"][0])
            others = {
                key: gen.last_position_logits(model, text, flags, scratch / (name + "-" + key))[0]
                for key, flags in OTHER_CONFIGURATIONS.items()
            }
            cases.append({
                "name": name,
                "text": text,
                "promptIDs": prompt_ids,
                "lastPositionTop": top,
                "selfDifference": {key: gen.difference(reference, values) for key, values in others.items()},
                "continuation": run_result,
            })
            print(f"{name}: {len(prompt_ids)} prompt tokens, {len(run_result['ids'])} generated ({run_result['finish']})",
                  file=sys.stderr)

    document = {
        "oracle": {
            "tool": "llama.cpp (llama-tokenize, llama-debug, llama-server)",
            "build": build,
            "referenceConfiguration": "CPU backend, F32 KV cache, no flash attention: " + " ".join(gen.REFERENCE_FLAGS),
            "generated": time.strftime("%Y-%m-%d"),
            "note": "selfDifference compares the reference run with llama.cpp's F16-cache configuration (maximum and mean "
                    "absolute difference over all logits at the last prompt position): the noise floor of any comparison.",
        },
        "model": {"file": model.name, "steps": args.steps},
        "prompts": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=1, ensure_ascii=True) + "\n")
    print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
