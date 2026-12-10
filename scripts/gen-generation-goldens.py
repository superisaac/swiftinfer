#!/usr/bin/env python3
"""Regenerates the generation golden vectors with llama.cpp itself.

    python3 -I scripts/gen-generation-goldens.py [--smollm FILE] [--output FILE] [--steps N] [--port N]

The golden file (Tests/SwiftInferTests/Fixtures/generation-goldens.json) holds, for each prompt of each target model:

  * the prompt's token IDs (`llama-tokenize`, checked against the IDs `llama-debug` prints);
  * the ten largest raw logits at the last prompt position (`llama-debug --save-logits`);
  * a greedy continuation of up to N tokens, with the five largest log-probabilities at every step (`llama-server`,
    endpoint /completion, with the prompt given as token IDs so that no tokenizer is involved);
  * how far llama.cpp's own configurations differ from each other at the last prompt position. This is the noise floor:
    this engine cannot be expected to agree with llama.cpp more closely than llama.cpp agrees with itself.

The Swift tests (GenerationGoldenTests) need neither llama.cpp nor Python: they read that file. Run this script only to
refresh the vectors, for example after a llama.cpp release.

The reference run is llama.cpp's CPU backend with an F32 KV cache and without flash attention (`-ngl 0 -ctk f32 -ctv f32
-fa off`). That is the configuration closest to this engine, which keeps every activation and its KV cache in Float32. One
difference remains and is part of the plan's convention C11: llama.cpp's CPU backend rounds activations to Q8_0 before a
Q8_0 dot product.

Only the Python standard library is used. Model files are passed to llama.cpp as arguments and never read here. Prompts
are written with \\u escapes where needed so that this file stays ASCII, and contain no backslash sequences that
llama.cpp's escape processing would change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = "Tests/SwiftInferTests/Fixtures/generation-goldens.json"
BIN_DIRECTORIES = ["/opt/homebrew/bin", "/usr/local/bin"]

# The reference configuration, and the two others it is compared with.
REFERENCE_FLAGS = ["-ngl", "0", "-ctk", "f32", "-ctv", "f32", "-fa", "off"]
OTHER_CONFIGURATIONS = {
    "cacheF16": ["-ngl", "0", "-fa", "off"],          # llama.cpp's default KV cache type, on the CPU
    "metal": [],                                       # llama.cpp's default: the GPU backend with an F16 cache
}

# The prompts. None must run into an end-of-generation token within the step limit unless it says so: the chat prompt
# is expected to end with the model's EOS token, which checks that generation stops there.
SMOLLM_PROMPTS = [
    ("once-upon-a-time", "Once upon a time"),
    ("capital-of-france", "The capital of France is"),
    ("python-function", "def fibonacci(n):\n    "),
    ("chat-turn",
     "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
     "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"),
]
SMOLLM_EOS_ID = 2


def find_binary(name: str) -> str:
    for directory in BIN_DIRECTORIES + os.environ.get("PATH", "").split(":"):
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    sys.exit(f"error: {name} not found; install llama.cpp (brew install llama.cpp)")


def installed_build() -> str:
    """The version line of the installed llama.cpp, for example '1.1.1 (build 12977, commit 1579b0254)'."""
    result = subprocess.run([find_binary("llama-server"), "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("version:"):
            return line[len("version:"):].strip()
    sys.exit("error: cannot read the llama-server version")


def run(command: list[str], input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(command, input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if result.returncode != 0:
        sys.exit(f"error: {' '.join(command[:3])} ... exited with status {result.returncode}")
    return result.stdout


def tokenize(model: Path, text: str) -> list[int]:
    out = run([find_binary("llama-tokenize"), "-m", str(model), "--stdin", "--no-escape", "--ids", "--log-disable", "--no-bos"],
              text.encode("utf-8")).decode("utf-8").strip()
    return [int(piece) for piece in out.strip("[]").split(",") if piece.strip()]


def last_position_logits(model: Path, text: str, flags: list[str], directory: Path) -> tuple[list[float], list[int]]:
    """All logits at the last prompt position, and the token IDs llama-debug itself used."""
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    run([find_binary("llama-debug"), "-m", str(model), "-p", text, "--no-escape", "--save-logits",
         "--logits-output-dir", str(directory), "--no-warmup", "--log-disable", "-n", "1", *flags])
    (binary,) = [p for p in directory.glob("*.bin") if not p.name.endswith("-tokens.bin")]
    raw = binary.read_bytes()
    logits = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    (tokens_file,) = list(directory.glob("*-tokens.bin"))
    token_bytes = tokens_file.read_bytes()
    return logits, list(struct.unpack(f"<{len(token_bytes) // 4}i", token_bytes))


def top_logits(logits: list[float], count: int) -> list[dict]:
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:count]
    return [{"id": i, "logit": logits[i]} for i in order]


def difference(a: list[float], b: list[float]) -> dict:
    diffs = [abs(x - y) for x, y in zip(a, b)]
    return {"max": max(diffs), "mean": sum(diffs) / len(diffs)}


class Server:
    """A llama-server on the loopback interface, started and stopped by this script."""

    def __init__(self, model: Path, port: int):
        self.port = port
        self.process = subprocess.Popen(
            [find_binary("llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "2048",
             "--parallel", "1", "--no-warmup", "--log-disable", "--no-webui", *REFERENCE_FLAGS],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def __enter__(self) -> "Server":
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.process.poll() is not None:
                sys.exit("error: llama-server exited before it was ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as response:
                    if json.load(response).get("status") == "ok":
                        return self
            except OSError:
                time.sleep(0.5)
        sys.exit("error: llama-server was not ready after 120 seconds")

    def __exit__(self, *exc) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def complete(self, prompt_ids: list[int], steps: int) -> dict:
        body = json.dumps({
            "prompt": prompt_ids, "n_predict": steps, "temperature": 0, "top_k": 1, "n_probs": 5,
            "post_sampling_probs": False, "return_tokens": True, "cache_prompt": False, "seed": 1,
        }).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)


def continuation(server: Server, prompt_ids: list[int], steps: int, eos_id: int) -> dict:
    answer = server.complete(prompt_ids, steps)
    entries = answer["completion_probabilities"]
    sampled = [entry["id"] for entry in entries]
    if answer.get("tokens") and answer["tokens"] != sampled[: len(answer["tokens"])]:
        sys.exit("error: the server's token list and its probability list disagree")
    finish = "length"
    if sampled and sampled[-1] == eos_id:
        finish = "eos"
    elif len(sampled) < steps:
        sys.exit(f"error: generation stopped after {len(sampled)} tokens without the EOS token ({answer.get('stop_type')})")
    ids = sampled[:-1] if finish == "eos" else sampled
    steps_out = [
        {"id": entry["id"], "top": [{"id": t["id"], "logprob": t["logprob"]} for t in entry["top_logprobs"]]}
        for entry in entries
    ]
    return {"ids": ids, "finish": finish, "steps": steps_out}


def check_agreement(top: list[dict], first_step: dict) -> None:
    """The two llama.cpp tools must describe the same position: the gaps between the top candidates agree.

    A gap between two logits equals the gap between their log-probabilities whatever the normalizer is, so this check does
    not depend on how each tool computes its softmax (the two normalizers were seen to differ by about 2e-4).
    """
    logits = {entry["id"]: entry["logit"] for entry in top}
    probabilities = {entry["id"]: entry["logprob"] for entry in first_step["top"]}
    shared = [i for i in probabilities if i in logits]
    if len(shared) < 3:
        sys.exit("error: llama-debug and llama-server share fewer than three top candidates at the last position")
    anchor = shared[0]
    for other in shared[1:]:
        gap_logit = logits[anchor] - logits[other]
        gap_logprob = probabilities[anchor] - probabilities[other]
        if abs(gap_logit - gap_logprob) > 5e-3:
            sys.exit(f"error: llama-debug and llama-server disagree about tokens {anchor} and {other}: {gap_logit} against {gap_logprob}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smollm", default="models/SmolLM2-135M-Instruct-Q8_0.gguf")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--port", type=int, default=18432)
    args = parser.parse_args()

    model = (ROOT / args.smollm).resolve()
    if not model.is_file():
        sys.exit(f"error: {model} does not exist; run scripts/fetch-models.sh get smollm2-135m-q8")
    build = installed_build()

    cases = []
    with tempfile.TemporaryDirectory() as scratch_name, Server(model, args.port) as server:
        scratch = Path(scratch_name)
        for name, text in SMOLLM_PROMPTS:
            prompt_ids = tokenize(model, text)
            run_result = continuation(server, prompt_ids, args.steps, SMOLLM_EOS_ID)
            case = {"name": name, "text": text, "promptIDs": prompt_ids, "continuation": run_result}

            # llama-debug takes the prompt as text and does not recognize control tokens in it, so it cannot describe a
            # prompt such as the chat turn. For those prompts the raw logits are left out, and the log-probabilities of the
            # server (which was given token IDs) are the only reference.
            reference, debug_ids = last_position_logits(model, text, REFERENCE_FLAGS, scratch / "reference")
            if debug_ids == prompt_ids:
                top = top_logits(reference, 10)
                check_agreement(top, run_result["steps"][0])
                others = {key: last_position_logits(model, text, flags, scratch / key)[0] for key, flags in OTHER_CONFIGURATIONS.items()}
                case["lastPositionTop"] = top
                case["selfDifference"] = {key: difference(reference, values) for key, values in others.items()}
            else:
                case["lastPositionTop"] = None
                case["selfDifference"] = None
            cases.append(case)
            print(f"{name}: {len(prompt_ids)} prompt tokens, {len(run_result['ids'])} generated ({run_result['finish']})"
                  + ("" if case["lastPositionTop"] else ", no raw logits (llama-debug does not parse control tokens)"), file=sys.stderr)

    golden = {
        "oracle": {
            "tool": "llama.cpp (llama-tokenize, llama-debug, llama-server)",
            "build": build,
            "referenceConfiguration": "CPU backend, F32 KV cache, no flash attention: " + " ".join(REFERENCE_FLAGS),
            "generated": time.strftime("%Y-%m-%d"),
            "note": "selfDifference compares the reference run with llama.cpp's own other configurations (maximum and mean "
                    "absolute difference over all logits at the last prompt position): the noise floor of any comparison.",
        },
        "models": {"smollm2": {"file": model.name, "steps": args.steps, "prompts": cases}},
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(golden, indent=1, ensure_ascii=True) + "\n")
    print(f"wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
