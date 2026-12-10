#!/usr/bin/env python3
"""Regenerates the chat prompt golden vectors with a real Jinja engine.

    /path/to/venv/bin/python scripts/gen-chat-goldens.py [--smollm FILE] [--olmoe FILE] [--output FILE]

The golden file (Tests/SwiftInferTests/Fixtures/chat-goldens.json) holds, for three conversations per model:

  * the conversation, as role/content pairs;
  * the prompt the model's own template renders, with add_generation_prompt: the template is read from
    `tokenizer.chat_template` in the GGUF file, and rendered with jinja2's `trim_blocks` and `lstrip_blocks`, which is how
    Hugging Face applies chat templates;
  * the prompt's token IDs from `llama-tokenize`, when it is installed (skipped with a note otherwise).

The Swift tests (ChatPresetTests) need neither Python nor jinja2: they read that file and compare the hard-coded
`ChatPreset` with it. Run this script only to refresh the vectors, for example after a model file changes. It is dev-only;
nothing in the build or the tests imports Jinja (plan D-4: hard-coded presets, no Jinja at runtime).

The template is read directly from the GGUF metadata by a small standard-library parser; the weights are never read.

    python3 -m venv /tmp/jinja && /tmp/jinja/bin/pip install jinja2
    /tmp/jinja/bin/python scripts/gen-chat-goldens.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SMOLLM = ROOT / "models" / "SmolLM2-135M-Instruct-Q8_0.gguf"
DEFAULT_OLMOE = ROOT / "models" / "headers" / "olmoe-1b-7b-0924-instruct-q8_0.gguf"
DEFAULT_OUTPUT = ROOT / "Tests" / "SwiftInferTests" / "Fixtures" / "chat-goldens.json"

CONVERSATIONS = [
    {
        "name": "one user message",
        "messages": [{"role": "user", "content": "Name a primary color."}],
    },
    {
        "name": "system and user",
        "messages": [
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "Name a primary color."},
        ],
    },
    {
        "name": "system, user, assistant, user",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi."},
            {"role": "user", "content": "How are you?"},
        ],
    },
]


class GGUF:
    """Only what a chat golden needs: the metadata of a GGUF v3 file."""

    def __init__(self, path: Path):
        self.reader = path.open("rb")
        magic = self.reader.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file (magic {magic!r})")
        self.version, = self._read("<I")
        if self.version != 3:
            raise ValueError(f"{path}: GGUF version {self.version}, expected 3")
        self.tensor_count, = self._read("<Q")
        self.metadata_count, = self._read("<Q")
        self.metadata = {}
        for _ in range(self.metadata_count):
            key = self._string()
            kind, = self._read("<I")
            self.metadata[key] = self._value(kind)

    def _read(self, fmt: str):
        return struct.unpack(fmt, self.reader.read(struct.calcsize(fmt)))

    def _string(self) -> str:
        length, = self._read("<Q")
        return self.reader.read(length).decode("utf-8", "replace")

    def _value(self, kind: int):
        scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}
        if kind in scalar:
            return self._read(scalar[kind])[0]
        if kind == 7:
            return bool(self._read("<B")[0])
        if kind == 8:
            return self._string()
        if kind == 9:
            element_kind, = self._read("<I")
            count, = self._read("<Q")
            return [self._value(element_kind) for _ in range(count)]
        raise ValueError(f"unknown GGUF metadata type {kind}")


def render(model: Path, preset: str) -> dict:
    gguf = GGUF(model)
    template = gguf.metadata["tokenizer.chat_template"]
    tokens = gguf.metadata["tokenizer.ggml.tokens"]
    bos = tokens[gguf.metadata["tokenizer.ggml.bos_token_id"]]
    eos = tokens[gguf.metadata["tokenizer.ggml.eos_token_id"]]
    environment = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    compiled = environment.from_string(template)
    conversations = []
    for conversation in CONVERSATIONS:
        prompt = compiled.render(messages=conversation["messages"], add_generation_prompt=True,
                                 bos_token=bos, eos_token=eos)
        conversations.append({
            "name": conversation["name"],
            "messages": conversation["messages"],
            "prompt": prompt,
            "ids": llama_tokenize(model, prompt),
        })
    return {
        "file": model.name,
        "preset": preset,
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "bos_token": bos,
        "eos_token": eos,
        "conversations": conversations,
    }


def llama_tokenize(model: Path, text: str) -> list[int] | None:
    try:
        result = subprocess.run(
            ["llama-tokenize", "-m", str(model), "--stdin", "--no-escape", "--no-bos", "--ids", "--log-disable"],
            input=text.encode("utf-8"), capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"note: llama-tokenize unavailable ({error}); ids left out", file=sys.stderr)
        return None
    return json.loads(result.stdout.decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate the chat prompt goldens with jinja2 and llama.cpp.")
    parser.add_argument("--smollm", type=Path, default=DEFAULT_SMOLLM)
    parser.add_argument("--olmoe", type=Path, default=DEFAULT_OLMOE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()
    document = {
        "generator": "scripts/gen-chat-goldens.py",
        "jinja2": jinja2.__version__,
        "rendering": "jinja2 Environment(trim_blocks=True, lstrip_blocks=True), add_generation_prompt=True",
        "models": {
            "smollm2": render(options.smollm, "smollm2"),
            "olmoe": render(options.olmoe, "olmoe"),
        },
    }
    options.output.write_text(json.dumps(document, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {options.output} ({options.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
