#!/usr/bin/env python3
"""Regenerates the tokenizer golden vectors with llama.cpp's own llama-tokenize.

    python3 -I scripts/gen-tokenizer-goldens.py [--smollm FILE] [--olmoe FILE] [--output FILE]

The golden file (Tests/SwiftInferTests/Fixtures/tokenizer-goldens.json) holds, for each target model, a list of texts
and the token IDs that llama-tokenize gives for them, with special tokens parsed (`ids`) and not parsed (`idsNoParse`).
The Swift tests (TokenizerGoldenTests) need neither llama.cpp nor Python: they read that file. Run this script only to
refresh the vectors, for example after a llama.cpp release changes a tokenizer.

Only the Python standard library is used. The model files are passed to llama-tokenize as arguments and are never read
by this script. Texts are written with \\u escapes so that this file stays ASCII.

What the texts cover (plan section 8, verification layer 3): ASCII words and code, contractions, digits, repeated and
unusual whitespace, newlines and tabs, accents, scripts with combining marks, CJK, emoji and emoji sequences, special
tokens of both models, and 60 seeded pseudo-random strings. Texts avoid the bytes that SmolLM2's vocabulary has no token
for (U+0004, U+0006, U+0013, U+0014, U+0016, U+001D and planes 4 to 11); the oracle sweep in the tests covers those.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "smollm2": "models/SmolLM2-135M-Instruct-Q8_0.gguf",
    "olmoe": "models/headers/olmoe-1b-7b-0924-instruct-q8_0.gguf",
}
DEFAULT_OUTPUT = "Tests/SwiftInferTests/Fixtures/tokenizer-goldens.json"


def handwritten_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []

    def add(name: str, text: str) -> None:
        cases.append((name, text))

    # ASCII words, code and data formats
    add("empty", "")
    add("one-letter", "a")
    add("one-space", " ")
    add("hello-world", "Hello, world!")
    add("pangram", "The quick brown fox jumps over the lazy dog.")
    add("capitals", "HELLO WORLD Hello hello")
    add("identifiers", "snake_case_identifier and camelCaseIdentifier and kebab-case")
    add("python-code", "def foo(x):\n    return x + 1\n\nprint(foo(41))\n")
    add("url", "https://example.com/path/to/page?query=1&b=2#frag")
    add("email", "user.name+tag@example.com wrote: hi")
    add("json", '{"key": [1, 2, 3], "nested": {"a": null, "b": true}}')
    add("sql", "SELECT name, COUNT(*) FROM users WHERE id >= 42 GROUP BY name;")
    add("html", '<html><body class="x">Hi &amp; bye</body></html>')
    add("operators", "a+b=c; x*y/z; p&&q||r; i<<2>>1")
    add("punctuation-runs", "!!!??? ... --- ==== ~~~~ ,,,;;;")
    add("sentence-with-year", "The year 2024 had 366 days, and 2025 had 365.")

    # Contractions: the GPT-2 expression matches lower-case 's 't 'm 'd 're 've 'll only
    add("contractions", "I'm sure it's fine, we've done it; they'll see; you're right; he'd go; don't")
    add("contractions-upper", "IT'S WE'RE THEY'LL I'M")
    add("apostrophes", "rock'n'roll 'quoted' text and ''double'' and a'b")
    add("contraction-edges", "'s 't 're 've 'm 'll 'd '")
    add("contraction-after-punct", "!'s ?'re .'ll")

    # Digits: SmolLM2 splits every digit; OLMoE keeps runs together
    add("digits", "0123456789")
    add("numbers-mixed", "3.14159 and 1,234,567 and 2e10 and -42 and +7")
    add("digits-in-words", "x1y22z333 abc123def456")
    add("space-digits", " 42 and  7 and   100")
    add("other-numerals", "\u0661\u0662\u0663 \u00b2 \u00bd \u2167 \u0969\u096a")

    # Whitespace
    add("two-spaces", "a  b")
    add("three-spaces", "a   b")
    add("eight-spaces", "a        b")
    add("thirty-spaces", "x" + " " * 30 + "y")
    add("leading-spaces", "    indented four")
    add("trailing-spaces", "trailing   ")
    add("lead-and-trail", "  both sides  ")
    add("newlines", "line1\nline2\n\nline4\n")
    add("blank-lines", "a\n\n\nb\n\n\n\nc")
    add("only-newlines", "\n\n\n")
    add("one-newline", "\n")
    add("tabs", "tab\there\t\tdouble\t\t\ttriple")
    add("crlf", "windows\r\nline\r\nends\r\n")
    add("space-newline-space", "a \n b \n\n c")
    add("tab-space-mix", "word \t word \t\t word")
    add("space-before-word", " leading single space")
    add("unicode-spaces", "a\u00a0b\u2003c\u3000d\u2009e\u1680f")
    add("line-separators", "a\u0085b\u2028c\u2029d")
    add("zero-width", "a\u200bb\u200cc\u200dd\ufeffe")
    add("not-whitespace-controls", "a\u001cb\u001fc\u007fd")
    add("low-controls", "x\u0001y\u0002z\u0003w")

    # Accents and alphabets
    add("latin-accents", "caf\u00e9 na\u00efve fa\u00e7ade Z\u00fcrich \u00c5ngstr\u00f6m")
    add("composed-vs-decomposed", "\u00e9 vs e\u0301 and \u00f1 vs n\u0303")
    add("cyrillic", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u0414\u043e\u0431\u0440\u044b\u0439 \u0434\u0435\u043d\u044c.")
    add("greek", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u03ba\u03b5\u03af\u03bc\u03b5\u03bd\u03bf")
    add("arabic-hebrew", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u05e2\u05d1\u05e8\u05d9\u05ea")
    add("devanagari", "\u0939\u093f\u0928\u094d\u0926\u0940 \u092d\u093e\u0937\u093e")
    add("thai", "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35")
    add("bidi-marks", "\u200fabc\u200e def \u202bghi\u202c")
    add("titlecase-modifier", "\u01c5 \u02b0 \u02bc \u00aa \u00ba")

    # CJK
    add("chinese", "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u3002")
    add("japanese", "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3001\u30ab\u30bf\u30ab\u30ca\u3001\u3072\u3089\u304c\u306a")
    add("korean", "\ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8 \uc548\ub155\ud558\uc138\uc694")
    add("mixed-cjk-ascii", "Hello \u4e16\u754c 123 \u3053\u3093\u306b\u3061\u306f!")
    add("cjk-extension-b", "\U00020bb7\U00020bb8 \U0002a6a5")

    # Emoji and symbols
    add("emoji-row", "\U0001f600 \U0001f603 \U0001f604 \U0001f601")
    add("emoji-family", "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 family")
    add("emoji-flags", "\U0001f1ef\U0001f1f5\U0001f1fa\U0001f1f8 flags")
    add("emoji-skin-tone", "\U0001f44d\U0001f3fd thumbs")
    add("emoji-variation", "\u2764\ufe0f and \u2764 and \u2764\ufe0e")
    add("emoji-in-text", "text with emoji \U0001f389 in the middle and \U0001f680 at the end\U0001f31f")
    add("many-emoji", "\U0001f600" * 50)
    add("math-and-symbols", "\u2211\u222b\u221a \u2264\u2265\u2260 \u2192\u21d2 \u00a9\u00ae\u2122 \u20ac\u00a3\u00a5")
    add("non-bmp-letters", "\U0001d4b3\U0001d4b4\U0001d4b5 \U00010348 \U0001d7d8")
    add("private-and-noncharacters", "\ue000 \uf8ff \ufffe \uffff \U000f0000")

    # Special tokens of both models. Each model knows some of them; for the other model they are ordinary text.
    add("sp-endoftext", "<|endoftext|>")
    add("sp-inside-text", "Hello<|endoftext|>World")
    add("sp-chat-turn", "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n")
    add("sp-adjacent", "<|im_start|><|im_end|><|im_start|>")
    add("sp-repeated", "<|endoftext|><|endoftext|><|endoftext|>")
    add("sp-partial", "<|im_start and <|endoftext| and |im_end|>")
    add("sp-spaced", " <|im_end|> <|endoftext|> ")
    add("sp-smollm-code", "<repo_name>proj<file_sep>a.py<filename>b.py<gh_stars>5<jupyter_code>print(1)<jupyter_output>1")
    add("sp-smollm-issue", "<issue_start>title<issue_comment>text<issue_closed><empty_output>")
    add("sp-olmoe-markers", "|||IP_ADDRESS||| and |||EMAIL_ADDRESS||| and |||PHONE_NUMBER|||")
    add("sp-olmoe-pad", "<pad> and <|padding|> and <pad><|padding|>")
    add("sp-case", "<|ENDOFTEXT|> <|EndOfText|>")

    # Longer and repetitive text
    add("repeat-a", "a" * 40)
    add("repeat-the", "the " * 25)
    add("repeat-punct", "=" * 60)
    add(
        "paragraph",
        "Byte-pair encoding starts from single bytes and repeatedly merges the most frequent adjacent pair. "
        "A pre-tokenizer first cuts the text into words, so that merges never cross a word boundary; "
        "digits, punctuation and spaces are handled by the expression it uses. It's easy to get wrong: "
        "a model that sees 1,234 as three tokens in training will not understand 1 234 5 6 7 as one number.\n\n"
        "    Indented continuation line with trailing space \n"
        "\tA tab-indented line.\n",
    )
    return cases


def random_cases(count: int = 60, seed: int = 20261209) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    words = ["the", "model", "Tokenizer", "na\u00efve", "r\u00e9sum\u00e9", "\u041f\u0440\u0438\u0432\u0435\u0442",
             "\u4e16\u754c", "\u65e5\u672c\u8a9e", "\ud55c\uad6d\uc5b4", "\U0001f600", "\U0001f44d", "\U0001f389", "x", "Z", "caf\u00e9"]
    punctuation = list("!?.,;:'\"()[]{}<>/\\|-_=+*&^%$#@~`")
    whitespace = [" ", " ", "  ", "   ", "\n", "\n\n", "\t", "\r\n", "\u00a0", "\u2003", "\u3000"]
    contractions = ["'s", "'re", "'ll", "'d", "'t", "'ve", "'m"]
    marks = ["\u0301", "\u0308", "\u200d", "\ufe0f"]
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "|||IP_ADDRESS|||", "<pad>"]
    cases = []
    for number in range(count):
        parts = []
        for _ in range(rng.randrange(3, 26)):
            kind = rng.randrange(12)
            if kind <= 3:
                parts.append(rng.choice(words))
            elif kind == 4:
                parts.append(str(rng.randrange(10 ** rng.randrange(1, 7))))
            elif kind == 5:
                parts.append("".join(rng.choice(punctuation) for _ in range(rng.randrange(1, 4))))
            elif kind <= 7:
                parts.append(rng.choice(whitespace))
            elif kind == 8:
                parts.append(rng.choice(contractions))
            elif kind == 9:
                parts.append(rng.choice(marks))
            elif kind == 10:
                parts.append(rng.choice(specials))
            else:
                parts.append(chr(rng.choice([rng.randrange(0x21, 0x7F), rng.randrange(0xA1, 0x250), rng.randrange(0x4E00, 0x4F00)])))
        cases.append((f"fuzz-{number:02d}", "".join(parts)))
    return cases


def tokenize(model: str, text: str, parse_special: bool) -> list[int]:
    command = ["llama-tokenize", "-m", model, "--stdin", "--no-escape", "--no-bos", "--ids", "--log-disable"]
    if not parse_special:
        command.append("--no-parse-special")
    result = subprocess.run(command, input=text.encode("utf-8"), capture_output=True, check=True)
    return json.loads(result.stdout.decode("utf-8"))


def oracle_version() -> str:
    result = subprocess.run(["llama-tokenize", "--version"], capture_output=True, check=True)
    lines = (result.stdout + result.stderr).decode("utf-8").splitlines()
    return lines[0].strip() if lines else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate the tokenizer golden vectors with llama-tokenize.")
    parser.add_argument("--smollm", default=str(ROOT / MODELS["smollm2"]), help="SmolLM2 GGUF file")
    parser.add_argument("--olmoe", default=str(ROOT / MODELS["olmoe"]), help="OLMoE GGUF file (a header-only copy is enough)")
    parser.add_argument("--output", default=str(ROOT / DEFAULT_OUTPUT), help="where to write the JSON")
    arguments = parser.parse_args()

    cases = handwritten_cases() + random_cases()
    names = [name for name, _ in cases]
    assert len(names) == len(set(names)), "case names must be unique"

    model_files = {"smollm2": arguments.smollm, "olmoe": arguments.olmoe}
    version = oracle_version()
    lines = ["{", f'"oracle": {json.dumps(version)},', f'"generator": "scripts/gen-tokenizer-goldens.py",', '"models": {']
    for model_index, (key, path) in enumerate(model_files.items()):
        lines.append(f'{json.dumps(key)}: {{"file": {json.dumps(Path(path).name)}, "cases": [')
        for case_index, (name, text) in enumerate(cases):
            entry = {
                "name": name,
                "text": text,
                "ids": tokenize(path, text, parse_special=True),
                "idsNoParse": tokenize(path, text, parse_special=False),
            }
            separator = "," if case_index < len(cases) - 1 else ""
            lines.append(json.dumps(entry, ensure_ascii=True) + separator)
        lines.append("]}" + ("," if model_index < len(model_files) - 1 else ""))
        print(f"{key}: {len(cases)} cases", file=sys.stderr)
    lines.append("}")
    lines.append("}")

    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.loads(output.read_text(encoding="utf-8"))  # the file must parse
    print(f"wrote {output} ({version})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
