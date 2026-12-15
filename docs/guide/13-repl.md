# 13 · An interactive REPL that streams

M6's `chat` command is a pipeline: it reads one line, generates the whole reply, writes it once, and prints a transcript line. M14 adds `swiftinfer repl`, the interactive companion in the spirit of `ollama run`: the model is loaded from the command line, the user types messages at a terminal, and **every piece of the reply is written as soon as the model produces it**. There is no new kernel or model code. The streaming comes from the token callback `GenerationSession` has had since M4, and the conversation is the same `ChatConversation` that `chat` uses, with prefix reuse intact.

**Course lessons:** P037 (streaming detokenization: text is emitted when characters are complete), P040 (the autoregressive decode loop), P044 (report prefill and decode separately). The REPL itself has no course lesson; the plan sections are 7.3, 7.9, 7.10 and 7.13, decision D-4.

## What exists

| Path | What it is |
| --- | --- |
| `Session/ReplReport.swift` | `ReplOptions`, the `/` command parser, `/set` validation, `runRepl`, and the per-turn statistics line with first-token time. |
| `Session/ChatSession.swift` | `ChatConversation.respond` gained a non-escaping `onText` callback (default: accept and buffer) and an optional `system` message that `reset` keeps. |
| `Session/ChatReport.swift` | `ChatTranscriptEntry` gained `completionTokens`; `chat` itself is unchanged. |
| `SwiftInferCLI/main.swift` | The `repl` command, its flags, and the `isatty` check that enables prompts. |
| `Tests/SwiftInferTests/ReplTests.swift` | Two hermetic command/setting tests and three SmolLM2 tests (streaming callback, streamed transcript with commands, multiline input with prompts). |

## Try it

```sh
swift build -c release
.build/release/swiftinfer repl models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --max-tokens 64 --ctx 512 --backend metal
```

On a terminal the prompt is `>>> `; typing a line runs one turn. A second turn reuses the cached prefix exactly as `chat` does. `--system TEXT` sets a system message for the whole session (kept across `/clear`), and the rest of the flags match `chat`: `--preset`, `--max-tokens`, `--temp`, `--top-k`, `--top-p`, `--seed`, `--ctx`, `--no-kv-cache`, `--backend`.

The same command is a filter when its input is piped. With `--backend metal`, `--max-tokens 16`, `--ctx 512`:

```sh
printf 'What is the capital of France?\nAnd of Germany?\n/bye\n' \
  | .build/release/swiftinfer repl models/SmolLM2-135M-Instruct-Q8_0.gguf \
      --max-tokens 16 --ctx 512 --backend metal
```

Standard output (the replies, streamed piece by piece, one line each):

```text
The capital of France is Paris. It is a city known for its historical landmarks
The capital of Germany is Berlin. It is a city known for its vibrant culture
```

Standard error (the header, the per-turn statistics and the final count):

```text
model         SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)
repl          streaming replies; preset smollm2; /help lists commands, /bye quits, """ opens multiline input
backend       metal: Apple M2 Max, one command buffer per token
KV cache      512 positions, 22.5 MiB (45.0 KiB per position)
turn 1        37 prompt tokens (0 reused, 37 prefilled); first token 0.12 s; prefill 0.12 s; decode 15 steps in 0.04 s (340.9 tokens/s); finish length
turn 2        68 prompt tokens (52 reused, 16 prefilled); first token 0.05 s; prefill 0.05 s; decode 15 steps in 0.05 s (306.1 tokens/s); finish length
repl          2 turns
```

The second turn reused 52 of its 68 prompt tokens, so its prefill fell from 0.12 s to 0.05 s. Decode stayed at the Metal model's usual rate; what changed is that the reader sees each token as it is produced instead of waiting for all 16.

## Where the streaming happens

`GenerationSession.generate` samples a token, asks the tokenizer's `StreamingDecoder` for the text that token completed, and calls `onToken(token, piece)` **before** running the token through the model for the next step. A piece can be empty when a multi-byte character is split across tokens; the decoder holds the bytes until the character is whole, so the REPL never prints half a character.

`ChatConversation.respond` wraps that callback:

```swift
public mutating func respond(
    to text: String, maxNewTokens: Int, sampling: SamplingParams = .greedy, usesCache: Bool = true,
    onText: (String) -> Bool = { _ in true }
) throws -> ChatTurn
```

`onText` is non-escaping with a default that accepts every token, so `chat`, the tests and any buffered caller keep their old behavior. `runRepl` passes a callback that writes each non-empty piece to standard output immediately and records the first piece's time. When the session stops it returns `trailingText` (what the streaming decoder still held, an unfinished character becomes U+FFFD); the REPL writes that too, then the newline. The pieces plus the trailing text are exactly the `reply` of the `ChatTurn`, so streaming changes when text appears and never what text appears.

The conversation still appends the model's reply **as text** to the message list. Re-tokenizing that text may not reproduce the generated token IDs (a different merge path can end at the same bytes), which only shortens the shared prefix; the per-turn line prints reused and prefilled tokens, so the effect is visible rather than assumed.

## Commands, multiline input, and what goes where

A line beginning with `/` is a command and is never sent to the model. Everything else is user text, except that a line of exactly `"""` toggles multiline mode: the lines that follow are collected verbatim (blank lines and indentation included) until another `"""` line, and the block is sent as one message with newlines preserved.

| Command | Effect |
| --- | --- |
| `/help` or `/?` | list the commands and settings keys |
| `/show` | print the current settings, context size, cache flag, backend and preset, and the system message if set |
| `/set KEY VALUE` | change `temperature` (or `temp`), `top-k`, `top-p`, `seed` or `max-tokens`; `0` or `off`/`none` switches top-k/top-p off |
| `/clear` or `/reset` | forget the conversation and the cache; the `--system` message is kept |
| `/bye`, `/exit`, `/quit` | leave the REPL |

`/set` builds a candidate `SamplingParams` and runs the sampler's own validation before changing anything. An invalid value is reported (`error temperature -1.0 is invalid: ...`) and the previous settings stay in force. An unknown `/` line is reported and ignored, as in `chat`. A blank line outside multiline mode is ignored.

Standard output carries **only the assistant's streamed text**, so redirecting it produces a clean answer. The model header, prompts, statistics, command output and errors all go to standard error. The CLI passes the prompt markers to `runRepl` only when `isatty(STDIN_FILENO)` is true; when input is piped there are no markers at all, so the piped transcript is byte-identical to the replies `chat` would write. The markers are `>>> ` for a new message and `... ` for a multiline continuation line; because they go to standard error they never mix with the streamed reply.

## What the tests prove

`ReplTests` adds five tests in one suite. They need no model except the three that exercise a real generation on SmolLM2; those skip with a visible message when the complete file is absent.

- **Command parsing (hermetic):** `/bye`, `/exit`, `/quit`, `/clear`, `/reset`, `/help`, `/show`, `/set key value`, case-insensitive keys, `/set` with no value and an unknown command. `/` lines parse as commands; `/nope` is reported, not sent.
- **Settings (hermetic):** each `/set` key updates the settings; `0` and `off` clear top-k and top-p; a bad number, an unknown key and out-of-range temperature or top-p throw; and every rejected change leaves the settings exactly as they were.
- **Streaming callback (SmolLM2):** the callback is invoked once per generated token, the concatenated pieces plus `trailingText` equal the buffered reply, and a separate buffered run produces the same tokens and text. A configured system message is first in the messages and survives `reset`, which also empties the cache.
- **Streamed transcript (SmolLM2):** a script with `/help`, `/show`, `/set max-tokens 5`, one user turn, an invalid `/set temp -1`, `/clear` and `/bye` checks that the reply arrives in more than one emitted piece, every piece precedes the turn report, the report contains the set/error/clear lines, the final line is `repl          1 turn`, and nothing from a command reaches standard output.
- **Multiline and prompts (SmolLM2):** a `"""` block spanning two lines becomes one message with a newline, the prompt hooks are `>>> ` then three `... `s then `>>> `, the system header is reported, and the output is the streamed reply plus one newline.

The whole suite is **565 tests in 59 suites**; the import allow-list still passes and the build has no dependencies.

## Limits, explicitly

- **Line-oriented, not a shell.** The model is one GGUF path on the command line; there is no registry, download or model switching, no `/save` or `/load`, and no spinner.
- **No readline layer.** The terminal's own line discipline provides basic editing; there is no history file, no completion, and no Ctrl-C cancellation inside a generation. `/bye`, `/exit`, `/quit` and end of input leave the loop.
- **`/set` covers five parameters.** `temperature`/`temp`, `top-k`, `top-p`, `seed` and `max-tokens`; everything else is a start-up flag. `--system` is fixed at start-up and survives `/clear`.
- **One active generation.** The REPL uses the single-sequence `GenerationSession`, not the M13 batch scheduler; the server remains the concurrent path.
- **Prefill is one token per pass**, as in `chat` and `generate` (plan D6); the server's scheduler is the chunked-prefill path. Prefix reuse still makes later turns cheap.
- **No recording.** Statistics are printed per turn but nothing is written to a file; standard output is the transcript if a caller redirects it.

## Read the code in this order

1. `ReplReport.swift`: `parseReplCommand`, `applyReplSetting`, then `runRepl`'s loop and `runTurn`.
2. `ChatSession.swift`: `ChatConversation.respond` and how `onText` reaches `GenerationSession.generate`.
3. `GenerationSession.swift`: the decode loop, `StreamingDecoder` pieces, `trailingText`, and the final step's unused logits.
4. `ChatReport.swift`: the buffered `chat` counterpart and the shared transcript entry.
5. `ReplTests.swift`: the five tests, in the order above.
6. `SwiftInferCLI/main.swift`: the `repl` argument parser and the `isatty` prompt switch.
