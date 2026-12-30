# Changelog

All figures were measured on a Radeon RX 7800 XT (16 GB) with 32 GB of RAM under Windows. Conditions and raw notes are in [docs/JOURNAL.md](docs/JOURNAL.md).

## v0.3 alpha (in development)

### New
- **Joint decoding** (experimental, Qwen4 35B): `build\stoker.exe serve ... --batch 4` lets up to four conversations write together. A follow-up turn goes on from the conversation's state. Without a `session` name the server finds a conversation again by its history.
- **OpenCode configuration** (`tools/opencode-stoker.json`): tool calls work with joint decoding; in three rounds of four agents all 12 runs read their file (temperature 0.3, thinking off). Other tools are not tested.
- **GPU session pool** (`--session-vram-mb`): when requests run one at a time, the states of waiting conversations can stay on the GPU.
- **Images inside the engine** now also for the dense Qwen3.5 family and Flash Next.
- **Video input** (experimental, Qwen4 35B): local clips through `--file` and `/attach`, sampled frames only, no audio.
- **VRAM budget from the card:** model selection, context estimates and expert placement use the Vulkan memory heap of the selected GPU. Only the RX 7800 XT has been tested.

### Four agents on one server
Four conversations of 22,000 to 30,000 tokens (mean 24,800), Qwen4 35B IQ3_XXS, about 250 tokens of new text and 256 output tokens per agent and turn, four timed rounds (`bench/agent_turns.py`, 30 December 2026). Per turn, the joint server reads about 300 tokens and the one-at-a-time server about 490, because it reads the last answer again. The wait is the time to the first token.

| Serving | Total tokens/s | Mean wait | Longest wait |
| --- | ---: | ---: | ---: |
| One request at a time (1 draft, GPU session pool) | 87 | 4.99 s | 9.72 s |
| `--batch 4`, all four send at once | 137 | 0.92 s | 1.50 s |
| `--batch 4`, sent 0.6 s apart | 129 | 0.39 s | 0.58 s |

With `--batch 4` each agent reads its answer at about 40 tokens/s, against about 106 when the requests take turns.

### Limits
- Joint decoding has no drafts: a single conversation reads its answer at about 73 tokens/s instead of 106. It has no saved sessions.
- A new prompt is read while the other conversations pause.
- Single user, about the same speed as 0.2: Qwen4 UD-IQ4_XS 126.0 -> 125.3 tokens/s, GSQ-RCO IQ3_XXS 144.9 -> 144.1, Inkling 2 Mini 68.0 -> 68.3.

## v0.2 alpha

### New
- **Version:** `stoker --version` (also `-v`); the start screen, `stoker serve` and the engine show that this is an alpha.
- **Start screen** of the chat: the Stoker logo drawn from the SVG, model, context, card and experts beside it; the flame moves while the model loads (`STOKER_NO_ANIMATION=1` keeps it still). `python tools/logo.py` shows it without a model.
- **Images inside the engine** for Qwen4 35B: `--mmproj`, `--image`, `image_url` parts in `/v1/chat/completions`. PNG, JPEG and other formats that Windows can decode. Other models with a projector use llama.cpp.
- **File attachments** in the launcher: `--file`, `/attach`, `/paste`, `/detach` for text files, DOCX, the text of PDFs and images. `stoker vision` sets up the projector of a model.
- **Prompt lookup** (`--lookup`, greedy): continuations found in the prompt or the answer are verified by the model in batches. On Qwen4 it works together with the MTP head.
- **Saved conversations** for Qwen4: `/save`, `/load`, `/sessions` in the chat, a `session` field in the API, a RAM budget with spill to disk.
- **More model files:** Ternary Bonsai 2.5 27B (Hadamard transform over 1024 values), Qwen4 35B in NVFP4 from a Basalt file (`tools/basalt_to_gguf.py`), Qwen 3.8 Flash Next GSQ-RCO Q2_0.

### Faster
| Writing, tokens/s | v0.1 | v0.2 |
|---|---:|---:|
| Qwen4 35B, free text, 1 draft | 140.3 | 141.0 |
| Qwen3.5 2B, free text | 277.7 | 294.3 |
| Qwen3.5 4B, free text | 148.9 | 154.5 |
| Qwen4 35B, returning edited source files, `--lookup`, 64k context | 146.5 | 279.9 |
| Qwen3.5 2B, returning an edited function, `--lookup` | 283 | 1323 |

The first three rows are a direct comparison of both builds with identical outputs. In the last two, "v0.1" means the same task without prompt lookup. Lookup helps text that repeats its source; it does nearly nothing for free text.

Qwen4 35B was ready after 13.0 s instead of 19.5 s in one pair of measurements (Windows file caching can affect it).

### Limits
- Image input has been checked with drawn pictures and screenshots of text, not with photographs. No video. At most 1280 image tokens per picture. Conversations with pictures cannot be saved.
- Flash Next, the dense Qwen models and Ternary Bonsai read images through llama.cpp; with Bonsai this is not tested.
- Saved conversations are not tested with Flash Next.

## v0.1

First public alpha.
