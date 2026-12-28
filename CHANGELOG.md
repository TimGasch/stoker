# Changelog

All figures were measured on a Radeon RX 7800 XT (16 GB) with 32 GB of RAM under Windows. Conditions and raw notes are in [docs/JOURNAL.md](docs/JOURNAL.md).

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
