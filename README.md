<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stoker-logo-dark.svg">
    <img alt="Stoker" src="assets/stoker-logo-light.svg" width="360">
  </picture>
</p>

<p align="center">
  <strong>Local LLM inference for AMD Radeon RDNA3 on Windows</strong><br>
  <strong>Version 0.2 alpha</strong> · C++20 · Vulkan · GGUF
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-status">Models</a> ·
  <a href="#performance">Benchmarks</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

Stoker runs GGUF models in a terminal chat or through a local OpenAI-compatible server. For mixture-of-experts models that exceed VRAM, it keeps frequently used experts on the GPU and adapts that selection as you generate text.

> **Alpha 0.2** — Early software: commands, file formats and results can change. Tested only on a Radeon RX 7800 XT with 16 GB of VRAM and 32 GB of system RAM under Windows. Other configurations are unverified.

## Quick start

Install the **Vulkan SDK**, **Visual Studio Build Tools** with the C++ toolchain, and **Python 3.11+**. Open PowerShell in the repository root and check that the SDK installer set `VULKAN_SDK`.

```powershell
python build.py
python tests/test_models.py
python tests/test_terminal.py
```

Bring a supported GGUF file. Replace the example path with your local file. Stoker registers it in place.

```powershell
.\stoker.cmd add ".\models\Qwen3.5-4B-Q4_K_M.gguf" --name qwen
.\stoker.cmd list
.\stoker.cmd run qwen --verbose
```

`.\stoker.cmd --version` shows the version you are running.

<p align="center">
  <img alt="Start screen of the Stoker chat: animated flame, version 0.2 alpha and facts about the loaded model" src="assets/stoker-start.gif" width="800"><br>
  <sub>Start screen of the chat. The model figures are example values.</sub>
</p>

Type `/?` for chat commands or `/bye` to exit. With the repository on your PATH, use `stoker` from any directory.

| Task | PowerShell |
| --- | --- |
| Ask a single question | `.\stoker.cmd run qwen "Why is the sky blue?"` |
| Estimate which context lengths fit | `.\stoker.cmd ctx qwen` |
| Start the local API | `.\stoker.cmd serve qwen` |
| Inspect a Hugging Face repository | `.\stoker.cmd check OWNER/NAME-GGUF` |

The server listens on `http://127.0.0.1:8080` by default. To download a model, use `.\stoker.cmd add OWNER/NAME-GGUF`. Check the model license before downloading. For unknown families, the launcher can offer a local llama.cpp server. Use `list` to see which engine a model uses.

## Prompt lookup

For greedy decoding on dense Qwen3.5 and Flash Next without an active MTP head, and on Qwen4 35B with or without it, try the optional `--lookup` flag. The engine finds continuations in the prompt or the current answer and verifies them with the model in batches of up to eight tokens. This helps most when editing existing text. Ordinary conversation can benefit less, and verification can cost extra time on disk-backed models. Floating-point differences between batch sizes can change a greedy choice.

```powershell
.\stoker.cmd run qwen35-2B --temp 0 --lookup --nothink --file example.py "Rename total to subtotal and return the entire file."
python bench\verified_edit.py build\stoker.exe D:\models\Qwen3.5-2B-Q4_K_M.gguf --runs 5
```

On Qwen4 the two work together: `--drafts 1 --lookup` verifies long matches in passes of eight and drafts with the MTP head everywhere else. For a 64k context on the RX 7800 XT the fastest tested setting for copy-heavy work is below; free text gains nothing from lookup: about 139 tokens/s with one draft and 155 with `--drafts 3`, which suits chat better. Numbers are in the journal.

```powershell
$env:RX_VRAM_TOTAL='12.2'
.\build\stoker.exe serve -m MODEL.gguf -c 65536 --drafts 1 --lookup --kv-bits 4 --expert-usage results\qwen4\usage_calib.txt
```

The benchmark verifies the entire edited Python function against a string replacement, ignoring the surrounding code fence and outer whitespace. It times streamed output after the first token. See the [experiment journal](docs/JOURNAL.md) for separate mixed-prompt and repetition results.

## Files and images

Attach local files to a question with one or more `--file` arguments. Interactive chat also accepts `/attach "C:\path with spaces\notes.md"`. Send the question on the next line. Use `/detach` to discard pending attachments or `/clear` to forget the conversation and pending files.

```powershell
.\stoker.cmd run qwen --file README.md --file tools\chat.py "Compare the help text with the README."
.\stoker.cmd add "D:\models\vision\model.gguf" --name vision --mmproj "D:\models\vision\mmproj-F16.gguf"
.\stoker.cmd run vision --file screen.png "Read the error message."
.\stoker.cmd serve vision --mmproj "D:\models\vision\mmproj-F16.gguf"
```

Replace `qwen` and `vision` with registered model names. UTF-8 files (including source, CSV and JSON) and DOCX body text go through the normal text model. PDF text extraction optionally uses `pypdf` (`python -m pip install pypdf`). Scans, embedded pictures and layout are skipped. The limit is 16 MiB per file and the combined prompt must fit the context. Text attachments are part of the chat history and any saved transcript.

Qwen4 35B reads images inside Stoker. Register its projector once with `stoker vision NAME --mmproj FILE`, or pass `--mmproj` to `run` or `serve`. Other models need a matching projector and a local llama.cpp server (LM Studio or `STOKER_LLAMA_SERVER`). For them, the first image attached via `/attach` switches the chat to llama.cpp and keeps its message history, `/clear` returns to the original engine, and the context defaults to at most 4096 tokens (`--ctx` at startup changes it). PNG, JPEG and WebP work either way. Images and text must fit the context. Conversations with images cannot be saved yet.

```powershell
.\stoker.cmd vision vision --mmproj "D:\models\vision\mmproj-F16.gguf"
.\stoker.cmd vision qwen35-2B --source unsloth/Qwen3.5-2B-GGUF
.\stoker.cmd serve vision --mmproj auto
```

Stoker checks the registered projector first, then looks beside the model. For a known source, it can offer to fetch a missing projector on first use. Supply `--yes` for unattended setup. When several releases share a directory, specify the matching file explicitly. `stoker list` marks registered projectors with `images`. Start the server with `--mmproj auto` to accept OpenAI chat messages containing `image_url` data URLs and text parts: natively for Qwen4 35B, otherwise through llama.cpp. Clients read their own files.

## Saved conversations

Stoker supports saved contexts for `qwen4exp`. Flash Next uses the same code but has not been tested with sessions. In terminal chat, use `/save work-1`, `/sessions` and `/load work-1`. Saving replaces the checkpoint and its JSON transcript, including the system message. Subsequent turns leave the checkpoint unchanged. Both files contain private conversation data.

For `/v1/chat/completions`, add `"session": "work-1"` and keep sending the full `messages` array. The server reuses the matching prompt prefix and reports `usage.prompt_tokens_details.cached_tokens`. Omitting `session` selects the unnamed conversation. Names are case-insensitive, 1–200 ASCII letters, digits, dots or hyphens, excluding `.` and `..`.

Inactive API contexts share a 2048 MiB RAM budget. Least recently used contexts spill to `%LOCALAPPDATA%\Stoker\sessions`. RAM-only entries disappear on exit. Terminal checkpoints are separate from automatic cache files. Set `STOKER_SESSION_DIR` and `STOKER_SESSION_MB` before launching, or pass `--session-dir DIR --session-mb 2048` directly to `build\stoker.exe serve`. Zero forces disk storage.

State format 3 checks all GGUF paths, sizes and modification times, context length, cache precision and MTP configuration. Old, incompatible or damaged states trigger a warning and prompt replay. Run `python tests/test_sessions.py build\stoker.exe MODEL` with a Qwen4 35B GGUF to compare uninterrupted and alternating conversations.

## Model status

| Status | Models |
| --- | --- |
| Tested on the current build | Qwen4 35B-A3B, Inkling 2 Mini, Qwen3.5 2B and 4B, NemoChonk Nano 95B, Ternary Bonsai 2.5 27B |
| Tested on **earlier builds only** | Qwen3.5 9B, Qwen3.8 27B |
| Experimental (tested on the current build) | Qwen3.8 Flash Next |
| Never run in Stoker | Gemma 4, `qwen35moe` |

Flash Next (UD-IQ1_S) passed the API tests, answered all 20 of 20 test questions correctly, and found all five hidden facts in a 9,979-token prompt. Context lengths above 32K are estimates only and have not been tested.

Results apply to the [specific model files tested](docs/MODELS.md). See [family settings](tools/families.json) for the loader rules.

## Performance

**Generation speed in tokens per second** on the RX 7800 XT. Higher is better. Each column shows the best setting tested for that engine, including speculative decoding where it helped.

| Model and quantization | Stoker | llama.cpp | Stoker value measured with |
| --- | ---: | ---: | --- |
| Qwen4 35B-A3B · UD-IQ4_XS | **126.0** | 42.1 | 0.2 alpha |
| Qwen4 35B-A3B · GSQ-RCO IQ3_XXS | **144.9** | 48.7 | 0.2 alpha |
| Inkling 2 Mini · UD-IQ3_XXS | **68.0** | 64.4 | 0.2 alpha |
| Qwen3.5 9B · Q4_K_M | **211.4** | 129.7 | Earlier build |
| Qwen3.8 27B · UD-IQ3_XXS | **81.0** | 54.3 | Earlier build |
| NemoChonk Nano 95B · UD-IQ2_XXS | **65.7** | 21.0 | 0.2 alpha |

**Where llama.cpp was faster.** In the original runs it led on Inkling 2 Mini (64.4 against 62.6 tokens/s); the current Stoker build is ahead, but llama.cpp was not run again. With speculative decoding disabled, llama.cpp also edged out Stoker on Qwen3.5 9B, at 87.3 versus 87.1 tokens/s. With a 29,885-token prompt and speculation disabled, that lead grew to 75.4 versus 72.5 tokens/s. A separate patched llama.cpp fork reached 162.5 tokens/s on the short 9B suite with speculation.

The table reports harmonic means for one user with greedy decoding and 256 generated tokens. Qwen4 and Qwen3.5 used 10 mixed prompts. The other models used 8 fresh prompts. The client timed streaming after the first token. Stoker values marked 0.2 alpha were measured again on 28 December 2026 with the same prompts and settings, three rounds each. All llama.cpp values and the rows marked as earlier build come from the original runs, which span several builds and were not repeated.

See the [changelog](CHANGELOG.md) for what changed since v0.1.

Read the [full results and methodology](docs/RESULTS.md), [hardware notes](docs/HARDWARE.md) and [experiment journal](docs/JOURNAL.md). The [benchmark scripts](bench/) include lab workflows that depend on local datasets, reference checkouts and a private job coordinator.

## Roadmap

- Keep generation fast when several LLMs run at once, especially when subagents work in parallel.
- Build a highly configurable harness with Stoker as an integrated inference engine.

## License

[MIT](LICENSE) © 2026 Tim Gasch. See [third-party notices](THIRD_PARTY_NOTICES.md) for llama.cpp material and [research notes](docs/RESEARCH.md) for related work.
