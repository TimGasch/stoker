<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stoker-logo-dark.svg">
    <img alt="Stoker" src="assets/stoker-logo-light.svg" width="360">
  </picture>
</p>

<p align="center">
  <strong>Local LLM inference for AMD Radeon RDNA3 on Windows</strong><br>
  <strong>Version 0.3 alpha</strong> · C++20 · Vulkan · GGUF
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-status">Models</a> ·
  <a href="#performance">Benchmarks</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

Stoker runs GGUF models in a terminal chat or through a local OpenAI-compatible server. For mixture-of-experts models that exceed VRAM, it keeps frequently used experts on the GPU and adapts that selection as you generate text.

> **Alpha 0.3 (in development)** — Commands, file formats and results can change. Development hardware is a Radeon RX 7800 XT with 16 GB of VRAM and 32 GB of system RAM under Windows.

## What's new in Alpha 0.3

**Several agents at once.** `serve --batch 4` lets up to four conversations with Qwen4 35B write together on one copy of the model. Four agents with conversations of 22,000 to 30,000 tokens, each sending about 250 new tokens and reading 256 per turn:

| Serving | Total tokens/s | Mean wait for the first token | Longest wait |
| --- | ---: | ---: | ---: |
| One request at a time | 87 | 4.99 s | 9.72 s |
| `--batch 4`, all four send at once | **137** | 0.92 s | 1.50 s |
| `--batch 4`, sent 0.6 s apart | 129 | **0.39 s** | 0.58 s |

The price is speed per agent: with four busy, each reads its answer at about 40 tokens/s instead of 106, and a single conversation on a `--batch 4` server at about 73. See [joint decoding](#joint-decoding-experimental-qwen4-35b) for setup and limits.

<sub>RX 7800 XT, IQ3_XXS, 4-bit cache, temperature 0, `bench/agent_turns.py`, four timed rounds, one run each on 30 December 2026. The one-at-a-time server used one draft and a 1536 MiB GPU session pool, and also read each agent's last answer again (about 490 tokens per turn against 300). <a href="results/agents_0.3/">Raw data</a>.</sub>

**Images and video.** The dense Qwen 3.5 family and Flash Next now read images inside Stoker, and Qwen4 35B accepts [short video clips](#video-input-experimental) (experimental).

**Automatic VRAM budgeting for discrete RDNA3 GPUs.** Following the [RX 7900 XTX report](https://github.com/TimGasch/stoker/issues/1), Stoker now uses the selected GPU's Vulkan memory heap and current budget for model selection, context estimates and MoE expert placement. No card name or manual size setting is required. The launcher uses a 16 GiB reference estimate with a warning if the Vulkan probe fails.

Below 16 GiB, the total target scales with heap size. Above 16 GiB, the desktop and driver allowance stays constant. At load time Stoker subtracts existing GPU buffers and reserves 1.6 GB of the remaining Vulkan budget before placing experts.

| Device-local heap (GiB) | 8 | 12 | 16 | 20 | 24 | 32 | 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 total target (decimal GB) | 5.8 | 8.7 | 11.6 | 15.9 | 20.2 | 28.8 | 46.0 |

These are calculated targets before the live budget limit. Local testing covers the RX 7800 XT. See the [RX 7900 XTX community report](#community-report-on-the-rx-7900-xtx) for measured memory use on a 24 GB card. Model size, context and available system RAM still limit what fits. Integrated GPUs with shared memory are outside this calculation's intended scope.

Leave `RX_VRAM_TOTAL` unset for automatic sizing. A positive value requests a total target in decimal GB subject to the card's safety limit. `--expert-vram` can further limit the expert budget in GB.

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
# Optional 16 GiB benchmark setting. Omit on larger cards.
$env:RX_VRAM_TOTAL='12.2'
.\build\stoker.exe serve -m MODEL.gguf -c 65536 --drafts 1 --lookup --kv-bits 4 --expert-usage results\qwen4\usage_calib.txt
```

After the benchmark, run `Remove-Item Env:RX_VRAM_TOTAL -ErrorAction SilentlyContinue` to restore automatic sizing in this PowerShell session.

The benchmark verifies the entire edited Python function against a string replacement, ignoring the surrounding code fence and outer whitespace. It times streamed output after the first token. See the [experiment journal](docs/JOURNAL.md) for separate mixed-prompt and repetition results.

## Video input (experimental)

Qwen4 35B accepts local MP4, MOV, M4V, MKV, WebM and AVI clips through the terminal. Use a matching Qwen4 vision projector and put both FFmpeg and ffprobe on PATH. With the projector registered, Stoker enables vision automatically for video files.

```powershell
.\stoker.cmd run qwen4 --file "D:\clips\demo.mp4" "What changes, and when?"
```

In a chat, enter `/attach "D:\clips\demo.mp4"` and ask your question on the next line. Use `/clear` before starting a new conversation. Video chats cannot be saved.

Stoker samples about two frames per second for short clips and at most 32 frames across the full duration. It scales frames to fit 512 x 512 pixels. The Vulkan encoder applies both temporal patch weights to consecutive frames and inserts a video token span for each timestamped pair. Timestamps are approximate. Brief events can be missed, especially in longer videos. Audio is ignored. Decoding times out after 120 seconds.

For local API clients, import `video_parts` from `tools/attachments.py` and use `video_parts(path) + [{"type": "text", "text": question}]` as the user message content. Start the server with `--mmproj auto`. The client sends time labels and Stoker-specific `video_pair` parts containing two base64 image URLs each. The server accepts up to 32 visual inputs per conversation, including at most eight stills. It does not open video paths or fetch `video_url` links.

## Files and images

Attach local files to a question with one or more `--file` arguments. Interactive chat also accepts `/attach "C:\path with spaces\notes.md"`. Send the question on the next line. Use `/detach` to discard pending attachments or `/clear` to forget the conversation and pending files.

```powershell
.\stoker.cmd run qwen --file README.md --file tools\chat.py "Compare the help text with the README."
.\stoker.cmd add "D:\models\vision\model.gguf" --name vision --mmproj "D:\models\vision\mmproj-F16.gguf"
.\stoker.cmd run vision --file screen.png "Read the error message."
.\stoker.cmd serve vision --mmproj "D:\models\vision\mmproj-F16.gguf"
```

Replace `qwen` and `vision` with registered model names. UTF-8 files (including source, CSV and JSON) and DOCX body text go through the normal text model. PDF text extraction optionally uses `pypdf` (`python -m pip install pypdf`). Scans, embedded pictures and layout are skipped. For text files and still images the limit is 16 MiB per file and the combined prompt must fit the context. Text attachments are part of the chat history and any saved transcript.

Qwen4 35B, Qwen3.8 Flash Next and the dense Qwen 3.5 family (`qwen35`, for example Bonsai 2.5 27B) read images inside Stoker, with a `qwen3vl_merger` projector made for that model. Register the projector once with `stoker vision NAME --mmproj FILE`, or pass `--mmproj` to `run` or `serve`. Other models need a matching projector and a local llama.cpp server (LM Studio or `STOKER_LLAMA_SERVER`). For them, the first image attached via `/attach` switches the chat to llama.cpp and keeps its message history, `/clear` returns to the original engine, and the context defaults to at most 4096 tokens (`--ctx` at startup changes it). PNG, JPEG and WebP work either way. Images and text must fit the context. Conversations with images cannot be saved yet.

```powershell
.\stoker.cmd vision vision --mmproj "D:\models\vision\mmproj-F16.gguf"
.\stoker.cmd vision qwen35-2B --source unsloth/Qwen3.5-2B-GGUF
.\stoker.cmd serve vision --mmproj auto
```

Stoker checks the registered projector first, then looks beside the model. For a known source, it can offer to fetch a missing projector on first use. Supply `--yes` for unattended setup. When several releases share a directory, specify the matching file explicitly. `stoker list` marks registered projectors with `images`. Start the server with `--mmproj auto` to accept OpenAI chat messages containing `image_url` data URLs and text parts: natively for Qwen4 35B, Flash Next and dense Qwen 3.5, otherwise through llama.cpp. Clients read their own files.

## Saved conversations

Stoker supports saved contexts for `qwen4exp`. Flash Next uses the same code but has not been tested with sessions. In terminal chat, use `/save work-1`, `/sessions` and `/load work-1`. Saving replaces the checkpoint and its JSON transcript, including the system message. Subsequent turns leave the checkpoint unchanged. Both files contain private conversation data.

For `/v1/chat/completions`, add `"session": "work-1"` and keep sending the full `messages` array. The server reuses the matching prompt prefix and reports `usage.prompt_tokens_details.cached_tokens`. Omitting `session` selects the unnamed conversation. Names are case-insensitive, 1–200 ASCII letters, digits, dots or hyphens, excluding `.` and `..`.

Inactive API contexts share a 2048 MiB RAM budget. Least recently used contexts spill to `%LOCALAPPDATA%\Stoker\sessions`. RAM-only entries disappear on exit. Terminal checkpoints are separate from automatic cache files. Set `STOKER_SESSION_DIR` and `STOKER_SESSION_MB` before launching, or pass `--session-dir DIR --session-mb 2048` directly to `build\stoker.exe serve`. Zero forces disk storage for states outside the optional GPU pool.

### Two agents on one Qwen4 server (experimental)

Run one server with one copy of the weights. Give each text client its own session name and send the full message history on every turn.

    .\stoker.cmd serve qwen4 --ctx 8192 --session-vram-mb 256

The optional budget is one pool on the GPU. It holds the used KV and recurrent state of waiting conversations, as many as fit; a short Qwen4 conversation takes about 70 MiB. When no hole in the pool is big enough but the free space is, the states are moved together. This takes space away from experts. States that do not fit use the existing RAM and disk policy. The default is zero. Requests still run one at a time. GPU checkpoints are temporary and do not replace explicit saves.

Add "cache_metrics": true to a chat request to measure session_select_ms and, on Qwen4, small_pass_uses and small_pass_misses when available. These count expert accesses in passes of up to eight tokens, including speculative work. They are separate from prompt prefix reuse. The server's ttft_ms excludes queueing and session selection. Measure time to first streamed content at the client as well.

    python bench/multi_agent.py qwen4
    python bench/multi_agent.py qwen4 --server-args --session-vram-mb 256


State format 3 checks all GGUF paths, sizes and modification times, context length, cache precision and MTP configuration. Old, incompatible or damaged states trigger a warning and prompt replay. Run `python tests/test_sessions.py build\stoker.exe MODEL` with a Qwen4 35B GGUF to compare uninterrupted and alternating conversations.

### Joint decoding (experimental, Qwen4 35B)

`--batch 2`, `3` or `4` lets that many conversations decode together, one token each per pass. The option is passed to the engine directly:

    build\stoker.exe serve -m MODEL -c 34816 --kv-bits 4 --batch 4

A client can name its conversation with `session`; without a name the server finds the conversation again by its history (`python tests/test_batch_sessions.py`). More than four conversations take turns on the four places, and one that lost its place is read again. A joint pass gives the same greedy result as decoding each conversation alone without drafts. A follow-up turn goes on from the conversation's state, so its last answer is not read again. Reading rounds slightly differently from decoding, so a later turn can be worded differently than on a server that reads the answer again. A new prompt is read while the other conversations pause. This mode has no drafts and no saved sessions, and images have not been tested in it.

**Tool calls** work in this mode. Four tool requests sent together at temperature 0 gave the same results as one at a time. Sampling matters: four recorded OpenCode requests to read a file, sent with eight seeds each and thinking off, called the tool 19 of 32 times at temperature 1.0 (the server default), 25 times at 0.6 and 31 times at 0.3. Give agent clients a low temperature.

[`tools/opencode-stoker.json`](tools/opencode-stoker.json) is an [OpenCode](https://opencode.ai) configuration for this server. It expects port 8080 and a context of 34816 tokens, sets temperature 0.3, asks before shell commands and turns off subagent tasks. Only reading a file has been tested with it, with thinking off (`--no-think` on the server): four agents at once, three rounds, and all 12 runs read their file. Start OpenCode from your project folder:

```powershell
$env:OPENCODE_CONFIG = "C:\path\to\stoker\tools\opencode-stoker.json"
opencode
```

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
| Qwen4 35B-A3B · UD-IQ4_XS | **125.3** | 42.1 | 0.3 alpha |
| Qwen4 35B-A3B · GSQ-RCO IQ3_XXS | **144.1** | 48.7 | 0.3 alpha |
| Inkling 2 Mini · UD-IQ3_XXS | **68.3** | 64.4 | 0.3 alpha |
| Qwen3.5 9B · Q4_K_M | **211.4** | 129.7 | Earlier build |
| Qwen3.8 27B · UD-IQ3_XXS | **81.0** | 54.3 | Earlier build |
| NemoChonk Nano 95B · UD-IQ2_XXS | **65.7** | 21.0 | 0.2 alpha |

**Where llama.cpp was faster.** In the original runs it led on Inkling 2 Mini (64.4 against 62.6 tokens/s); the current Stoker build is ahead, but llama.cpp was not run again. With speculative decoding disabled, llama.cpp also edged out Stoker on Qwen3.5 9B, at 87.3 versus 87.1 tokens/s. With a 29,885-token prompt and speculation disabled, that lead grew to 75.4 versus 72.5 tokens/s. A separate patched llama.cpp fork reached 162.5 tokens/s on the short 9B suite with speculation.

The table reports harmonic means for one user with greedy decoding and 256 generated tokens. Qwen4 and Qwen3.5 used 10 mixed prompts. The other models used 8 fresh prompts. The client timed streaming after the first token. Stoker values marked 0.2 alpha were measured on 28 December 2026 and those marked 0.3 alpha on 30 December 2026, with the same prompts and settings, three rounds each ([0.3 data](results/readme_check_0.3/)). All llama.cpp values and the rows marked as earlier build come from the original runs, which span several builds and were not repeated.

See the [changelog](CHANGELOG.md) for what changed since v0.1.

Read the [full results and methodology](docs/RESULTS.md), [hardware notes](docs/HARDWARE.md) and [experiment journal](docs/JOURNAL.md). The [benchmark scripts](bench/) include lab workflows that depend on local datasets, reference checkouts and a private job coordinator.

### Community report on the RX 7900 XTX

[@i-nlald-dev](https://github.com/i-nlald-dev) reported roughly twice the generation speed with v0.3 alpha (`461ab8b`) while running Stoker as an OpenClaw backend. With automatic VRAM budgeting, Stoker kept 8,156 of 10,496 experts on the GPU, up from 2,771 in v0.2.

| Metric | v0.2 | v0.3 |
| :--- | ---: | ---: |
| Generation at 100k–120k tokens of context | 66–80 tokens/s | **141–147 tokens/s** |
| End-to-end prefill time for ~110k tokens | ~104 s | **~56 s** |
| Total GPU memory used | 11.49 GB | 20.24 GB |
| Expert weights in system RAM | 13.16 GB | 3.99 GB |
| Model load time | 9.8–16.7 s | 8.6 s |

Both versions ran Qwen4-35B-A3B (UD-IQ4_XS) with the same flags on Windows 10 Pro, an RX 7900 XTX (24 GB) and 64 GB of RAM. The user configured a 262,144-token context window, one draft and a 4-bit KV cache. Image input and KV cache reuse also worked.

The [full report in issue #1](https://github.com/TimGasch/stoker/issues/1) includes the launch flags and calibration details. These figures come from server logs for live agent requests on one machine with one expert calibration file. The workload varied between requests, so the results are separate from the fixed-prompt benchmarks above.

## Roadmap

- Keep generation fast when several LLMs run at once, especially when subagents work in parallel. Joint decoding is the first step; drafts and reading new prompts without pausing the others are still missing.
- Build a highly configurable harness with Stoker as an integrated inference engine.

## License

[MIT](LICENSE) © 2026 Tim Gasch. See [third-party notices](THIRD_PARTY_NOTICES.md) for llama.cpp material and [research notes](docs/RESEARCH.md) for related work.
