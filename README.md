<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stoker-logo-dark.svg">
    <img alt="Stoker" src="assets/stoker-logo-light.svg" width="360">
  </picture>
</p>

<p align="center">
  <strong>Local LLM inference for AMD Radeon RDNA3 on Windows</strong><br>
  Alpha · C++20 · Vulkan · GGUF
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-status">Models</a> ·
  <a href="#performance">Benchmarks</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

Stoker runs GGUF models in a terminal chat or through a local OpenAI-compatible server. For mixture-of-experts models that exceed VRAM, it keeps frequently used experts on the GPU and adapts that selection as you generate text.

> **Alpha** — Tested only on a Radeon RX 7800 XT with 16 GB of VRAM and 32 GB of system RAM under Windows. Other configurations are unverified.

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

Type `/?` for chat commands or `/bye` to exit. With the repository on your PATH, use `stoker` from any directory.

| Task | PowerShell |
| --- | --- |
| Ask a single question | `.\stoker.cmd run qwen "Why is the sky blue?"` |
| Estimate which context lengths fit | `.\stoker.cmd ctx qwen` |
| Start the local API | `.\stoker.cmd serve qwen` |
| Inspect a Hugging Face repository | `.\stoker.cmd check OWNER/NAME-GGUF` |

The server listens on `http://127.0.0.1:8080` by default. To download a model, use `.\stoker.cmd add OWNER/NAME-GGUF`. Check the model license before downloading. For unknown families, the launcher can offer a local llama.cpp server. Use `list` to see which engine a model uses.

## Model status

| Status | Models |
| --- | --- |
| Tested on the current build | Qwen4 35B-A3B, Inkling 2 Mini |
| Tested on **earlier builds only** | Qwen3.5 2B, 4B and 9B, Qwen3.8 27B, NemoChonk Nano 95B |
| Experimental (tested on the current build) | Qwen3.8 Flash Next |
| Never run in Stoker | Gemma 4, `qwen35moe` |

Flash Next passed the API tests, answered all 20 of 20 test questions correctly, and found the hidden fact in a 10,392-token prompt. Context lengths above 32K are estimates only and have not been tested.

Results apply to the [specific model files tested](docs/MODELS.md). See [family settings](tools/families.json) for the loader rules.

## Performance

Historical **generation speed in tokens per second** on the RX 7800 XT. Higher is better. Each column shows the best setting tested for that engine, including speculative decoding where it helped.

| Model and quantization | Stoker | llama.cpp | Build notes |
| --- | ---: | ---: | --- |
| Qwen4 35B-A3B · UD-IQ4_XS | **105.6** | 42.1 | Earlier greedy run |
| Qwen4 35B-A3B · GSQ-RCO IQ3_XXS | **144.3** | 48.7 | |
| Inkling 2 Mini · UD-IQ3_XXS | 62.6 | **64.4** | |
| Qwen3.5 9B · Q4_K_M | **211.4** | 129.7 | Earlier build only |
| Qwen3.8 27B · UD-IQ3_XXS | **81.0** | 54.3 | Earlier build only |
| NemoChonk Nano 95B · UD-IQ2_XXS | **70.7** | 21.0 | Earlier build only |

**Where llama.cpp was faster.** It led on Inkling 2 Mini. With speculative decoding disabled, llama.cpp also edged out Stoker on Qwen3.5 9B, at 87.3 versus 87.1 tokens/s. With a 29,885-token prompt and speculation disabled, that lead grew to 75.4 versus 72.5 tokens/s. A separate patched llama.cpp fork reached 162.5 tokens/s on the short 9B suite with speculation.

The table reports harmonic means for one user with greedy decoding and 256 generated tokens. Qwen4 and Qwen3.5 used 10 mixed prompts. The other models used 8 fresh prompts. The client timed streaming after the first token. These runs span multiple builds and have not been repeated for this release.

Read the [full results and methodology](docs/RESULTS.md), [hardware notes](docs/HARDWARE.md) and [experiment journal](docs/JOURNAL.md). The [benchmark scripts](bench/) include lab workflows that depend on local datasets, reference checkouts and a private job coordinator.

## Roadmap

- Keep generation fast when several LLMs run at once, especially when subagents work in parallel.
- Build a highly configurable harness with Stoker as an integrated inference engine.

## License

[MIT](LICENSE) © 2026 Tim Gasch. See [third-party notices](THIRD_PARTY_NOTICES.md) for llama.cpp material and [research notes](docs/RESEARCH.md) for related work.
