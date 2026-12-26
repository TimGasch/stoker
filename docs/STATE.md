# State

> Historical lab notes. Build names and scheduling instructions refer to the original test machine.

## 2026-12-26 00:30: Flash Next answers correctly, 15-18 t/s; waiting for the coordinator's word on the next step
Working copy: `<REPO>` (`<HDD>` is off limits except `coord/`, a junction to the shared booking list).

| Build | State |
|---|---|
| `build/` (release, 25 Dec 20:55) | the user's build for the terminal chat: do not touch. **Full regression still due** (9B, Qwen4 UD file with API; last one 16:32, before the shared expert manager came into Qwen4) |
| `build_nc3/` (development) | plus the SSD level and Qwen3.8 Flash Next. Kernel tests, shape tests and the SSD level passed (E-089), Flash Next answers (E-090). API, long context and question set NOT tested with it |

Not in `tools/families.json` yet: the rules there keep Flash Next out until it is compared with a reference and in a release.

**Next:**
1. Reference by llama.cpp with capped memory, if the coordinator allows it (proposal in the report of 00:30).
2. Speed, in this order: hyper-connections (10 ms per token at 33 GB/s, too few work groups for matrices of 320 rows), better use of the RAM as a store for experts from the SSD, prefill that reads only the experts a pass uses.
3. API, chat through the server, question set, long context; then a release build and the full regression.

Still paused: Gemma 4 12B (code ready, never run, file deleted), speed series of 2B and 4B (files deleted), full regression, Qwen4 reading speed, Gemma 26B-A4B, DeepSeek. The own copies of 9B, 4B, 2B and Gemma are gone.

| Family | State |
|---|---|
| NemoChonk | finished (E-074). Not measured again since the faster low-bit kernels (E-079) and the even split; needs its file |
| Inkling 2 Mini | finished (E-077 to E-082) |
| Qwen3.8 27B | finished (E-080, E-083, E-084), file deleted |
| Qwen4 GSQ-RCO IQ3_XXS | finished (E-085, E-086) |
| qwen35 2B, 4B | correct; speed series missing |
| Gemma 4 | never run |
| qwen35moe | code only, UNTESTED, dropped by the user |
| Qwen3.8 Flash Next | answers correctly, three ways through the engine agree (E-090); no reference yet |

Rules in force: no model downloads or deletions, no pushes, cooling below 60 C hotspot before long runs (`tools/cool.py`), `RX_PAUSE=passes,seconds` for anything longer than 30K tokens, compile with at most 3 threads below normal priority (`tmp/nbuild.ps1`), never build while llama.cpp is being measured, commit own files by name (`tools/models.py`, `tools/chat.py`, `tests/test_terminal.py`, `tests/test_models.py`, `README.md`, `stoker.cmd` belong to the coordinator).

## Works
- `python build.py` builds everything into `build/`; `RX_BUILD=build_devN` builds elsewhere while benchmarks use `build/`.
- Families: `qwen35` (dense, Qwen3.5/3.8 9B) and `qwen4exp` (Qwen4 35B-A3B), both with MTP and a 16- or 4-bit cache.
- Command line and OpenAI-compatible server with tools, separate reasoning, prefix snapshots; `--state FILE` keeps long contexts across restarts (Qwen4).
- Qwen4: experts in VRAM and system RAM with background exchange, up to 988 337 tokens read with all needles found. 9B: up to 229 943 tokens.
- Tests: kernels, selection, tiles, tokenizer, chat formats, answer parser, injection, API, state files; quality with `rxppl` against saved llama.cpp logits.

## Limits
- One user, one sequence. No state files for the 9B. Two model families.
- MTP on Qwen4 is not always token-identical to plain decoding (E-026).
- Windows pins at most about half of the RAM for the GPU (16 GB here); experts beyond that cannot be loaded.
- Quality was compared with llama.cpp on the same quantised weights only, on 3 000 to 8 000 tokens, up to 8 192 tokens of context.

## Next steps
1. 9B without speculation at long contexts: llama.cpp is slightly faster at 30 000 tokens.
2. Reuse of the shared-memory idea (E-055) for the value stage; larger slices.
3. DFlash drafters; NemoChonk support if the owner wants it (6-10 h, RAM is the risk).
4. Temperature series: scripts exist (`--temp`), not measured yet with the current builds.
5. Several requests at once.

## Traps
- Heat: minutes of full load with everything in VRAM bring the graphics memory to 92 C (9B prompt of 230 000 tokens; question set on Muse). The guard stops above 92 and locks the GPU. Read long prompts in stages with state files, pause between requests (`breathe` in `bench/suite.py`).
- `coord/GPU_LOCKED` or exit 77: stop everything, tell the coordinator, never unlock yourself. Start jobs with `tools/guarded.sh`.
- The guard counts in GiB, the engine prints 1e9 bytes. Book what is really needed.
- Driver 26.12.1 miscompiles some unrolled kernels (E-017): no new variant without `tests/test_kernels`.
- A result of exactly zero, a perfect score or "no difference at all" is first of all a reason to check the script (E-034, E-045).
- Load models from the SSD (`<SSD_CACHE>`, keep 30 GB free, one copy at a time); from the hard disk the first prompts still wait for weights.
- Do not edit a shell script while it runs, and do not compile during a run that is tight on RAM.
- `RX_VALIDATE=1` validation layer, `RX_PROFILE=1` stage times, `RX_STATS=1` expert hits, `RX_TRACE=file` expert trace, `RX_VRAM_TOTAL` VRAM limit of the process.
