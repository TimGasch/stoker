# Benchmark setup

These scripts record the original lab setup. Running the engine and its offline tests does not require these tools.

- Run from the repository root. In `engines.json`, `{root}` resolves to the checkout and `{home}` to your profile.
- The model prefixes `M:` and `F:` use `STOKER_MODELS` (default `models/`). A matching filename in `STOKER_SSD` (default `~/.stoker/cache/`) takes priority.
- Set `STOKER_FORK_SERVER` for the optional patched llama.cpp executable. The regular reference build uses `refs/llama.cpp` and `third_party_build/llama-current`. Set `VS_BUILD_TOOLS` for a custom Visual Studio Build Tools location.
- Guarded runs depend on the lab's `coord/pc.py`, which is not distributed. Some experiments also need external reference checkouts, private logs, or calibration files.
- Perplexity runs require a local `bench/ppl_text.txt`. A different corpus changes the scores. See [third-party notices](../THIRD_PARTY_NOTICES.md).

The historical notes use `<REPO>` for the checkout, `<SSD_CACHE>` for cached weights and `<SSD>` and `<HDD>` for storage volumes.
