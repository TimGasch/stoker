# Third-party notices

## [llama.cpp](https://github.com/ggml-org/llama.cpp)

The [upstream MIT license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) covers the following material from llama.cpp.

- [src/codebooks.inc](src/codebooks.inc) contains repacked IQ1 and IQ2 tables from `ggml-common.h`.
- `bench/ppl_text.txt` includes llama.cpp documentation used for perplexity measurements. The local corpus also contains OXIL and speculative decoding study excerpts. It is excluded from distribution pending verification of those excerpts.

- The image encoder ([src/vision.cpp](src/vision.cpp), `shaders/vit_*.comp`) follows the computation of llama.cpp's `qwen3vl` model. No source is copied.

See [Research notes](docs/RESEARCH.md) for the projects and revisions consulted.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Model files

No model weights are part of this repository. Sources and licences of the files used are listed in [docs/MODELS.md](docs/MODELS.md).

Ternary Bonsai 2.5 27B is published by [Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) under Apache 2.0 and is built from Qwen3.8-27B (Alibaba Cloud). Its notice asks, without making it a condition, for the attribution "Created using Bonsai by Prism ML." when the model is publicly deployed or redistributed.
