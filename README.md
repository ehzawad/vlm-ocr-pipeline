# vlm-ocr-pipeline

Turns Bengali and English document pages (images or PDFs) into Markdown on a CPU. No GPU needed.

It runs [Granite Docling V2 500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m) in 4-bit with the Bengali adapter
[ehzawad/granite-docling-v2-500m-bn](https://huggingface.co/ehzawad/granite-docling-v2-500m-bn), using llama.cpp.

## How a page is read

1. The page is read with the Bengali adapter switched on.
2. The output is kept if it is complete, valid and mostly in Bengali script.
3. Otherwise (an English page, romanized Bengali, broken or endless output) the page is read again with the adapter switched off, which
   is the original base model.
4. The result is saved as Markdown.

## Setup

You need Linux, git, CMake, a C++ compiler, and either [uv](https://docs.astral.sh/uv/) or Python 3.12+.

1. Accept the license on the [adapter's page](https://huggingface.co/ehzawad/granite-docling-v2-500m-bn).
2. Run the setup. It builds llama.cpp, downloads the models and converts the adapter, all inside this folder (about 1.2 GB). If you are
   not logged in to Hugging Face, it stops and shows the login command; run it again afterwards.

```bash
git clone https://github.com/ehzawad/vlm-ocr-pipeline
cd vlm-ocr-pipeline
./setup.sh
```

## Use

```bash
.venv/bin/python ocr.py page.jpg
.venv/bin/python ocr.py scans/ report.pdf -o out
```

For each input you get:

- `out/NAME.md`: the text, with tables
- `out/NAME.jsonl`: one line per page with the model used, why, whether the output is complete, the time and the raw DocLang

Running the same command again skips the pages that are already done.

| option | default | meaning |
|---|---|---|
| `-o`, `--out` | `out` | output folder |
| `--base-only` | off | skip the adapter pass. Saves time when nothing is in Bengali |
| `--parallel` | 4 | pages read at the same time |
| `--threads` | physical cores | CPU threads |
| `--dpi` | 200 | resolution for PDF pages |
| `--max-tokens` | 8192 | longest output per page |

## Speed

Measured on a 12-core Intel Xeon Silver 4214R from 2020, with 12 threads:

| | |
|---|---|
| 8 full Bengali pages, 4 at a time | 46 s per page, 3.3 GB RAM |
| Reading one A4 page image at 200 dpi | 22 s |
| Reading one page image of about 1000 × 1600 px | 6 s |
| Writing the text, one page at a time | 32 to 38 tokens/s (a full Bengali page is about 2,400 tokens) |

Pages that go to the base model take two passes, so about twice as long.

## Accuracy

Text similarity (1-NED, higher is better) on 8 pages of
[NayanaOCRBench](https://huggingface.co/datasets/Cognitive-Lab/NayanaOCRBench_Natural) Bengali:

| | against the human reference |
|---|---|
| adapter on a GPU, full precision (published outputs) | 0.474 |
| adapter in this pipeline, 4-bit on a CPU | 0.472 |
| base model on a GPU (published outputs) | 0.501 |

Eight pages only show that the CPU version keeps up with the GPU version. They are too few to compare the adapter with the base model:
on all 467 pages the [model card](https://huggingface.co/ehzawad/granite-docling-v2-500m-bn) reports 0.726 for the adapter and 0.704 for
the base model.

## Limits

- **One level of detail.** The model can read a tile of the page as 64 or 256 tokens. The original GPU code picks one per page; the
  llama.cpp version used here always uses 64.
- **Unreleased llama.cpp code.** Support for this model is an open pull request
  ([#33607](https://github.com/ggml-org/llama.cpp/pull/33607)). `setup.sh` pins one commit of it, and the vision file only works with that
  version.
- **No UTF-8 guard.** The original code blocks invalid Bengali byte sequences while generating. llama.cpp does not, though none showed up
  in the test pages.
- **Handwriting** is weak, as the model card says.

## Licenses

The adapter is for research and non-commercial use only, under its
[own license](https://huggingface.co/ehzawad/granite-docling-v2-500m-bn/blob/main/LICENSE). The base model and the
[GGUF files](https://huggingface.co/MohammadAminDHM/granite-docling-v2-500m-llama.cpp) are under Apache 2.0. No model files are included
in this repository.
