<p align="center"><img src="assets/logo.svg" width="88" alt="Ggufscope logo"></p>
<h1 align="center">Ggufscope</h1>
<p align="center"><b>Looks inside GGUF model files without downloading them</b></p>
<p align="center">
  <a href="https://github.com/PRATKIG/ggufscope/actions/workflows/tests.yml"><img src="https://github.com/PRATKIG/ggufscope/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
</p>

**Ggufscope is a free, open-source inspector for GGUF model files.** It shows what is inside: the architecture, the quantization, the real bits per weight and the space the model needs. It works on files on your disk and on links, where it fetches only the first few megabytes.

## Quick answers

| Question | Answer |
|---|---|
| **What is Ggufscope?** | A free command-line tool and library that looks inside GGUF model files without downloading them |
| **Who is it for?** | People who run local models with llama.cpp or Ollama |
| **What do I give it?** | A `.gguf` file or a link to one |
| **What do I get?** | A summary, a check for damage, the full metadata, or a comparison of two files |
| **What does it need?** | Python 3.10 or newer, nothing else |
| **Does it cost anything?** | No. It is open source under the MIT license |

**Jump to:** [Why it exists](#why-it-exists) · [Install](#install) · [Examples](#examples) · [How it works](#how-it-works) · [Limits](#limits) · [FAQ](#faq)

## Why it exists

A GGUF file name such as `Q4_K_M` tells only part of the story. The file mixes several precisions, the context length is hidden inside, and a download that broke off can look normal until you load it.

All of this is in the first part of the file. Ggufscope reads just that, so you can judge a model of many gigabytes before downloading it.

## Install

```bash
pip install git+https://github.com/PRATKIG/ggufscope
```

It needs Python 3.10 or newer and has no dependencies.

## Examples

The files used here are in the [`examples`](examples) folder.

### Look at a model online

Llama 3.2 1B on Hugging Face, checked on 27 December 2026.

```text
$ ggufscope show https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf
Llama 3.2 1B Instruct

  architecture  llama
  weights       1,235,814,432
  file          770.3 MiB, 5.18 bits per weight
  layers        16
  context       131,072
  license       llama3.2
  memory        about 898.3 MiB with 4,096 tokens of context

  Q4_K        96 tensors     830,472,192 weights    445.5 MiB
  Q6_K        17 tensors     405,274,624 weights    317.1 MiB
  F32         34 tensors          67,616 weights    264.1 KiB

Read 8.0 MiB of 770.3 MiB over the network
```

### Look at a local file

`examples/make_tiny.py` writes a small valid GGUF file to play with.

```console
$ python3 examples/make_tiny.py tiny.gguf
```

```console
$ ggufscope show tiny.gguf
Tiny demo

  architecture  llama
  weights       262,656
  file          216.6 KiB, 6.55 bits per weight
  layers        2
  context       2,048
  license       mit
  memory        about 4.2 MiB with 4,096 tokens of context

  Q8_0         1 tensors         131,072 weights    136.0 KiB
  Q4_K         2 tensors         131,072 weights     72.0 KiB
  F32          2 tensors             512 weights      2.0 KiB
```

### Check a download

Here the end of the file is missing.

```console
$ head -c 200000 tiny.gguf > broken.gguf
```

```console
$ ggufscope check broken.gguf
the file is cut off: 200,000 bytes, but the tensors need 221,792
```

### Read it from Python

```python
from ggufscope import read

model = read("tiny.gguf")
print(model.arch("context_length"), round(model.bits, 2))
print([(t.name, t.type, t.shape) for t in model.tensors][:2])
```

Prints:

```text
2048 6.55
[('token_embd.weight', 'Q8_0', (256, 512)), ('blk.0.attn_q.weight', 'Q4_K', (256, 256))]
```

## How it works

- A GGUF file starts with its metadata and a list of all tensors. The weights come after that.
- For links, it asks the server for the first part only and gets more if the list is longer.
- Bits per weight = size of all tensors / number of weights, so it shows the real mix and not the label.
- The estimate of the space you need adds the cache for a context length.
- The check compares where each tensor should end with the real size of the file.

## Limits

- It checks the structure, not the weights. Use a checksum to be sure a file is unchanged.
- For links the server has to support partial downloads, as Hugging Face does.
- The space a model really needs also depends on the settings of the program that runs it.

## FAQ

### What is a GGUF file?

A single file with a language model and the information needed to run it. llama.cpp and Ollama use it.

### What does Q4_K_M mean?

Most weights are stored in about 4 bits, and some in more. In the example above the real average is 5.18 bits.

### Which quantization should I choose?

The largest one that fits your computer together with the context you need.

### How can it read a file without downloading it?

Web servers can send a part of a file. The description is at the start, so a few megabytes are enough.

### How much space will my model need?

About the file size plus the cache for the context. `ggufscope show` adds both up.

### How do I find a broken download?

`ggufscope check model.gguf` tells you if the file is shorter than its own table of contents says.

## Related work

[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) defines the format and has its own Python reader. The tensor list and sizes from Ggufscope match that reader on the example file.

## More free tools

- [Servewright](https://github.com/PRATKIG/servewright) tells you which model fits your GPU and writes the server setup
- [Pacebench](https://github.com/PRATKIG/pacebench) measures how fast a language model server is under load
- [Lorasmith](https://github.com/PRATKIG/lorasmith) fine-tunes language models with LoRA and QLoRA

Found a bug or missing something? [Open an issue](https://github.com/PRATKIG/ggufscope/issues).

## About the author

Hi, I'm Prateek. I founded [SettleBuddy](https://settlebuddy.io), one AI app for your whole move to a new country. It covers visas, housing, learning the language and settling in.

Made by **Prateek Singh** ([Instagram](https://www.instagram.com/yours_trulyprateek/)), founder of **SettleBuddy** ([settlebuddy.io](https://settlebuddy.io))
