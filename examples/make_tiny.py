"""Write a tiny GGUF file with random weights, to try the commands without a real model."""

import random
import struct
import sys


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def pair(key, value):
    if isinstance(value, str):
        return text(key) + struct.pack("<I", 8) + text(value)
    if isinstance(value, list):
        return text(key) + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(text, value))
    return text(key) + struct.pack("<II", 4, value)


def build(metadata, tensors, align=32):
    """tensors: list of (name, shape, type number, bytes)"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    head += b"".join(pair(k, v) for k, v in metadata.items())
    body = b""
    for name, shape, kind, data in tensors:
        body += bytes(-len(body) % align)
        head += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, len(body))
        body += data
    return head + bytes(-len(head) % align) + body


def tiny():
    rng = random.Random(1)
    meta = {"general.architecture": "llama", "general.name": "Tiny demo", "general.license": "mit",
            "general.quantization_version": 2, "llama.block_count": 2, "llama.context_length": 2048,
            "llama.embedding_length": 256, "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2,
            "tokenizer.ggml.tokens": [f"t{i}" for i in range(512)]}
    tensors = [("token_embd.weight", (256, 512), 8, rng.randbytes(512 * 256 // 32 * 34))]
    for i in range(2):
        tensors += [(f"blk.{i}.attn_q.weight", (256, 256), 12, rng.randbytes(256 * 144)),
                    (f"blk.{i}.attn_norm.weight", (256,), 0, rng.randbytes(1024))]
    return build(meta, tensors)


if __name__ == "__main__":
    with open(sys.argv[1], "wb") as file:
        file.write(tiny())
