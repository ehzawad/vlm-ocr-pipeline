"""Convert the PEFT LoRA adapter to a llama.cpp LoRA file (GGUF, F16). No PyTorch needed.

usage: convert_adapter.py ADAPTER_DIR BASE_TEXT_MODEL.gguf OUT.gguf
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter
from safetensors.numpy import load_file

NAMES = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}
KEY = re.compile(r"\.layers\.(\d+)\.self_attn\.([qkvo]_proj)\.lora_A\.weight$")


def permute(b, heads):
    """llama.cpp stores the rows of Q and K in another order than Transformers; the B factor carries those rows."""
    return b.reshape(heads, 2, b.shape[0] // heads // 2, b.shape[1]).swapaxes(1, 2).reshape(b.shape)


def convert(adapter_dir, base_model, out):
    config = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    if config["peft_type"] != "LORA" or config.get("use_dora") or config.get("use_rslora"):
        raise SystemExit("only plain LoRA adapters are supported")
    base = GGUFReader(base_model)
    arch = base.fields["general.architecture"].contents()
    heads = {"attn_q": base.fields[f"{arch}.attention.head_count"].contents(),
             "attn_k": base.fields[f"{arch}.attention.head_count_kv"].contents()}
    shapes = {t.name: tuple(int(n) for n in t.shape) for t in base.tensors}      # (columns, rows)
    lora = load_file(Path(adapter_dir) / "adapter_model.safetensors")

    writer = GGUFWriter(out, arch)
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(config["lora_alpha"]))
    pairs = 0
    for key in sorted(k for k in lora if ".lora_A." in k):
        match = KEY.search(key)
        if not match:
            raise SystemExit(f"unexpected adapter layer: {key}")
        kind = NAMES[match[2]]
        name = f"blk.{match[1]}.{kind}.weight"
        a, b = lora[key], lora[key.replace(".lora_A.", ".lora_B.")]
        if shapes.get(name) != (a.shape[1], b.shape[0]):
            raise SystemExit(f"{name} does not fit the base model")
        if kind in heads:
            b = permute(b, heads[kind])
        writer.add_tensor(name + ".lora_a", a.astype(np.float16))
        writer.add_tensor(name + ".lora_b", b.astype(np.float16))
        pairs += 1
    if 2 * pairs != len(lora):
        raise SystemExit(f"converted {2 * pairs} of {len(lora)} adapter tensors")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{out}: {pairs} layers")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    convert(*sys.argv[1:])
