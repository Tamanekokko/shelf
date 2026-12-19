#!/usr/bin/env python3
"""Merge AtomicChat Muse-Glimmer-1.5-30B-Uncensored rank-1 GGUF LoRA into BF16 safetensors."""
import argparse, json, os, shutil, struct
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file, save_file

def load_gguf_lora_f32(path: str):
    tensors = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "Not a GGUF file"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        def read_str():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8")
        def read_val(t):
            fmts = {4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if t == 8: return read_str()
            if t in fmts: return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [read_val(et) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF type {t}")
        kv = {}
        for _ in range(n_kv):
            k = read_str()
            kv[k] = read_val(struct.unpack("<I", f.read(4))[0])
        meta = []
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            assert gt == 0, f"Expected F32 (0), got {gt} for {name}"
            meta.append((name, dims, off))
        align = int(kv.get("general.alignment", 32))
        data_start = ((f.tell() + align - 1) // align) * align
        for name, dims, off in meta:
            f.seek(data_start + off)
            n_elem = int(np.prod(dims))
            arr = np.frombuffer(f.read(4 * n_elem), dtype=np.float32).copy()
            tensors[name] = torch.from_numpy(arr)
    alpha = float(kv.get("adapter.lora_alpha", 1.0))
    return tensors, alpha

def gguf_to_hf_key(base_name: str) -> str:
    if base_name == "token_embd.weight":
        return "model.language_model.embed_tokens.weight"
    parts = base_name.split(".")
    assert parts[0] == "blk", f"Unexpected key: {base_name}"
    idx = int(parts[1])
    if parts[2] == "attn_output":
        return f"model.language_model.layers.{idx}.self_attn.o_proj.weight"
    if parts[2] == "ffn_down":
        return f"model.language_model.layers.{idx}.mlp.down_proj.weight"
    raise ValueError(f"Unknown GGUF target: {base_name}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="BF16 meta-models/Muse-Glimmer-1.5-30B directory")
    ap.add_argument("--lora-gguf", required=True, help="AtomicChat Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf")
    ap.add_argument("--out-dir", required=True, help="Output merged BF16 directory")
    ap.add_argument("--scale", type=float, default=1.0, help="LoRA scale (default 1.0)")
    args = ap.parse_args()

    src, dst = Path(args.model_dir), Path(args.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    lora_t, alpha = load_gguf_lora_f32(args.lora_gguf)
    scale = args.scale * alpha
    pairs = {}
    for k in lora_t:
        if k.endswith(".lora_a"):
            base = k[:-7]
            pairs[gguf_to_hf_key(base)] = (lora_t[k], lora_t[base + ".lora_b"], base == "token_embd.weight")
    print(f"Loaded {len(pairs)} rank-1 LoRA sites (alpha={alpha}, scale={scale})")

    idx_path = src / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    merged_count = 0
    for shard in shards:
        keys_in_shard = [k for k, v in wm.items() if v == shard]
        targets = [k for k in keys_in_shard if k in pairs]
        if not targets:
            os.symlink(os.path.abspath(src / shard), dst / shard) if not (dst / shard).exists() else None
            continue
        sd = load_file(str(src / shard))
        for k in targets:
            a, b, is_emb = pairs[k]
            w = sd[k].float()
            delta = torch.outer(a, b) if is_emb else torch.outer(b, a)
            assert delta.shape == w.shape, f"Shape mismatch on {k}: {delta.shape} vs {w.shape}"
            sd[k] = (w + scale * delta).to(sd[k].dtype)
            merged_count += 1
        save_file(sd, str(dst / shard))
        print(f"Merged {len(targets)} tensors into {shard}")

    for p in src.iterdir():
        if p.suffix == ".safetensors": continue
        out_p = dst / p.name
        if p.is_file() and not out_p.exists():
            shutil.copy2(p, out_p)
    assert merged_count == len(pairs), f"Only merged {merged_count}/{len(pairs)} targets"
    print(f"Done: merged all {merged_count} sites into {dst}")

if __name__ == "__main__":
    main()
