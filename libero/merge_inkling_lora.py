"""Exact BF16 + NVFP4 + MXFP8 LoRA merger for Thinking Machines Inkling-2-Mini."""
import json
import shutil
import time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
FP4_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def dequantize_nvfp4(w_u8: torch.Tensor, scale_fp8: torch.Tensor, amax: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    dev = w_u8.device
    lut = FP4_LUT.to(dev)
    low = (w_u8 & 0x0F).to(torch.long)
    high = ((w_u8 >> 4) & 0x0F).to(torch.long)
    E, N, K_half = w_u8.shape
    vals = torch.empty((E, N, K_half * 2), dtype=torch.float32, device=dev)
    vals[..., 0::2] = lut[low]
    vals[..., 1::2] = lut[high]
    global_scale = (amax.float() / denom.float()).view(E, 1, 1, 1)
    eff_scale = scale_fp8.float().unsqueeze(-1) * global_scale
    return (vals.view(E, N, K_half * 2 // 16, 16) * eff_scale).view(E, N, K_half * 2)


def quantize_nvfp4(w_f32: torch.Tensor, denom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = w_f32.device
    bounds = FP4_BOUNDS.to(dev)
    E, N, K = w_f32.shape
    amax = w_f32.abs().amax(dim=(1, 2)).clamp(min=1e-12)
    global_scale = (amax / denom.float()).view(E, 1, 1)

    blocks = w_f32.view(E, N, K // 16, 16)
    block_amax = blocks.abs().amax(dim=-1)
    scale_f32 = (block_amax / (6.0 * global_scale)).clamp(max=448.0)
    scale_fp8 = scale_f32.to(torch.float8_e4m3fn)

    eff_scale = (scale_fp8.float() * global_scale).clamp(min=1e-30).unsqueeze(-1)
    scaled = blocks / eff_scale
    sign = (scaled < 0).to(torch.uint8) << 3
    idx = torch.bucketize(scaled.abs(), bounds).to(torch.uint8)
    nibbles = (sign | idx).view(E, N, K)
    w_u8 = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)
    return w_u8, scale_fp8, amax.to(torch.float32)


def dequantize_mxfp8(w_fp8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    E, N, K = w_fp8.shape
    scale = torch.exp2(scale_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    return (w_fp8.to(torch.float32).view(E, N, K // 32, 32) * scale).view(E, N, K)


def quantize_mxfp8(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    E, N, K = w_f32.shape
    blocks = w_f32.view(E, N, K // 32, 32)
    block_amax = blocks.abs().amax(dim=-1)
    # UE8M0 exponent such that block_amax / 2^exp <= 448.0
    exp = torch.ceil(torch.log2((block_amax / 448.0).clamp(min=2.0 ** -127))).clamp(-127.0, 127.0)
    scale_u8 = torch.where(block_amax > 0, (exp + 127.0).to(torch.uint8), torch.zeros_like(block_amax, dtype=torch.uint8))
    eff_scale = torch.exp2(scale_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    w_fp8 = torch.where(block_amax.unsqueeze(-1) > 0, (blocks / eff_scale).clamp(-448.0, 448.0), torch.zeros_like(blocks)).to(torch.float8_e4m3fn)
    return w_fp8.view(E, N, K), scale_u8


def merge_inkling2_lora(base_model_dir: str, adapter_dir: str, output_dir: str, device: str = "cuda"):
    t0 = time.time()
    base_path = Path(base_model_dir)
    adap_path = Path(adapter_dir)
    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    for p in base_path.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, out_path / p.name)

    cfg = json.loads((adap_path / "adapter_config.json").read_text())
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    print(f"[merge] r={cfg['r']}, alpha={cfg['lora_alpha']}, scaling={scaling}, device={device}", flush=True)

    adap = {}
    with safe_open(str(adap_path / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
        for k in af.keys():
            adap[k] = af.get_tensor(k)
    print(f"[merge] Loaded {len(adap)} adapter tensors", flush=True)

    base_sf_path = base_path / "model-00001-of-00001.safetensors"
    merged_tensors: dict[str, torch.Tensor] = {}

    with safe_open(str(base_sf_path), framework="pt", device="cpu") as bf:
        base_keys = list(bf.keys())
        base_key_set = set(base_keys)
        lm_head_key = "model.llm.unembed.weight" if "model.llm.unembed.weight" in base_key_set else None
        print(f"[merge] Base tensors={len(base_keys)}, lm_head_key={lm_head_key}", flush=True)

        # Roundtrip self-test: NVFP4 (layer 0) and MXFP8 (layer 20)
        tw = bf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight").to(device)
        ts = bf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_scale").to(device)
        ta = bf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_amax").to(device)
        td = bf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator").to(device)
        dq = dequantize_nvfp4(tw, ts, ta, td)
        rq_w, rq_s, rq_a = quantize_nvfp4(dq, td)
        rt_nv = (dq - dequantize_nvfp4(rq_w, rq_s, rq_a, td)).abs().max().item()
        print(f"[merge] NVFP4 roundtrip max_abs_err={rt_nv:.3e}", flush=True)
        assert rt_nv < 1e-4
        del tw, ts, ta, td, dq, rq_w, rq_s, rq_a

        mw = bf.get_tensor("model.llm.layers.20.mlp.experts.w2_weight").to(device)
        ms = bf.get_tensor("model.llm.layers.20.mlp.experts.w2_weight_scale").to(device)
        mdq = dequantize_mxfp8(mw, ms)
        mrw, mrs = quantize_mxfp8(mdq)
        rt_mx = (mdq - dequantize_mxfp8(mrw, mrs)).abs().max().item()
        print(f"[merge] MXFP8 roundtrip max_abs_err={rt_mx:.3e}", flush=True)
        assert rt_mx < 1e-3
        del mw, ms, mdq, mrw, mrs

        expert_layers = set()
        for k in adap:
            if ".mlp.experts." in k:
                expert_layers.add(int(k.split(".layers.")[1].split(".")[0]))

        merged_attn = 0
        merged_nvfp4 = 0
        merged_mxfp8 = 0
        merged_lm_head = 0

        for k in base_keys:
            if (".mlp.experts.w13_weight" in k or ".mlp.experts.w2_weight" in k) and not k.endswith("_outer_scale_denominator"):
                if int(k.split(".layers.")[1].split(".")[0]) in expert_layers:
                    continue
            t = bf.get_tensor(k)

            if k.startswith("model.llm.layers.") and ".attn." in k and k.endswith(".weight"):
                a_prefix = "language_model." + k[len("model.llm."):-len(".weight")]
                ka, kb = f"{a_prefix}.lora_A.weight", f"{a_prefix}.lora_B.weight"
                if ka in adap and kb in adap:
                    w_gpu = t.to(device=device, dtype=torch.float32)
                    la = adap[ka].to(device=device, dtype=torch.float32)
                    lb = adap[kb].to(device=device, dtype=torch.float32)
                    w_gpu = w_gpu + scaling * (lb @ la)
                    merged_tensors[k] = w_gpu.to(dtype=t.dtype, device="cpu")
                    merged_attn += 1
                    continue

            if lm_head_key and k == lm_head_key:
                ka, kb = "language_model.lm_head.lora_A.weight", "language_model.lm_head.lora_B.weight"
                if ka in adap and kb in adap:
                    w_gpu = t.to(device=device, dtype=torch.float32)
                    la = adap[ka].to(device=device, dtype=torch.float32)
                    lb = adap[kb].to(device=device, dtype=torch.float32)
                    w_gpu = w_gpu + scaling * (lb @ la)
                    merged_tensors[k] = w_gpu.to(dtype=t.dtype, device="cpu")
                    merged_lm_head += 1
                    continue

            merged_tensors[k] = t

        for layer_idx in sorted(expert_layers):
            bp = f"model.llm.layers.{layer_idx}.mlp.experts"
            ap = f"language_model.layers.{layer_idx}.mlp.experts"
            is_nvfp4 = f"{bp}.w13_weight_amax" in base_key_set

            # w13
            if is_nvfp4:
                w13_u8 = bf.get_tensor(f"{bp}.w13_weight").to(device)
                w13_s = bf.get_tensor(f"{bp}.w13_weight_scale").to(device)
                w13_a = bf.get_tensor(f"{bp}.w13_weight_amax").to(device)
                w13_d = bf.get_tensor(f"{bp}.w13_weight_outer_scale_denominator").to(device)
                w13_f = dequantize_nvfp4(w13_u8, w13_s, w13_a, w13_d)
                del w13_u8, w13_s, w13_a
            else:
                w13_fp8 = bf.get_tensor(f"{bp}.w13_weight").to(device)
                w13_s = bf.get_tensor(f"{bp}.w13_weight_scale").to(device)
                w13_f = dequantize_mxfp8(w13_fp8, w13_s)
                del w13_fp8, w13_s

            w1_a = adap[f"{ap}.w1.lora_A.weight"].to(device=device, dtype=torch.float32)
            w1_b = adap[f"{ap}.w1.lora_B.weight"].to(device=device, dtype=torch.float32)
            if w1_a.shape[0] == 1:
                w1_a = w1_a.expand(w1_b.shape[0], -1, -1)
            w13_f[:, 0::2, :] += scaling * torch.bmm(w1_b, w1_a)
            del w1_a, w1_b

            w3_a = adap[f"{ap}.w3.lora_A.weight"].to(device=device, dtype=torch.float32)
            w3_b = adap[f"{ap}.w3.lora_B.weight"].to(device=device, dtype=torch.float32)
            if w3_a.shape[0] == 1:
                w3_a = w3_a.expand(w3_b.shape[0], -1, -1)
            w13_f[:, 1::2, :] += scaling * torch.bmm(w3_b, w3_a)
            del w3_a, w3_b

            if is_nvfp4:
                nw, ns, na = quantize_nvfp4(w13_f, w13_d)
                merged_tensors[f"{bp}.w13_weight"] = nw.cpu()
                merged_tensors[f"{bp}.w13_weight_scale"] = ns.cpu()
                merged_tensors[f"{bp}.w13_weight_amax"] = na.cpu()
                del nw, ns, na, w13_d
            else:
                nw, ns = quantize_mxfp8(w13_f)
                merged_tensors[f"{bp}.w13_weight"] = nw.cpu()
                merged_tensors[f"{bp}.w13_weight_scale"] = ns.cpu()
                del nw, ns
            del w13_f

            # w2
            if is_nvfp4:
                w2_u8 = bf.get_tensor(f"{bp}.w2_weight").to(device)
                w2_s = bf.get_tensor(f"{bp}.w2_weight_scale").to(device)
                w2_a = bf.get_tensor(f"{bp}.w2_weight_amax").to(device)
                w2_d = bf.get_tensor(f"{bp}.w2_weight_outer_scale_denominator").to(device)
                w2_f = dequantize_nvfp4(w2_u8, w2_s, w2_a, w2_d)
                del w2_u8, w2_s, w2_a
            else:
                w2_fp8 = bf.get_tensor(f"{bp}.w2_weight").to(device)
                w2_s = bf.get_tensor(f"{bp}.w2_weight_scale").to(device)
                w2_f = dequantize_mxfp8(w2_fp8, w2_s)
                del w2_fp8, w2_s

            la2 = adap[f"{ap}.w2.lora_A.weight"].to(device=device, dtype=torch.float32)
            lb2 = adap[f"{ap}.w2.lora_B.weight"].to(device=device, dtype=torch.float32)
            if lb2.shape[0] == 1:
                lb2 = lb2.expand(la2.shape[0], -1, -1)
            w2_f += scaling * torch.bmm(lb2, la2)
            del la2, lb2

            if is_nvfp4:
                nw, ns, na = quantize_nvfp4(w2_f, w2_d)
                merged_tensors[f"{bp}.w2_weight"] = nw.cpu()
                merged_tensors[f"{bp}.w2_weight_scale"] = ns.cpu()
                merged_tensors[f"{bp}.w2_weight_amax"] = na.cpu()
                del nw, ns, na, w2_d
                merged_nvfp4 += 1
            else:
                nw, ns = quantize_mxfp8(w2_f)
                merged_tensors[f"{bp}.w2_weight"] = nw.cpu()
                merged_tensors[f"{bp}.w2_weight_scale"] = ns.cpu()
                del nw, ns
                merged_mxfp8 += 1
            del w2_f

    print(
        f"[merge] Merged attn={merged_attn}, nvfp4_moe={merged_nvfp4}, mxfp8_moe={merged_mxfp8}, "
        f"lm_head={merged_lm_head} (total={len(merged_tensors)}) in {time.time()-t0:.1f}s. Saving...",
        flush=True,
    )
    t_save = time.time()
    save_file(merged_tensors, str(out_path / "model-00001-of-00001.safetensors"))
    print(f"[merge] Saved in {time.time()-t_save:.1f}s (total {time.time()-t0:.1f}s)", flush=True)
    return {
        "ok": True,
        "merged_attn": merged_attn,
        "merged_nvfp4": merged_nvfp4,
        "merged_mxfp8": merged_mxfp8,
        "merged_lm_head": merged_lm_head,
        "elapsed_s": round(time.time() - t0, 2),
    }

def merge_inkling2_lora_bf16(base_model_dir: str, adapter_dir: str, output_dir: str, device: str = "cuda"):
    """Exact BF16-expert LoRA merger for Inkling-2-Mini (no NVFP4/MXFP8 re-quantization)."""
    t0 = time.time()
    base_path = Path(base_model_dir)
    adap_path = Path(adapter_dir)
    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    for p in base_path.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("hf_quant_config.json", "model.safetensors.index.json"):
            shutil.copy2(p, out_path / p.name)

    cfg_path = out_path / "config.json"
    model_cfg = json.loads(cfg_path.read_text())
    model_cfg.pop("quantization_config", None)
    cfg_path.write_text(json.dumps(model_cfg, indent=2) + "\n")

    cfg = json.loads((adap_path / "adapter_config.json").read_text())
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    print(f"[merge-bf16] r={cfg['r']}, alpha={cfg['lora_alpha']}, scaling={scaling}, device={device}", flush=True)

    adap = {}
    with safe_open(str(adap_path / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
        for k in af.keys():
            adap[k] = af.get_tensor(k)
    print(f"[merge-bf16] Loaded {len(adap)} adapter tensors", flush=True)

    base_sf_path = base_path / "model-00001-of-00001.safetensors"
    weight_map: dict[str, str] = {}
    total_bytes = 0
    merged_attn = 0
    merged_experts = 0
    merged_lm_head = 0

    with safe_open(str(base_sf_path), framework="pt", device="cpu") as bf:
        base_keys = list(bf.keys())
        base_key_set = set(base_keys)
        lm_head_key = "model.llm.unembed.weight" if "model.llm.unembed.weight" in base_key_set else None

        all_expert_layers = sorted({
            int(k.split(".layers.")[1].split(".")[0])
            for k in base_keys
            if ".mlp.experts.w13_weight" in k and k.endswith("w13_weight")
        })
        layers_per_shard = 4
        layer_groups = [all_expert_layers[i:i + layers_per_shard] for i in range(0, len(all_expert_layers), layers_per_shard)]
        num_shards = 1 + len(layer_groups)

        # Shard 1: all non-expert tensors (with attention + lm_head LoRA merged)
        shard1_name = f"model-00001-of-{num_shards:05d}.safetensors"
        non_expert: dict[str, torch.Tensor] = {}
        for k in base_keys:
            if ".mlp.experts." in k:
                continue
            t = bf.get_tensor(k)
            if k.startswith("model.llm.layers.") and ".attn." in k and k.endswith(".weight"):
                a_prefix = "language_model." + k[len("model.llm."):-len(".weight")]
                ka, kb = f"{a_prefix}.lora_A.weight", f"{a_prefix}.lora_B.weight"
                if ka in adap and kb in adap:
                    w_gpu = t.to(device=device, dtype=torch.float32)
                    la = adap[ka].to(device=device, dtype=torch.float32)
                    lb = adap[kb].to(device=device, dtype=torch.float32)
                    w_gpu = w_gpu + scaling * (lb @ la)
                    t = w_gpu.to(dtype=t.dtype, device="cpu")
                    merged_attn += 1
            elif lm_head_key and k == lm_head_key:
                ka, kb = "language_model.lm_head.lora_A.weight", "language_model.lm_head.lora_B.weight"
                if ka in adap and kb in adap:
                    w_gpu = t.to(device=device, dtype=torch.float32)
                    la = adap[ka].to(device=device, dtype=torch.float32)
                    lb = adap[kb].to(device=device, dtype=torch.float32)
                    w_gpu = w_gpu + scaling * (lb @ la)
                    t = w_gpu.to(dtype=t.dtype, device="cpu")
                    merged_lm_head += 1
            non_expert[k] = t
            weight_map[k] = shard1_name
            total_bytes += t.numel() * t.element_size()
        save_file(non_expert, str(out_path / shard1_name))
        print(f"[merge-bf16] Saved {shard1_name} ({len(non_expert)} tensors)", flush=True)
        del non_expert

        # Shards 2..N: BF16 expert weights (exact dequant + LoRA, no re-quantization)
        for g_idx, group in enumerate(layer_groups, start=2):
            shard_name = f"model-{g_idx:05d}-of-{num_shards:05d}.safetensors"
            shard_tensors: dict[str, torch.Tensor] = {}
            for layer_idx in group:
                bp = f"model.llm.layers.{layer_idx}.mlp.experts"
                ap = f"language_model.layers.{layer_idx}.mlp.experts"
                is_nvfp4 = f"{bp}.w13_weight_amax" in base_key_set

                if is_nvfp4:
                    w13_f = dequantize_nvfp4(
                        bf.get_tensor(f"{bp}.w13_weight").to(device),
                        bf.get_tensor(f"{bp}.w13_weight_scale").to(device),
                        bf.get_tensor(f"{bp}.w13_weight_amax").to(device),
                        bf.get_tensor(f"{bp}.w13_weight_outer_scale_denominator").to(device),
                    )
                else:
                    w13_f = dequantize_mxfp8(
                        bf.get_tensor(f"{bp}.w13_weight").to(device),
                        bf.get_tensor(f"{bp}.w13_weight_scale").to(device),
                    )
                if f"{ap}.w1.lora_A.weight" in adap:
                    w1_a = adap[f"{ap}.w1.lora_A.weight"].to(device=device, dtype=torch.float32)
                    w1_b = adap[f"{ap}.w1.lora_B.weight"].to(device=device, dtype=torch.float32)
                    if w1_a.shape[0] == 1:
                        w1_a = w1_a.expand(w1_b.shape[0], -1, -1)
                    w13_f[:, 0::2, :] += scaling * torch.bmm(w1_b, w1_a)
                    del w1_a, w1_b
                if f"{ap}.w3.lora_A.weight" in adap:
                    w3_a = adap[f"{ap}.w3.lora_A.weight"].to(device=device, dtype=torch.float32)
                    w3_b = adap[f"{ap}.w3.lora_B.weight"].to(device=device, dtype=torch.float32)
                    if w3_a.shape[0] == 1:
                        w3_a = w3_a.expand(w3_b.shape[0], -1, -1)
                    w13_f[:, 1::2, :] += scaling * torch.bmm(w3_b, w3_a)
                    del w3_a, w3_b
                w13_bf16 = w13_f.to(dtype=torch.bfloat16, device="cpu")
                del w13_f
                shard_tensors[f"{bp}.w13_weight"] = w13_bf16
                weight_map[f"{bp}.w13_weight"] = shard_name
                total_bytes += w13_bf16.numel() * w13_bf16.element_size()

                if is_nvfp4:
                    w2_f = dequantize_nvfp4(
                        bf.get_tensor(f"{bp}.w2_weight").to(device),
                        bf.get_tensor(f"{bp}.w2_weight_scale").to(device),
                        bf.get_tensor(f"{bp}.w2_weight_amax").to(device),
                        bf.get_tensor(f"{bp}.w2_weight_outer_scale_denominator").to(device),
                    )
                else:
                    w2_f = dequantize_mxfp8(
                        bf.get_tensor(f"{bp}.w2_weight").to(device),
                        bf.get_tensor(f"{bp}.w2_weight_scale").to(device),
                    )
                if f"{ap}.w2.lora_A.weight" in adap:
                    la2 = adap[f"{ap}.w2.lora_A.weight"].to(device=device, dtype=torch.float32)
                    lb2 = adap[f"{ap}.w2.lora_B.weight"].to(device=device, dtype=torch.float32)
                    if lb2.shape[0] == 1:
                        lb2 = lb2.expand(la2.shape[0], -1, -1)
                    w2_f += scaling * torch.bmm(lb2, la2)
                    del la2, lb2
                    merged_experts += 1
                w2_bf16 = w2_f.to(dtype=torch.bfloat16, device="cpu")
                del w2_f
                shard_tensors[f"{bp}.w2_weight"] = w2_bf16
                weight_map[f"{bp}.w2_weight"] = shard_name
                total_bytes += w2_bf16.numel() * w2_bf16.element_size()

            save_file(shard_tensors, str(out_path / shard_name))
            print(f"[merge-bf16] Saved {shard_name} (layers {group})", flush=True)
            del shard_tensors

    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_path / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")
    elapsed = round(time.time() - t0, 2)
    print(
        f"[merge-bf16] Done: attn={merged_attn}, experts={merged_experts}, lm_head={merged_lm_head}, "
        f"shards={num_shards}, total_gb={total_bytes/1e9:.2f} in {elapsed}s",
        flush=True,
    )
    return {
        "ok": True,
        "merged_attn": merged_attn,
        "merged_experts": merged_experts,
        "merged_lm_head": merged_lm_head,
        "num_shards": num_shards,
        "total_gb": round(total_bytes / 1e9, 2),
        "elapsed_s": elapsed,
    }
