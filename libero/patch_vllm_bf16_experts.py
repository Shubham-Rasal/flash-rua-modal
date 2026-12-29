"""Patch vLLM Inkling2 NVIDIA model/MoE to support unquantized BF16 expert weights."""
import importlib.util
from pathlib import Path

MODEL_REPLACEMENTS = [
    (
        '        expert_format: QuantFormat = (\n'
        '            "mxfp8"\n'
        '            if quant_config is not None and quant_config.is_mxfp8_layer(layer_id)\n'
        '            else "nvfp4"\n'
        '        )',
        '        expert_format: QuantFormat = (\n'
        '            "bf16"\n'
        '            if quant_config is None\n'
        '            else ("mxfp8" if quant_config.is_mxfp8_layer(layer_id) else "nvfp4")\n'
        '        )',
    ),
]

MOE_REPLACEMENTS = [
    (
        "from .ops.moe_sm90 import HummingExperts, select_experts",
        "from .ops.grouped_gemm import grouped_gemm\n"
        "from .ops.moe_sm90 import HummingExperts, select_experts, swiglu",
    ),
    (
        'QuantFormat = Literal["nvfp4", "mxfp8"]',
        'QuantFormat = Literal["nvfp4", "mxfp8", "bf16"]',
    ),
    (
        '        self.nvfp4 = quant_format == "nvfp4"\n'
        '        hidden, inter = config.hidden_size, config.intermediate_size\n'
        '        self.hidden_size, self.intermediate_size = hidden, inter\n'
        '\n'
        '        pack, group = (2, 16) if self.nvfp4 else (1, 32)\n'
        '        weight_dtype = torch.uint8 if self.nvfp4 else torch.float8_e4m3fn\n'
        '        scale_dtype = torch.float8_e4m3fn if self.nvfp4 else torch.uint8\n'
        '        self.shapes = ((2 * inter, hidden), (hidden, inter))\n'
        '        for name, (n, k) in zip(("w13", "w2"), self.shapes):\n'
        '            # Rows are shuffled and block scales swizzled (``block_scales``).\n'
        '            self._register(\n'
        '                f"{name}_weight",\n'
        '                (n, k // pack),\n'
        '                weight_dtype,\n'
        '                loader=self._load_weight,\n'
        '            )\n'
        '            self._register(\n'
        '                f"{name}_weight_scale",\n'
        '                (n, k // group),\n'
        '                scale_dtype,\n'
        '                loader=self._load_block_scales,\n'
        '            )\n'
        '            if self.nvfp4:\n'
        '                self._register(f"{name}_weight_amax", (), torch.float32)\n'
        '                self._register(\n'
        '                    f"{name}_weight_outer_scale_denominator",\n'
        '                    (1,),\n'
        '                    torch.float32,\n'
        '                    per_expert=False,\n'
        '                )',
        '        self.bf16 = quant_format == "bf16"\n'
        '        self.nvfp4 = quant_format == "nvfp4"\n'
        '        hidden, inter = config.hidden_size, config.intermediate_size\n'
        '        self.hidden_size, self.intermediate_size = hidden, inter\n'
        '\n'
        '        self.shapes = ((2 * inter, hidden), (hidden, inter))\n'
        '        if self.bf16:\n'
        '            for name, (n, k) in zip(("w13", "w2"), self.shapes):\n'
        '                self._register(\n'
        '                    f"{name}_weight",\n'
        '                    (n, k),\n'
        '                    torch.bfloat16,\n'
        '                    loader=self._load_expert_shard,\n'
        '                )\n'
        '        else:\n'
        '            pack, group = (2, 16) if self.nvfp4 else (1, 32)\n'
        '            weight_dtype = torch.uint8 if self.nvfp4 else torch.float8_e4m3fn\n'
        '            scale_dtype = torch.float8_e4m3fn if self.nvfp4 else torch.uint8\n'
        '            for name, (n, k) in zip(("w13", "w2"), self.shapes):\n'
        '                # Rows are shuffled and block scales swizzled (``block_scales``).\n'
        '                self._register(\n'
        '                    f"{name}_weight",\n'
        '                    (n, k // pack),\n'
        '                    weight_dtype,\n'
        '                    loader=self._load_weight,\n'
        '                )\n'
        '                self._register(\n'
        '                    f"{name}_weight_scale",\n'
        '                    (n, k // group),\n'
        '                    scale_dtype,\n'
        '                    loader=self._load_block_scales,\n'
        '                )\n'
        '                if self.nvfp4:\n'
        '                    self._register(f"{name}_weight_amax", (), torch.float32)\n'
        '                    self._register(\n'
        '                        f"{name}_weight_outer_scale_denominator",\n'
        '                        (1,),\n'
        '                        torch.float32,\n'
        '                        per_expert=False,\n'
        '                    )',
    ),
    (
        "        self.sm100 = use_sm100_kernels()\n"
        "        self.sm120 = current_platform.is_device_capability_family(120)",
        "        self.sm100 = False if self.bf16 else use_sm100_kernels()\n"
        "        self.sm120 = False if self.bf16 else current_platform.is_device_capability_family(120)",
    ),
    (
        "        if self.sm100 or (self.sm120 and not self.humming_nvfp4):\n"
        "            return",
        "        if self.bf16 or self.sm100 or (self.sm120 and not self.humming_nvfp4):\n"
        "            return",
    ),
    (
        "        topk = self.topk\n"
        "        if self.sm100 or self.sm120:",
        "        topk = self.topk\n"
        "        if self.bf16:\n"
        "            ids, gammas, _ = routing\n"
        "            E = self.num_experts\n"
        "            ids_flat = ids.reshape(-1)\n"
        "            num_rows = ids_flat.numel()\n"
        "            valid = ids_flat >= 0\n"
        "            ids_key = torch.where(valid, ids_flat, E).to(torch.int64)\n"
        "            perm = torch.argsort(ids_key, stable=False).to(torch.int32)\n"
        "            perm_i64 = perm.to(torch.int64)\n"
        "            counts = torch.zeros(E + 1, dtype=torch.int32, device=x.device)\n"
        "            counts.scatter_add_(0, ids_key, torch.ones(num_rows, dtype=torch.int32, device=x.device))\n"
        "            offsets = torch.zeros(E + 1, dtype=torch.int32, device=x.device)\n"
        "            torch.cumsum(counts[:E], dim=0, out=offsets[1:])\n"
        "            gate_up = grouped_gemm(x, self.w13_weight, perm, offsets, num_rows, topk, gather=True)\n"
        "            gammas_sorted = gammas.index_select(0, perm_i64)\n"
        "            valid_sorted = torch.where(valid.index_select(0, perm_i64), perm, -1)\n"
        "            activated = swiglu(gate_up, gammas_sorted, valid_sorted, self.gate_cap, self.up_cap)\n"
        "            del gate_up\n"
        "            down = grouped_gemm(activated, self.w2_weight, perm, offsets, num_rows, topk, gather=False)\n"
        "            del activated\n"
        "            inv_perm = torch.empty(num_rows, dtype=torch.int32, device=x.device)\n"
        "            inv_perm.scatter_(0, perm_i64, torch.arange(num_rows, dtype=torch.int32, device=x.device))\n"
        "            src2dst = torch.where(valid, inv_perm, -1)\n"
        "        elif self.sm100 or self.sm120:",
    ),
]

def patch_file(path: Path, replacements: list[tuple[str, str]]) -> None:
    src = path.read_text()
    for old, new in replacements:
        if new in src:
            print(f"[patch] Already applied in {path.name}")
            continue
        assert old in src, f"Pattern not found in {path}:\n{old}"
        assert src.count(old) == 1, f"Pattern matched multiple times in {path}:\n{old}"
        src = src.replace(old, new, 1)
    path.write_text(src)
    print(f"[patch] Patched {path}")

def main() -> None:
    spec = importlib.util.find_spec("vllm")
    assert spec and spec.submodule_search_locations, "vllm not found"
    base = Path(spec.submodule_search_locations[0]) / "models" / "inkling2" / "nvidia"
    patch_file(base / "model.py", MODEL_REPLACEMENTS)
    patch_file(base / "moe.py", MOE_REPLACEMENTS)

if __name__ == "__main__":
    main()
