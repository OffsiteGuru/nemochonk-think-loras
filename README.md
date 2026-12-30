# NemoChonk Thinking LoRAs (`:none` & `:minimal`) for Halogen `0.27.0+`

Per-request LoRA adapters (`9.0 MiB` FP32 total) that improve no-think (`:none`) and concise-think (`:minimal`) quality on **`Quat3rnion/nemochonk`** (NemoChonk Nano 95B-A7B Preview) running on **[Halogen](https://github.com/peonist-ai/halogen-flash-server) `0.27.0+`** and **[`peonist-ai/textiles`](https://github.com/peonist-ai/textiles)** — with **0-ULP bit-identical parity and 0.0 t/s overhead** on the base `Quat3rnion/nemochonk` endpoint.

---

## What's Included

| Adapter Model ID | Adapter Slot | Behavior |
|---|---|---|
| `Quat3rnion/nemochonk` | `0` (base) | **100% untouched** (0-ULP bit-identical, 0.0 t/s overhead) |
| `Quat3rnion/nemochonk:none` | `1` (`none`) | Hard `[THINK][/THINK]` cutoff + distilled `R=32` L68–L71 & `R=64` readout LoRA for stronger direct answers (zero thinking tokens) |
| `Quat3rnion/nemochonk:minimal` | `2` (`minimal`) | Soft no-think/concise-think mode + distilled `R=32` L68–L71 & `R=64` readout LoRA |

### Architecture Highlights
- **Tiny footprint:** `think_loras.safetensors` is **`9.0 MiB`** (`9,437,696` bytes, 256B-aligned FP32, transposed `B` for coalesced 256-lane reads).
- **Zero edits to existing compute kernels:** Adds 5 tiny flag-extraction helpers (`qt_ad_flags_*`) and 14 small in-place LoRA kernels (`qt_tl_res_*`, `qt_tl_ro_*`) wired only at the last 4 residual sites (`layers.68..71`) plus final readout across all 13 prefill/decode/verify/seam paths.
- **Compatible with both stock and `--dflash` W4-N16K16 packages** from `peonist-ai/textiles` `main` (tested on `9aec117` + W4-N16K16 + Q1K target LM head + adaptive DFlash2).
- **Native Halogen `0.27.0+` integration:** Uses `x-adapters: ["none", "minimal"]` and Halogen `0.27.0`'s native per-adapter memory & disk KV prefix caches (no BOS hacks, zero cross-lane interference under concurrency).

---

## Quick Start

### Prerequisites
- An installed `peonist-ai/textiles` `Quat3rnion/nemochonk` package (stock or `--dflash`, `main` >= `70b33ae` with native `reasoning_effort=none`)
- **Halogen `0.27.0+`** (`ghcr.io/peonist-ai/halogen-flash-server:0.27.0`)
- Python 3.10+ (standard library only — zero pip dependencies)

### 1. Patch your installed NemoChonk package

```bash
git clone https://github.com/OffsiteGuru/nemochonk-think-loras.git
cd nemochonk-think-loras

# Downloads think_loras.safetensors from Releases, verifies SHA-256, backs up originals, and patches:
python3 apply_think_loras.py --pkg /path/to/your/nemochonk-package --download
```

*(Or download `think_loras.safetensors` manually from [Releases](https://github.com/OffsiteGuru/nemochonk-think-loras/releases) and pass `--think-loras ./think_loras.safetensors`.)*

### 2. Restart Halogen `0.27.0+`

Halogen automatically discovers `x-adapters: ["none", "minimal"]` from `model.json` and exposes:
- `Quat3rnion/nemochonk`
- `Quat3rnion/nemochonk:none`
- `Quat3rnion/nemochonk:minimal`

### 3. Verify live activation & concurrent isolation

```bash
python3 verify_adapters.py --url http://127.0.0.1:8731
```

This checks `/v1/models`, confirms `:none` emits 0 thinking tokens and diverges from stock `base(reasoning_effort=none)` (proving GPU kernel activation), and runs a `C=2` concurrent `base` + `:none` test to verify exact solo parity (`base_exact=True`, `none_exact=True`).

### Revert cleanly to stock anytime

```bash
python3 apply_think_loras.py --pkg /path/to/your/nemochonk-package --revert
```

---

## Dynamic Auto-Routing (Optional)

Want a single `Quat3rnion/nemochonk:auto` model that automatically routes simple chat/JSON/tool prompts to `:none` / `:minimal` and harder reasoning/coding prompts to base `low` / `high` (~2–3 ms on CPU, 0 GPU VRAM)?

Pair these LoRAs with **[OffsiteGuru/nemochonk-thinking-router](https://github.com/OffsiteGuru/nemochonk-thinking-router)** — it auto-discovers `:none` and `:minimal` from Halogen `0.27.0`'s `/v1/models` with zero configuration!

---

## Measured Results (Strix Halo / gfx1151, Halogen `0.27.0`, W4-N16K16 + DFlash2)

### 60-Prompt Quality & Speed Eval (`T=0`, `casual` 15 / `code` 10 / `json` 10 / `math` 10 / `tools` 15)

| Variant | Overall Acc | Casual | Code | JSON | Math | Tools | Total Tokens | Wall Time | Think Skip% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`low`) | 60 / 60 (100.0%) | 15/15 | 10/10 | 10/10 | 10/10 | 15/15 | 7,285 | 43.47 s | 0.0% |
| `base` (`none` hard cutoff) | 54 / 60 (90.0%) | 14/15 | 10/10 | 10/10 | 10/10 | 10/15 | 2,938 | 22.60 s | 100.0% |
| **`:none` LoRA** | **59 / 60 (98.3%)** | **15/15** | **10/10** | **10/10** | 9/10 | **15/15** | **2,270** | **19.47 s** | **100.0%** |
| `base` (`minimal`) | 51 / 60 (85.0%) | 14/15 | 10/10 | 10/10 | 10/10 | 7/15 | 4,507 | 30.11 s | 61.7% |
| **`:minimal` LoRA** | **54 / 60 (90.0%)** | 14/15 | 9/10 | **10/10** | **10/10** | **11/15** | 4,986 | 37.57 s | 60.0% |

- **`:none` LoRA highlight:** `+8.3%` overall accuracy and **`+5/15` on tool calling** (`15/15` vs `10/15`) over stock `none`, using **22.7% fewer tokens** than stock `none` and **68.8% fewer tokens / 2.23× faster wall time** than `low`.
- **Scope note:** `:none` and `:minimal` were distilled on short/medium prompts (1–2 tools). For large agentic prompts (e.g., 25K+ tokens with 40+ MCP tools), keep Turn 1 on base `low`/`high` and use `:none` for short/direct/auxiliary calls (handled automatically by `nemochonk-thinking-router`).

### Runtime Overhead & Concurrency (W4-N16K16 + DFlash2, Halogen `0.27.0`)

| Check | Result |
|---|---|
| Base (`adapter=0`) greedy parity vs stock | **0-ULP bit-identical** (`0.0 t/s` overhead, ~3 ns early-exit guard) |
| Matched-batch `C=2` isolation (`base` + `:none`) | **Exact solo parity** (`mixed_base == pure_base`, `mixed_none == pure_none`) |
| Single-stream DFlash2 code decode (200 tok, `base` / `:none`) | **`140.0 t/s`** / **`132.9 t/s`** wall (~5% overhead) |
| Live GPU memory (W4-N16K16 + DFlash2 + LoRAs) | **`59.5 GiB`** total (`+9.0 MiB` for both LoRAs) |
| Auxiliary short-call latency (`:none`, title / memory JSON) | **`200 ms`** / **`386 ms`** (`0` think chars) |
| 100-prompt disjoint held-out eval (with `:auto` router vs fixed `low`, `C=4`) | **95% vs 96% acc**, **15/15 vs 12/15 tools**, **-37.3% non-deep tokens**, **-17.5% wall time** |
| GPU faults (`dmesg`) | **0** |

---

## Checksums (`v1.0.0`)

```text
f78f67aceb2c2b89ca1bc88e62e6b5b4333b4c2196f883e0a4b87587b62f0fca  think_loras.safetensors
```

---

## License

- **Code & scripts** (`apply_think_loras.py`, `verify_adapters.py`, docs): **MIT** — see [LICENSE](LICENSE).
- **Adapter weights** (`think_loras.safetensors` release asset): Distilled from `mistralai/NemoChonk-Nano-95B-A7B-Preview` and subject to the **Mistral 5 Ecosystem Open-Weight License**.
