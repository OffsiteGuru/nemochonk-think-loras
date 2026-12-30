#!/usr/bin/env python3
"""Standalone `:none` + `:minimal` thinking-LoRA patcher for stock `peonist-ai/textiles` NemoChonk.

Applies directly onto stock or `--dflash` `peonist-ai/textiles` `Quat3rnion/nemochonk` packages
(including W4-N16K16, Q1K LM head, kernel-kit, and native `reasoning_effort=none`) with ZERO
edits to any existing compute kernel:
  - adapter 0: base (`Quat3rnion/nemochonk`)              -> 0-ULP identical, 0.0 t/s overhead
  - adapter 1: `none` (`Quat3rnion/nemochonk:none`)       -> R=32 L68..L71 + R=64 readout (slot 0)
  - adapter 2: `minimal` (`Quat3rnion/nemochonk:minimal`) -> R=32 L68..L71 + R=64 readout (slot 1)

Requires Halogen >= 0.27.0 (native `x-adapters` support and per-adapter prefix cache keying).

Usage:
  # Auto-download weights from GitHub Releases, verify SHA-256, and patch package in place:
  python3 apply_think_loras.py --pkg /path/to/nemochonk --download

  # Or use a locally downloaded think_loras.safetensors:
  python3 apply_think_loras.py --pkg /path/to/nemochonk --think-loras ./think_loras.safetensors

  # Cleanly revert a patched package back to stock:
  python3 apply_think_loras.py --pkg /path/to/nemochonk --revert
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

RELEASE_URL = "https://github.com/OffsiteGuru/nemochonk-think-loras/releases/download/v1.0.0/think_loras.safetensors"
EXPECTED_SHA256 = "f78f67aceb2c2b89ca1bc88e62e6b5b4333b4c2196f883e0a4b87587b62f0fca"

BACKUP_FILES = (
    "model.json",
    "llm_config.json",
    "program/control.loom",
    "program/llm.loom",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_weights(pkg_dir: Path, src: Path | None, download: bool, skip_sha: bool) -> Path:
    dst = pkg_dir / "parameter/think_loras.safetensors"
    dst.parent.mkdir(parents=True, exist_ok=True)

    if download:
        if dst.is_file() and (skip_sha or file_sha256(dst) == EXPECTED_SHA256):
            print(f"Using existing verified {dst}")
            return dst
        print(f"Downloading {RELEASE_URL} -> {dst} ...")
        tmp = dst.with_suffix(".safetensors.part")
        urllib.request.urlretrieve(RELEASE_URL, tmp)
        tmp.rename(dst)
    elif src is not None:
        src_r = src.resolve()
        dst_r = dst.resolve()
        if src_r != dst_r:
            shutil.copy2(src_r, dst_r)
            print(f"Copied {src_r} -> {dst}")

    if not dst.is_file():
        raise FileNotFoundError(
            f"Missing {dst}. Pass --download or --think-loras /path/to/think_loras.safetensors"
        )

    if not skip_sha:
        got = file_sha256(dst)
        if got != EXPECTED_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for {dst}:\n  got:      {got}\n  expected: {EXPECTED_SHA256}\n"
                "(Pass --skip-sha if intentionally testing custom-trained weights.)"
            )
        print(f"SHA-256 verified: {got}")
    return dst


def backup_originals(pkg_dir: Path) -> None:
    for rel in BACKUP_FILES:
        src = pkg_dir / rel
        bak = pkg_dir / f"{rel}.pre-think-loras.bak"
        if src.is_file() and not bak.exists():
            shutil.copy2(src, bak)


def revert_package(pkg_dir: Path) -> None:
    restored = 0
    for rel in BACKUP_FILES:
        dst = pkg_dir / rel
        bak = pkg_dir / f"{rel}.pre-think-loras.bak"
        if bak.is_file():
            shutil.move(str(bak), str(dst))
            restored += 1
            print(f"Restored {dst}")
    tl = pkg_dir / "parameter/think_loras.safetensors"
    if tl.is_file():
        tl.unlink()
        print(f"Removed {tl}")
    if restored == 0:
        print("No `.pre-think-loras.bak` backup files found; nothing to revert.")
    else:
        print(f"Reverted {restored} files cleanly back to stock.")


def inspect_think_loras(path: Path) -> Dict[str, int]:
    """Read tensor byte sizes from 256B-aligned `parameter/think_loras.safetensors`."""
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    needed = ("think_lora.res.a", "think_lora.res.bt", "think_lora.ro.a", "think_lora.ro.bt")
    sizes: Dict[str, int] = {}
    for k in needed:
        assert k in hdr, f"Missing {k} in {path}"
        s, e = hdr[k]["data_offsets"]
        sizes[k] = int(e - s)
    return sizes


def _gen_flag_kernel_direct(name: str, rows: int) -> str:
    return f"""kernel.def export("{name}") @{name}() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%meta: buffer, %out: buffer) {{
  %o0 = index.constant 0 : offset
  %o16 = index.constant 16 : offset
  %i0 = index.constant 0 : index
  %i1 = index.constant 1 : index
  %iN = index.constant {rows} : index
  %z32 = scalar.constant 0 : i32
  %c16_32 = scalar.constant 16 : i32
  %cN_32 = scalar.constant {rows} : i32
  %cmask = scalar.constant 983040 : i32
  %ov = buffer.view %out[%o0] : buffer -> view<{rows}xi32>
  scf.for %z = [%i0 to %iN step %i1] {{
    view.store %z32, %ov[%z] : i32, view<{rows}xi32>
  }}
  %hdr = buffer.view %meta[%o0] : buffer -> view<4xi32>
  %recs = buffer.view %meta[%o16] : buffer -> view<16x9xi32>
  %sc_raw = view.load %hdr[0] : view<4xi32> -> i32
  %sc_cl = scalar.minsi %sc_raw, %c16_32 : i32
  %sc_b = scalar.assume %sc_cl [range(%sc_cl, 0, 16)] : i32
  %sc = index.cast %sc_b : i32 to index
  scf.for %s = [%i0 to %sc step %i1] {{
    %sb = index.assume %s [range(%s, 0, 15)] : index
    %len32 = view.load %recs[%sb, 0] : view<16x9xi32> -> i32
    %cur32 = view.load %recs[%sb, 4] : view<16x9xi32> -> i32
    %fl32 = view.load %recs[%sb, 6] : view<16x9xi32> -> i32
    %ad_raw = scalar.andi %fl32, %cmask : i32
    %ad_val = scalar.shrui %ad_raw, %c16_32 : i32
    %len_pos = scalar.maxsi %len32, %z32 : i32
    %len_cl = scalar.minsi %len_pos, %cN_32 : i32
    %len_b = scalar.assume %len_cl [range(%len_cl, 0, {rows})] : i32
    %len_i = index.cast %len_b : i32 to index
    scf.for %j = [%i0 to %len_i step %i1] {{
      %j32 = index.cast %j : index to i32
      %t32 = scalar.addi %cur32, %j32 : i32
      %ge0 = scalar.cmpi sge, %t32, %z32 : i32
      %ltN = scalar.cmpi slt, %t32, %cN_32 : i32
      %inb = scalar.andi %ge0, %ltN : i1
      scf.if %inb {{
        %tb = scalar.assume %t32 [range(%t32, 0, {rows - 1})] : i32
        %ti = index.cast %tb : i32 to index
        view.store %ad_val, %ov[%ti] : i32, view<{rows}xi32>
      }}
    }}
  }}
  kernel.return
}}"""


def _gen_flag_kernel_compacted(name: str, rows: int) -> str:
    return f"""kernel.def export("{name}") @{name}() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%meta: buffer, %raw_of_tok: buffer, %out: buffer) {{
  %o0 = index.constant 0 : offset
  %o16 = index.constant 16 : offset
  %i0 = index.constant 0 : index
  %i1 = index.constant 1 : index
  %iN = index.constant {rows} : index
  %z32 = scalar.constant 0 : i32
  %c16_32 = scalar.constant 16 : i32
  %cmask = scalar.constant 983040 : i32
  %hdr = buffer.view %meta[%o0] : buffer -> view<4xi32>
  %recs = buffer.view %meta[%o16] : buffer -> view<16x9xi32>
  %rawv = buffer.view %raw_of_tok[%o0] : buffer -> view<{rows}xi32>
  %ov = buffer.view %out[%o0] : buffer -> view<{rows}xi32>
  %sc_raw = view.load %hdr[0] : view<4xi32> -> i32
  %sc_cl = scalar.minsi %sc_raw, %c16_32 : i32
  %sc_b = scalar.assume %sc_cl [range(%sc_cl, 0, 16)] : i32
  %sc = index.cast %sc_b : i32 to index
  scf.for %p = [%i0 to %iN step %i1] {{
    %pb = index.assume %p [range(%p, 0, {rows - 1})] : index
    %raw32 = view.load %rawv[%pb] : view<{rows}xi32> -> i32
    %raw_ok = scalar.cmpi sge, %raw32, %z32 : i32
    %ad_fin = scf.if %raw_ok -> (i32) {{
      %ad_acc = scf.for %s = [%i0 to %sc step %i1](%acc = %z32 : i32) -> (i32) {{
        %sb = index.assume %s [range(%s, 0, 15)] : index
        %len32 = view.load %recs[%sb, 0] : view<16x9xi32> -> i32
        %cur32 = view.load %recs[%sb, 4] : view<16x9xi32> -> i32
        %fl32 = view.load %recs[%sb, 6] : view<16x9xi32> -> i32
        %end32 = scalar.addi %cur32, %len32 : i32
        %ge_cur = scalar.cmpi sge, %raw32, %cur32 : i32
        %lt_end = scalar.cmpi slt, %raw32, %end32 : i32
        %in_s = scalar.andi %ge_cur, %lt_end : i1
        %ad_raw = scalar.andi %fl32, %cmask : i32
        %ad_val = scalar.shrui %ad_raw, %c16_32 : i32
        %nxt = scf.select %in_s, %ad_val, %acc : i32
        scf.yield %nxt : i32
      }}
      scf.yield %ad_acc : i32
    }} else {{
      scf.yield %z32 : i32
    }}
    view.store %ad_fin, %ov[%pb] : i32, view<{rows}xi32>
  }}
  kernel.return
}}"""


def _gen_lora_kernel(name: str, rows: int, is_res: bool, from_meta: bool) -> str:
    """Coalesced in-place LoRA kernel:
    - 1 workgroup (256 threads) per row; each lane holds 12 registers covering D=3072.
    - Early-exits when adapter ID == 0 (base) in ~3 ns.
    - For aid in {1 (none), 2 (minimal)}, slot = aid - 1 in {0, 1}.
    """
    rank = 32 if is_res else 64
    sig = (
        "(%buf: buffer, %flags: buffer, %wa: buffer, %wbt: buffer, %site: index)"
        if is_res
        else "(%buf: buffer, %flags: buffer, %wa: buffer, %wbt: buffer)"
    )

    lines = [
        f'kernel.def export("{name}") @{name}() {{',
        "  %gx = index.constant 1 : index",
        f"  %gy = index.constant {rows} : index",
        "  %gz = index.constant 1 : index",
        "  %wg = index.constant 256 : index",
        "  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%wg, %gz, %gz) : index",
        f"}} launch{sig} {{",
        "  %o0 = index.constant 0 : offset",
        "  %row = kernel.workgroup.id<y> : index",
        "  %lane = kernel.workitem.id<x> : index",
    ]
    if from_meta:
        lines += [
            "  %fv = buffer.view %flags[%o0] : buffer -> view<11xi32>",
            "  %fl_raw = view.load %fv[10] : view<11xi32> -> i32",
            "  %cmask = scalar.constant 983040 : i32",
            "  %c16 = scalar.constant 16 : i32",
            "  %masked = scalar.andi %fl_raw, %cmask : i32",
            "  %aid = scalar.shrui %masked, %c16 : i32",
        ]
    else:
        lines += [
            f"  %fv = buffer.view %flags[%o0] : buffer -> view<{rows}xi32>",
            f"  %aid = view.load %fv[%row] : view<{rows}xi32> -> i32",
        ]
    lines += [
        "  %c1 = scalar.constant 1 : i32",
        "  %c2 = scalar.constant 2 : i32",
        "  %ge1 = scalar.cmpi sge, %aid, %c1 : i32",
        "  %le2 = scalar.cmpi sle, %aid, %c2 : i32",
        "  %active = scalar.andi %ge1, %le2 : i1",
        "  scf.if %active {",
        "    %slot32 = scalar.subi %aid, %c1 : i32",
        "    %slot_b = scalar.assume %slot32 [range(%slot32, 0, 1)] : i32",
        "    %slot = index.cast %slot_b : i32 to index",
        f"    %xv = buffer.view %buf[%o0] : buffer -> view<{rows}x3072xf32>",
    ]
    if is_res:
        lines += [
            "    %sb = index.assume %site [range(%site, 0, 3)] : index",
            "    %av = buffer.view %wa[%o0] : buffer -> view<2x4x32x3072xf32>",
            "    %bv = buffer.view %wbt[%o0] : buffer -> view<2x4x32x3072xf32>",
        ]
    else:
        lines += [
            "    %av = buffer.view %wa[%o0] : buffer -> view<2x64x3072xf32>",
            "    %bv = buffer.view %wbt[%o0] : buffer -> view<2x64x3072xf32>",
        ]

    for k in range(12):
        off = k * 256
        lines += [
            f"    %b{k} = index.constant {off} : index",
            f"    %i{k}_0 = index.add %lane, %b{k} : index",
            f"    %i{k} = index.assume %i{k}_0 [range(%i{k}_0, 0, 3071)] : index",
            f"    %x{k} = view.load %xv[%row, %i{k}] : view<{rows}x3072xf32> -> f32",
        ]

    lines += [
        "    %f0 = scalar.constant 0.0 : f32",
        "    %r0 = index.constant 0 : index",
        "    %r1 = index.constant 1 : index",
        f"    %rend = index.constant {rank} : index",
    ]
    outs = ", ".join(f"%acc{k}" for k in range(12))
    inits = ", ".join(f"%c{k} = %f0 : f32" for k in range(12))
    tys = ", ".join(["f32"] * 12)
    lines.append(f"    {outs} = scf.for %r = [%r0 to %rend step %r1]({inits}) -> ({tys}) {{")
    lines.append(f"      %rb = index.assume %r [range(%r, 0, {rank - 1})] : index")

    for k in range(12):
        if is_res:
            lines.append(f"      %a{k} = view.load %av[%slot, %sb, %rb, %i{k}] : view<2x4x32x3072xf32> -> f32")
        else:
            lines.append(f"      %a{k} = view.load %av[%slot, %rb, %i{k}] : view<2x64x3072xf32> -> f32")
        if k == 0:
            lines.append("      %p0 = scalar.mulf %x0, %a0 : f32")
        else:
            lines.append(f"      %p{k} = scalar.fmaf %x{k}, %a{k}, %p{k-1} : f32")
    lines.append("      %dot = kernel.workgroup.reduce<addf> %p11 : f32")

    for k in range(12):
        if is_res:
            lines.append(f"      %bt{k} = view.load %bv[%slot, %sb, %rb, %i{k}] : view<2x4x32x3072xf32> -> f32")
        else:
            lines.append(f"      %bt{k} = view.load %bv[%slot, %rb, %i{k}] : view<2x64x3072xf32> -> f32")
        lines.append(f"      %n{k} = scalar.fmaf %dot, %bt{k}, %c{k} : f32")
    n_list = ", ".join(f"%n{k}" for k in range(12))
    lines.append(f"      scf.yield {n_list} : {tys}")
    lines.append("    }")

    for k in range(12):
        lines.append(f"    %y{k} = scalar.addf %x{k}, %acc{k} : f32")
        lines.append(f"    view.store %y{k}, %xv[%row, %i{k}] : f32, view<{rows}x3072xf32>")

    lines += ["  }", "  kernel.return", "}"]
    return "\n".join(lines)


def generate_all_kernels() -> str:
    blocks = ["// === QT_THINK_LORA_V2: standalone R=32 L68..L71 + R=64 readout (adapters 1=none, 2=minimal) ==="]
    blocks.append(_gen_flag_kernel_direct("qt_ad_flags_8", 8))
    blocks.append(_gen_flag_kernel_direct("qt_ad_flags_4096", 4096))
    blocks.append(_gen_flag_kernel_compacted("qt_ad_flags_c8", 8))
    blocks.append(_gen_flag_kernel_compacted("qt_ad_flags_c16", 16))
    blocks.append(_gen_flag_kernel_compacted("qt_ad_flags_c32", 32))
    for rows in (1, 2, 4, 8, 16, 32, 4096):
        blocks.append(_gen_lora_kernel(f"qt_tl_res_{rows}", rows, is_res=True, from_meta=(rows == 1)))
        blocks.append(_gen_lora_kernel(f"qt_tl_ro_{rows}", rows, is_res=False, from_meta=(rows == 1)))
    blocks.append("// === END QT_THINK_LORA_V2 ===")
    return "\n\n".join(blocks) + "\n\n"


def patch_model_json_and_config(pkg_dir: Path) -> None:
    mj = pkg_dir / "model.json"
    doc = json.loads(mj.read_text())
    chat = doc["variants"]["native"]["services"]["chat"]
    chat["x-adapters"] = ["none", "minimal"]
    files = chat["parameters"]["model"]["files"]
    if not any(f["path"] == "parameter/think_loras.safetensors" for f in files):
        files.append({
            "path": "parameter/think_loras.safetensors",
            "format": "safetensors",
            "origin": "./",
        })
    mj.write_text(json.dumps(doc, indent=2) + "\n")

    lc_path = pkg_dir / "llm_config.json"
    lc = json.loads(lc_path.read_text())
    lc_chat = lc["chat"]
    if "minimal" not in lc_chat.get("reasoning_efforts", []):
        lc_chat["reasoning_efforts"] = ["none", "minimal", "low", "high", "max"]
    ri = lc_chat.setdefault("reasoning_instructions", {})
    ri.setdefault("minimal", ri.get("none", '[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]'))
    lc_path.write_text(json.dumps(lc, indent=2) + "\n")
    print("Patched model.json (x-adapters=['none', 'minimal']) + llm_config.json")


def patch_control_loom(pkg_dir: Path) -> None:
    cp = pkg_dir / "program/control.loom"
    txt = cp.read_text()
    assert "QT_THINK_LORA_CTL_V2" not in txt, "control.loom already patched (run --revert first to re-apply)"

    # 1. Encode request adapter (0=base, 1=none, 2=minimal) into bits 24..27 of record[2] (top_k)
    old_req_opts = (
        "  %fields, %type, %count = func.call @members(%request) : (buffer) -> (buffer, i32, i64)\n"
        "  func.call @apply_sampling(%record, %request, %fields, %count) : (buffer, buffer, buffer, i64)\n"
        "  func.return %record : buffer"
    )
    new_req_opts = (
        "  %fields, %type, %count = func.call @members(%request) : (buffer) -> (buffer, i32, i64)\n"
        "  func.call @apply_sampling(%record, %request, %fields, %count) : (buffer, buffer, buffer, i64)\n"
        "  %req_adapter = func.call @m_request_adapter(%request) : (buffer) -> (i32)\n"
        "  %req_ad_z = scalar.constant 0 : i32\n"
        "  %req_ad_on = scalar.cmpi ne, %req_adapter, %req_ad_z : i32\n"
        "  scf.if %req_ad_on {\n"
        "    %tk_now = view.load %view[2] : view<8xi32> -> i32\n"
        "    %ad_sh24 = scalar.constant 24 : i32\n"
        "    %ad_bits = scalar.shli %req_adapter, %ad_sh24 : i32\n"
        "    %tk_marked = scalar.ori %tk_now, %ad_bits : i32\n"
        "    view.store %tk_marked, %view[2] : i32, view<8xi32>\n"
        "  }\n"
        "  func.return %record : buffer"
    )
    assert txt.count(old_req_opts) == 1, "Failed to locate @request_options tail in control.loom"
    txt = txt.replace(old_req_opts, new_req_opts, 1)

    # 2. Add @m_request_adapter (0..2) right before @m_bos
    err_hex = b"invalid adapter: expected 0 (base), 1 (none), or 2 (minimal)".hex()
    adapter_fn = f"""// QT_THINK_LORA_CTL_V2
global.rodata.def @m_adapter_key = bytes("61646170746572")
global.rodata.def @m_invalid_adapter = bytes("{err_hex}")

func.def @m_request_adapter(%request: buffer) -> (i32) {{
  %zero64 = scalar.constant 0 : i64
  %one64 = scalar.constant 1 : i64
  %two64 = scalar.constant 2 : i64
  %four64 = scalar.constant 4 : i64
  %z32 = scalar.constant 0 : i32
  %req_bytes = buffer.length %request
  %req_len = index.cast %req_bytes : offset to i64
  %akey = global.load @m_adapter_key : buffer
  %found, %ba, %la, %ta = func.call @json_lookup(%request, %zero64, %req_len, %akey) : (buffer, i64, i64, buffer) -> (i1, i64, i64, i64)
  %aid = scf.if %found -> (i32) {{
    %is_num = scalar.cmpi eq, %ta, %one64 : i64
    %is_nullish = scalar.cmpi sge, %ta, %four64 : i64
    %type_ok = scalar.ori %is_num, %is_nullish : i1
    %type_ok32 = scalar.extui %type_ok : i1 to i32
    %err_msg = global.load @m_invalid_adapter : buffer
    func.call @require(%type_ok32, %err_msg) : (i32, buffer)
    %val32 = scf.if %is_num -> (i32) {{
      %v64 = func.call @parse_i64(%request, %ba, %la) : (buffer, i64, i64) -> (i64)
      %ge0 = scalar.cmpi sge, %v64, %zero64 : i64
      %le2 = scalar.cmpi sle, %v64, %two64 : i64
      %in_range = scalar.andi %ge0, %le2 : i1
      %in_range32 = scalar.extui %in_range : i1 to i32
      func.call @require(%in_range32, %err_msg) : (i32, buffer)
      %v32 = scalar.trunci %v64 : i64 to i32
      scf.yield %v32 : i32
    }} else {{
      scf.yield %z32 : i32
    }}
    scf.yield %val32 : i32
  }} else {{
    scf.yield %z32 : i32
  }}
  func.return %aid : i32
}}

global.rodata.def @m_bos = bytes("3c733e")"""
    old_bos_def = 'global.rodata.def @m_bos = bytes("3c733e")'
    assert txt.count(old_bos_def) == 1, "Failed to locate @m_bos in control.loom"
    txt = txt.replace(old_bos_def, adapter_fn, 1)

    # 3. Add @m_effort_minimal and auto-default omitted reasoning_effort for adapter 1 (none) / 2 (minimal)
    old_eff_defs = (
        'global.rodata.def @m_effort_none = bytes("6e6f6e65")\n'
        'global.rodata.def @m_effort_low = bytes("6c6f77")\n'
        'global.rodata.def @m_effort_max = bytes("6d6178")'
    )
    new_eff_defs = (
        'global.rodata.def @m_effort_none = bytes("6e6f6e65")\n'
        'global.rodata.def @m_effort_minimal = bytes("6d696e696d616c")\n'
        'global.rodata.def @m_effort_low = bytes("6c6f77")\n'
        'global.rodata.def @m_effort_max = bytes("6d6178")'
    )
    assert txt.count(old_eff_defs) == 1, "Failed to locate @m_effort_* defs in control.loom"
    txt = txt.replace(old_eff_defs, new_eff_defs, 1)

    old_ms_tail = """  %none_s = global.load @m_effort_none : buffer
  %low_s = global.load @m_effort_low : buffer
  %max_s = global.load @m_effort_max : buffer
  %is_none = func.call @equal(%eff, %none_s) : (buffer, buffer) -> (i1)
  %is_low = func.call @equal(%eff, %low_s) : (buffer, buffer) -> (i1)
  %is_max = func.call @equal(%eff, %max_s) : (buffer, buffer) -> (i1)
  %blk_none = global.load @m_settings_none : buffer
  %blk_low = global.load @m_settings_low : buffer
  %blk_high = global.load @m_settings_high : buffer
  %blk_max = global.load @m_settings_max : buffer
  %b1 = scf.select %is_low, %blk_low, %blk_high : buffer
  %b2 = scf.select %is_max, %blk_max, %b1 : buffer
  %blk = scf.select %is_none, %blk_none, %b2 : buffer
  func.return %blk, %is_none : buffer, i1"""

    new_ms_tail = """  %none_s = global.load @m_effort_none : buffer
  %min_s = global.load @m_effort_minimal : buffer
  %low_s = global.load @m_effort_low : buffer
  %max_s = global.load @m_effort_max : buffer
  %eff_is_empty = func.call @equal(%eff, %empty) : (buffer, buffer) -> (i1)
  %eff_eff = scf.if %eff_is_empty -> (buffer) {
    %ms_ad = func.call @m_request_adapter(%request) : (buffer) -> (i32)
    %c1_ad = scalar.constant 1 : i32
    %c2_ad = scalar.constant 2 : i32
    %is_ad1 = scalar.cmpi eq, %ms_ad, %c1_ad : i32
    %is_ad2 = scalar.cmpi eq, %ms_ad, %c2_ad : i32
    %d1 = scf.select %is_ad1, %none_s, %empty : buffer
    %d2 = scf.select %is_ad2, %min_s, %d1 : buffer
    scf.yield %d2 : buffer
  } else {
    scf.yield %eff : buffer
  }
  %is_none = func.call @equal(%eff_eff, %none_s) : (buffer, buffer) -> (i1)
  %is_min = func.call @equal(%eff_eff, %min_s) : (buffer, buffer) -> (i1)
  %is_low = func.call @equal(%eff_eff, %low_s) : (buffer, buffer) -> (i1)
  %is_max = func.call @equal(%eff_eff, %max_s) : (buffer, buffer) -> (i1)
  %blk_none = global.load @m_settings_none : buffer
  %blk_low = global.load @m_settings_low : buffer
  %blk_high = global.load @m_settings_high : buffer
  %blk_max = global.load @m_settings_max : buffer
  %b1 = scf.select %is_low, %blk_low, %blk_high : buffer
  %b2 = scf.select %is_max, %blk_max, %b1 : buffer
  %is_soft_none = scalar.ori %is_none, %is_min : i1
  %blk = scf.select %is_soft_none, %blk_none, %b2 : buffer
  func.return %blk, %is_none : buffer, i1"""

    assert txt.count(old_ms_tail) == 1, "Failed to locate @m_model_settings tail in control.loom"
    txt = txt.replace(old_ms_tail, new_ms_tail, 1)

    # 4. Unpack adapter bits from record[2] (top_k) into packet[6] (flags bits 16..19) and restore clean top_k in packet[7]
    old_pack = (
        "      %top_k = view.load %record[2] : view<8xi32> -> i32\n"
        "      %seed = view.load %record[3] : view<8xi32> -> i32\n"
        "      view.store %temperature, %packet[2] : i32, view<9xi32>\n"
        "      view.store %top_p, %packet[5] : i32, view<9xi32>\n"
        "      view.store %top_k, %packet[7] : i32, view<9xi32>\n"
        "      view.store %seed, %packet[8] : i32, view<9xi32>"
    )
    new_pack = (
        "      %top_k_raw = view.load %record[2] : view<8xi32> -> i32\n"
        "      %ad_tk_mask = scalar.constant 251658240 : i32\n"
        "      %ad_tk_bits = scalar.andi %top_k_raw, %ad_tk_mask : i32\n"
        "      %top_k = scalar.subi %top_k_raw, %ad_tk_bits : i32\n"
        "      %seed = view.load %record[3] : view<8xi32> -> i32\n"
        "      view.store %temperature, %packet[2] : i32, view<9xi32>\n"
        "      view.store %top_p, %packet[5] : i32, view<9xi32>\n"
        "      view.store %top_k, %packet[7] : i32, view<9xi32>\n"
        "      view.store %seed, %packet[8] : i32, view<9xi32>\n"
        "      %is_ad_row = scalar.cmpi ne, %ad_tk_bits, %c0 : i32\n"
        "      scf.if %is_ad_row {\n"
        "        %ad_sh8 = scalar.constant 8 : i32\n"
        "        %ad_flag_bits = scalar.shrui %ad_tk_bits, %ad_sh8 : i32\n"
        "        %ad_flags_now = view.load %packet[6] : view<9xi32> -> i32\n"
        "        %ad_flags_set = scalar.ori %ad_flags_now, %ad_flag_bits : i32\n"
        "        view.store %ad_flags_set, %packet[6] : i32, view<9xi32>\n"
        "      }"
    )
    assert txt.count(old_pack) == 1, "Failed to locate packet top_k store in control.loom"
    txt = txt.replace(old_pack, new_pack, 1)

    # 5. Preserve adapter bits (16..19, 0x000F0000) alongside penalty bit (5, 32) in @encode_epoch
    old_plain_mask = (
        "    %plain_flags = view.load %device[%s, 6] : view<[%spans]x9xi32> -> i32\n"
        "    %c32_i32 = scalar.constant 32 : i32\n"
        "    %penalty_bit = scalar.andi %plain_flags, %c32_i32 : i32"
    )
    new_plain_mask = (
        "    %plain_flags = view.load %device[%s, 6] : view<[%spans]x9xi32> -> i32\n"
        "    %ad_pen_mask = scalar.constant 983072 : i32\n"
        "    %penalty_bit = scalar.andi %plain_flags, %ad_pen_mask : i32"
    )
    assert txt.count(old_plain_mask) == 1, "Failed to locate @encode_epoch plain_flags mask in control.loom"
    txt = txt.replace(old_plain_mask, new_plain_mask, 1)

    cp.write_text(txt)
    print("Patched control.loom: adapters 0..2, minimal effort, auto effort defaults, 0.27.0 native cache keying")


def patch_llm_loom(pkg_dir: Path, byte_sizes: Dict[str, int]) -> None:
    lp = pkg_dir / "program/llm.loom"
    txt = lp.read_text()
    assert "QT_THINK_LORA_V2" not in txt, "llm.loom already patched (run --revert first to re-apply)"

    anchor = "command.def public @llm_advance()"
    pos = txt.find(anchor)
    assert pos != -1, "Missing @llm_advance anchor in llm.loom"
    txt = txt[:pos] + generate_all_kernels() + txt[pos:]

    ra_b = byte_sizes["think_lora.res.a"]
    rbt_b = byte_sizes["think_lora.res.bt"]
    roa_b = byte_sizes["think_lora.ro.a"]
    robt_b = byte_sizes["think_lora.ro.bt"]

    bind_block = [
        f'  %tl_res_a = command.parameter %weights, "think_lora.res.a" : view<{ra_b}xi8>',
        f'  %tl_res_bt = command.parameter %weights, "think_lora.res.bt" : view<{rbt_b}xi8>',
        f'  %tl_ro_a = command.parameter %weights, "think_lora.ro.a" : view<{roa_b}xi8>',
        f'  %tl_ro_bt = command.parameter %weights, "think_lora.ro.bt" : view<{robt_b}xi8>',
        "  %tl_s0 = index.constant 0 : index",
        "  %tl_s1 = index.constant 1 : index",
        "  %tl_s2 = index.constant 2 : index",
        "  %tl_s3 = index.constant 3 : index",
    ]

    lines = txt.splitlines()

    cmd_starts: Dict[str, int] = {}
    for i, l in enumerate(lines):
        for cname in ("llm_advance", "llm_verify", "llm_seam"):
            if l.startswith(f"command.def public @{cname}()"):
                cmd_starts[cname] = i
    assert len(cmd_starts) == 3, f"Found commands: {cmd_starts}"

    target_param_names = [
        "layers.68.attention_connection.writer.write_logit",
        "layers.69.ffn_connection.writer.write_logit",
        "layers.70.attention_connection.writer.write_logit",
        "layers.71.ffn_connection.writer.write_logit",
    ]

    def cmd_end(start: int) -> int:
        for j in range(start + 1, len(lines)):
            if lines[j].startswith("command.def ") or lines[j].startswith("kernel.def "):
                return j
        return len(lines)

    cmd_ranges = {
        cname: (cmd_starts[cname], cmd_end(cmd_starts[cname]))
        for cname in ("llm_advance", "llm_verify", "llm_seam")
    }

    last_weight_line: Dict[int, str] = {}
    cmd_w_to_sidx: Dict[str, Dict[str, int]] = {}
    for cname, (lo, hi) in cmd_ranges.items():
        lw = -1
        wmap: Dict[str, int] = {}
        for i in range(lo + 1, hi):
            if "command.parameter %weights," in lines[i]:
                if '"aq.q4.output.weight"' in lines[i] and lines[i].startswith("  ") and not lines[i].startswith("   "):
                    lw = i
                m = re.search(r"(%w\d+)\s*=\s*command\.parameter %weights,\s*\"([^\"]+)\"", lines[i])
                if m and m.group(2) in target_param_names:
                    wmap[m.group(1)] = target_param_names.index(m.group(2))
        assert lw != -1 and len(wmap) == 4, f"{cname}: lw={lw}, wmap={wmap}"
        last_weight_line[lw] = cname
        cmd_w_to_sidx[cname] = wmap

    out_lines: List[str] = []
    cur_cmd: str | None = None
    block_stack: List[str] = []
    pending_ro: Dict[Tuple[str, str], Tuple[int, str]] = {}

    flags_inserted = 0
    res_wired = 0
    ro_wired = 0
    launch_re = re.compile(r"^(\s*)kernel\.launch @(\w+)\(([^)]+)\)\s*:")

    for idx, ln in enumerate(lines):
        for cname, (lo, hi) in cmd_ranges.items():
            if idx == lo:
                cur_cmd = cname
                block_stack.clear()
            elif idx == hi and cur_cmd == cname:
                cur_cmd = None
                block_stack.clear()

        s_ln = ln.strip()

        if cur_cmd is not None:
            indent = ln[: len(ln) - len(ln.lstrip())]
            if s_ln.startswith("kernel.launch @map_tokens_4(%metadata, %a4_pos,"):
                out_lines += [
                    f"{indent}%adv4_ad_b = index.constant 32 : offset",
                    f"{indent}%adv4_ad_tok = buffer.alloca<global> align(256) %adv4_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_8(%metadata, %adv4_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_8(%metadata, %a8_pos,"):
                out_lines += [
                    f"{indent}%adv8_ad_b = index.constant 32 : offset",
                    f"{indent}%adv8_ad_tok = buffer.alloca<global> align(256) %adv8_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_8(%metadata, %adv8_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_4096(%pp_left_meta,"):
                out_lines += [
                    f"{indent}%left_ad_b = index.constant 16384 : offset",
                    f"{indent}%left_ad_tok = buffer.alloca<global> align(256) %left_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_4096(%pp_left_meta, %left_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_4096(%pp_right_meta,"):
                out_lines += [
                    f"{indent}%right_ad_b = index.constant 16384 : offset",
                    f"{indent}%right_ad_tok = buffer.alloca<global> align(256) %right_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_4096(%pp_right_meta, %right_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_4096(%metadata, %apf_pref_t0,"):
                out_lines += [
                    f"{indent}%apf_ad_b = index.constant 16384 : offset",
                    f"{indent}%apf_ad_tok = buffer.alloca<global> align(256) %apf_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_4096(%metadata, %apf_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_4(%metadata, %v4_pos,"):
                out_lines += [
                    f"{indent}%v4_ad_b = index.constant 32 : offset",
                    f"{indent}%v4_ad_tok = buffer.alloca<global> align(256) %v4_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_8(%metadata, %v4_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_4096(%vpf_meta,"):
                out_lines += [
                    f"{indent}%vpf_ad_b = index.constant 16384 : offset",
                    f"{indent}%vpf_ad_tok = buffer.alloca<global> align(256) %vpf_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_4096(%vpf_meta, %vpf_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1

        handled_site = False
        if cur_cmd is not None:
            m = launch_re.match(ln)
            if m:
                indent, kname, args_s = m.group(1), m.group(2), m.group(3)
                args = [a.strip() for a in args_s.split(",")]
                wmap = cmd_w_to_sidx[cur_cmd]
                s_idx = wmap.get(args[2]) if len(args) >= 3 else None

                if s_idx is not None:
                    tl_s = f"%tl_s{s_idx}"
                    delta_buf = args[1]

                    if kname == "nemo_write":
                        rows, flags_buf, out_t9 = 1, "%metadata", "%t9"
                    elif kname in ("verify_res_write", "verify_res_write_round"):
                        rows, flags_buf, out_t9 = 2, "%v2_ad_tok", args[6]
                    elif kname in ("v4_res_write", "v4_res_write_round"):
                        flags_buf = "%adv4_ad_tok" if cur_cmd == "llm_advance" else "%v4_ad_tok"
                        rows, out_t9 = 4, args[6]
                    elif kname in ("v8_res_write", "v8_res_write_round"):
                        rows, flags_buf, out_t9 = 8, "%adv8_ad_tok", args[6]
                    elif kname in ("v8c_res_write", "v8c_res_write_round"):
                        rows, flags_buf, out_t9 = 8, "%v8c_ad_tok", args[6]
                    elif kname in ("v16c_res_write", "v16c_res_write_round"):
                        rows, flags_buf, out_t9 = 16, "%v16c_ad_tok", args[6]
                    elif kname in ("v32c_res_write", "v32c_res_write_round"):
                        rows, flags_buf, out_t9 = 32, "%v32c_ad_tok", args[6]
                    elif kname in (
                        "pp_res_write_pack_only",
                        "pp_res_write_round_pack_only",
                        "pp_res_write_pack_g8",
                        "pp_res_write_pack_g10",
                        "pp_res_round_pack_g8",
                        "pp_res_round_pack_g10",
                        "pp_final_residual",
                    ):
                        rows = 4096
                        if args[0].startswith("%left_"):
                            flags_buf = "%left_ad_tok"
                        elif args[0].startswith("%right_"):
                            flags_buf = "%right_ad_tok"
                        elif args[0].startswith("%apf_"):
                            flags_buf = "%apf_ad_tok"
                        elif args[0].startswith("%vpf_"):
                            flags_buf = "%vpf_ad_tok"
                        else:
                            raise RuntimeError(f"Unknown prefill buffer prefix: {args[0]} in {ln}")
                        out_t9 = args[5].replace("_t7", "_t9") if kname == "pp_final_residual" else ""
                    else:
                        raise RuntimeError(f"Unexpected site 68..71 kernel: {kname} -> {ln}")

                    res_call = (
                        f"kernel.launch @qt_tl_res_{rows}({delta_buf}, {flags_buf}, %tl_res_a, %tl_res_bt, {tl_s}) : "
                        f"(buffer, buffer, view<{ra_b}xi8>, view<{rbt_b}xi8>, index)"
                    )
                    in_concurrent = bool(block_stack and block_stack[-1] == "concurrent")
                    if in_concurrent:
                        out_lines.append(f"{indent}command.serial {{")
                        out_lines.append(f"{indent}  {res_call}")
                        out_lines.append(f"{indent}  {s_ln}")
                        out_lines.append(f"{indent}}}")
                    else:
                        out_lines.append(f"{indent}{res_call}")
                        out_lines.append(ln)
                    res_wired += 1

                    if s_idx == 3:
                        if kname == "nemo_write":
                            pending_ro[("step_readnorm", out_t9)] = (1, flags_buf)
                        elif kname == "pp_final_residual":
                            pending_ro[("pp_nemo_norm_3072", out_t9)] = (4096, flags_buf)
                        else:
                            out_lines.append(
                                f"{indent}kernel.launch @qt_tl_ro_{rows}({out_t9}, {flags_buf}, %tl_ro_a, %tl_ro_bt) : "
                                f"(buffer, buffer, view<{roa_b}xi8>, view<{robt_b}xi8>)"
                            )
                            ro_wired += 1
                    handled_site = True

        if not handled_site:
            out_lines.append(ln)

        if idx in last_weight_line:
            out_lines.extend(bind_block)

        if cur_cmd is not None:
            indent = ln[: len(ln) - len(ln.lstrip())]
            if s_ln == "scf.if %ver_is2 {":
                out_lines += [
                    f"{indent}  %v2_ad_b = index.constant 32 : offset",
                    f"{indent}  %v2_ad_tok = buffer.alloca<global> align(256) %v2_ad_b : buffer",
                    f"{indent}  kernel.launch @qt_ad_flags_8(%metadata, %v2_ad_tok) : (buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_c8(%metadata, %tokens,"):
                out_lines += [
                    f"{indent}%v8c_ad_b = index.constant 32 : offset",
                    f"{indent}%v8c_ad_tok = buffer.alloca<global> align(256) %v8c_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_c8(%metadata, %v8_raw, %v8c_ad_tok) : (buffer, buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_c16(%metadata, %tokens,"):
                out_lines += [
                    f"{indent}%v16c_ad_b = index.constant 64 : offset",
                    f"{indent}%v16c_ad_tok = buffer.alloca<global> align(256) %v16c_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_c16(%metadata, %v16_raw, %v16c_ad_tok) : (buffer, buffer, buffer)",
                ]
                flags_inserted += 1
            elif s_ln.startswith("kernel.launch @map_tokens_c32(%metadata, %tokens,"):
                out_lines += [
                    f"{indent}%v32c_ad_b = index.constant 128 : offset",
                    f"{indent}%v32c_ad_tok = buffer.alloca<global> align(256) %v32c_ad_b : buffer",
                    f"{indent}kernel.launch @qt_ad_flags_c32(%metadata, %v32_raw, %v32c_ad_tok) : (buffer, buffer, buffer)",
                ]
                flags_inserted += 1

        if cur_cmd is not None and pending_ro:
            m = launch_re.match(ln)
            if m:
                indent, kname, args_s = m.group(1), m.group(2), m.group(3)
                args = [a.strip() for a in args_s.split(",")]
                if kname == "step_readnorm" and len(args) >= 4 and ("step_readnorm", args[3]) in pending_ro:
                    rows, flags_buf = pending_ro.pop(("step_readnorm", args[3]))
                    out_lines.append(
                        f"{indent}kernel.launch @qt_tl_ro_{rows}({args[3]}, {flags_buf}, %tl_ro_a, %tl_ro_bt) : "
                        f"(buffer, buffer, view<{roa_b}xi8>, view<{robt_b}xi8>)"
                    )
                    ro_wired += 1
                elif kname == "pp_nemo_norm_3072" and len(args) >= 3 and ("pp_nemo_norm_3072", args[2]) in pending_ro:
                    rows, flags_buf = pending_ro.pop(("pp_nemo_norm_3072", args[2]))
                    out_lines.append(
                        f"{indent}kernel.launch @qt_tl_ro_{rows}({args[2]}, {flags_buf}, %tl_ro_a, %tl_ro_bt) : "
                        f"(buffer, buffer, view<{roa_b}xi8>, view<{robt_b}xi8>)"
                    )
                    ro_wired += 1

        if cur_cmd is not None and not s_ln.startswith("//"):
            if s_ln.endswith("{"):
                if s_ln.startswith("command.concurrent"):
                    block_stack.append("concurrent")
                elif s_ln.startswith("command.serial"):
                    block_stack.append("serial")
                elif "} else {" in s_ln:
                    if block_stack:
                        block_stack[-1] = "other"
                else:
                    block_stack.append("other")
            elif s_ln == "}":
                if block_stack:
                    block_stack.pop()

    assert flags_inserted == 11, f"Expected 11 qt_ad_flags insertions, got {flags_inserted}"
    assert res_wired == 52, f"Expected 52 residual LoRA launches, wired {res_wired}"
    assert ro_wired == 13, f"Expected 13 readout LoRA launches, wired {ro_wired}"
    assert not pending_ro, f"Unresolved pending readout hooks: {pending_ro}"

    lp.write_text("\n".join(out_lines) + "\n")
    print(f"Patched llm.loom: 5 qt_ad_flags + 14 qt_tl_* kernels, {flags_inserted} flag extracts, {res_wired} residual + {ro_wired} readout launches")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", type=Path, required=True, help="Installed NemoChonk Loom package directory")
    ap.add_argument("--think-loras", type=Path, default=None, help="Path to local think_loras.safetensors")
    ap.add_argument("--download", action="store_true", help="Download think_loras.safetensors from GitHub Releases")
    ap.add_argument("--skip-sha", action="store_true", help="Skip SHA-256 check (for custom-trained weights)")
    ap.add_argument("--revert", action="store_true", help="Restore .pre-think-loras.bak backups and remove adapter")
    args = ap.parse_args()

    if args.revert:
        revert_package(args.pkg)
        return

    tl_path = ensure_weights(args.pkg, args.think_loras, args.download, args.skip_sha)
    byte_sizes = inspect_think_loras(tl_path)
    backup_originals(args.pkg)
    patch_model_json_and_config(args.pkg)
    patch_control_loom(args.pkg)
    patch_llm_loom(args.pkg, byte_sizes)
    print("\nDone! Restart Halogen >= 0.27.0 to load Quat3rnion/nemochonk:none and :minimal.")


if __name__ == "__main__":
    main()
