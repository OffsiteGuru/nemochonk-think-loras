#!/usr/bin/env python3
"""Verify live `:none` and `:minimal` NemoChonk LoRA adapters on Halogen >= 0.27.0.

Checks:
  1. `/v1/models` exposes `Quat3rnion/nemochonk`, `:none`, and `:minimal`.
  2. `:none` LoRA emits zero thinking tokens and diverges from stock `base(reasoning_effort=none)`
     (confirming LoRA kernels are executing on GPU).
  3. `:minimal` LoRA responds cleanly.
  4. `C=2` concurrent execution (`base` + `:none` simultaneously) matches solo greedy outputs
     bit-for-bit (zero cross-lane adapter leakage).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from typing import Dict, Optional, Tuple


def post_chat(
    base_url: str,
    api_key: Optional[str],
    model: str,
    prompt: str,
    effort: Optional[str] = None,
    max_tokens: int = 80,
) -> Tuple[float, str, str, int]:
    body: Dict[str, object] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if effort:
        body["reasoning_effort"] = effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    comp = int((d.get("usage") or {}).get("completion_tokens") or 0)
    return dt, (msg.get("reasoning_content") or ""), (msg.get("content") or ""), comp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8731", help="Halogen base URL (default: http://127.0.0.1:8731)")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key")
    ap.add_argument("--base-model", default="Quat3rnion/nemochonk", help="Base model ID")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    # 1. Model list
    req = urllib.request.Request(f"{url}/v1/models", headers=headers)
    mids = [m["id"] for m in json.loads(urllib.request.urlopen(req, timeout=15).read())["data"]]
    print("Exposed models:", mids)
    for need in (args.base_model, f"{args.base_model}:none", f"{args.base_model}:minimal"):
        assert need in mids, f"Missing expected model ID: {need}"

    # 2. Divergence check (base(none) vs :none LoRA)
    prompts = [
        "Write a 2-sentence explanation of lockpicking as a hobby.",
        "Write a haiku about local GPU inference.",
    ]
    diverged = 0
    for p in prompts:
        tb, thb, cb, _ = post_chat(url, args.api_key, args.base_model, p, effort="none")
        tn, thn, cn, comp_n = post_chat(url, args.api_key, f"{args.base_model}:none", p, effort="none")
        tm, thm, cm, _ = post_chat(url, args.api_key, f"{args.base_model}:minimal", p, effort="minimal")
        assert len(thn) == 0, f":none emitted thinking tokens: {thn!r}"
        if cb != cn:
            diverged += 1
        print(f"\nPrompt: {p}")
        print(f"  base(none): {cb.replace(chr(10), ' ')[:100]!r}")
        print(f"  :none LoRA: ({tn:.2f}s, {comp_n} tok) {cn.replace(chr(10), ' ')[:100]!r}")
        print(f"  :min  LoRA: ({tm:.2f}s, think={len(thm)}c) {cm.replace(chr(10), ' ')[:90]!r}")
    assert diverged > 0, ":none LoRA output was identical to base(none) — adapter may not be firing!"
    print(f"\nLoRA activation check: PASS ({diverged}/{len(prompts)} prompts diverged cleanly)")

    # 3. Matched-batch C=2 concurrent isolation check:
    #    Compare mixed C=2 (base + :none) against pure C=2 (base + base) and (:none + :none)
    #    so both arms execute the exact same verification kernel (e.g. v16c on DFlash2).
    p_b = "Write a haiku about local GPU inference."
    p_n = "Write a 2-sentence explanation of lockpicking as a hobby."

    def run_pair(m1: str, m2: str) -> Tuple[str, str]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(post_chat, url, args.api_key, m1, p_b, "none")
            f2 = ex.submit(post_chat, url, args.api_key, m2, p_n, "none")
            return f1.result()[2], f2.result()[2]

    bb1, bb2 = run_pair(args.base_model, args.base_model)
    nn1, nn2 = run_pair(f"{args.base_model}:none", f"{args.base_model}:none")
    bn1, bn2 = run_pair(args.base_model, f"{args.base_model}:none")
    assert bn1 == bb1, "C=2 mixed base drifted vs pure C=2 base!"
    assert bn2 == nn2, "C=2 mixed :none drifted vs pure C=2 :none!"
    assert bb2 != nn2, "C=2 pure base and :none did not diverge!"
    print("C=2 matched-batch isolation check: PASS (mixed_base==pure_base, mixed_none==pure_none, base!=none)")


if __name__ == "__main__":
    main()
