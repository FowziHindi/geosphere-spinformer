"""Round 2 Benchmark Suite:
  Part A: 3-Seed Verification of 1.15M Real English Prose (completing seeds 137 & 2026 alongside seed 42).
  Part B: ~8.3M-Parameter Scale-Up on TinyStoriesV2 (20 MB train / 2 MB strictly disjoint val stories).
          FP32 training (solve_triangular requires fp32 on CUDA), microbatch=8, grad_accum=2 (eff batch=16).
"""

import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, set_seed
from bench_v4_su2 import quantize_nbits_ls
from bench_v5_scale import (
    bench_prefill_2048,
    load_offline_english_prose,
)
from bench_v7_audit import CleanKroneckerDeltaNet, bench_prefill_len
from geospin import GeoSphereDelta
from models import CarbonBrainWrapper, count_params
from so3_v2 import quantize_q4_0_ls


@torch.no_grad()
def eval_quant_safe(model, eval_fn, bits: int = 4, block_size: int = 32):
    """Wrapper-safe WnAn quantization (handles CarbonBrainWrapper cleanly)."""
    base = getattr(model, "base", model)
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    qfn = (lambda t: quantize_q4_0_ls(t, block_size=block_size)) if bits == 4 else (
        lambda t: quantize_nbits_ls(t, bits=bits, block_size=block_size)
    )
    try:
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(qfn(p.data))
        if hasattr(base, "readout_from_flat"):
            orig = base.readout_from_flat
            base.readout_from_flat = lambda flat: orig(qfn(flat))
            try:
                return eval_fn(model)
            finally:
                base.readout_from_flat = orig
        else:
            orig = base.head.forward
            base.head.forward = lambda flat: orig(qfn(flat))
            try:
                return eval_fn(model)
            finally:
                base.head.forward = orig
    finally:
        model.load_state_dict(saved)


@torch.no_grad()
def measure_sqnr_safe(model, x: torch.Tensor, block_size: int = 32) -> float:
    """Wrapper-safe Q4_0-LS logit SQNR (dB)."""
    model.eval()
    base = getattr(model, "base", model)
    logits_fp, _, _, _ = model(x, return_extras=True)
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(quantize_q4_0_ls(p.data, block_size=block_size))
        if hasattr(base, "readout_from_flat"):
            orig = base.readout_from_flat
            base.readout_from_flat = lambda flat: orig(quantize_q4_0_ls(flat, block_size=block_size))
            try:
                logits_qa, _, _, _ = model(x, return_extras=True)
            finally:
                base.readout_from_flat = orig
        else:
            orig = base.head.forward
            base.head.forward = lambda flat: orig(quantize_q4_0_ls(flat, block_size=block_size))
            try:
                logits_qa, _, _, _ = model(x, return_extras=True)
            finally:
                base.head.forward = orig
    finally:
        model.load_state_dict(saved)
    sig = logits_fp.pow(2).mean().clamp_min(1e-12)
    err = (logits_fp - logits_qa).pow(2).mean().clamp_min(1e-12)
    return round(10.0 * math.log10((sig / err).item()), 2)


@torch.no_grad()
def sample_top_p(model, prompt_bytes: bytes, n_gen: int = 200, temp: float = 0.7, top_p: float = 0.9, seed: int = 123) -> str:
    """Autoregressive nucleus (top-p) sampling in PyTorch."""
    model.eval()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    seq = list(prompt_bytes)
    for _ in range(n_gen):
        ctx = seq[-512:]
        x = torch.tensor([ctx], dtype=torch.long, device=DEVICE)
        lg, _ = model(x)
        logits = lg[0, -1].float() / max(temp, 1e-4)
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        mask = (cum - sorted_probs) > top_p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        pick = torch.multinomial(sorted_probs, 1, generator=g).item()
        seq.append(sorted_idx[pick].item())
    return bytes(seq).decode("utf-8", errors="replace")


def load_tinystories_split(path: str = "data/tinystories_v2_22mb.txt") -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Load TinyStoriesV2 and split strictly on <|endoftext|> story boundaries (~20 MB train / ~2 MB val)."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    assert len(raw) > 20_000_000, f"Unexpectedly small dataset: {len(raw)}"
    delim = "<|endoftext|>"
    assert delim in raw, "Missing <|endoftext|> story delimiter"

    stories = raw.split(delim)
    # Strip trailing empty fragment after final delimiter
    stories = [s for s in stories if s.strip()]
    target_train = 20_000_000
    train_parts, val_parts = [], []
    tr_bytes = 0
    split_idx = 0
    for i, st in enumerate(stories):
        chunk = (st + delim).encode("utf-8")
        if tr_bytes < target_train:
            train_parts.append(chunk)
            tr_bytes += len(chunk)
            split_idx = i + 1
        else:
            val_parts.append(chunk)

    tr_raw = b"".join(train_parts)
    va_raw = b"".join(val_parts)
    assert len(va_raw) > 1_500_000, f"Val split too small: {len(va_raw)}"

    # Save held-out val bytes for direct C++20 --eval-bpb verification
    Path("data/tinystories_v2_val.bin").write_bytes(va_raw)

    meta = {
        "total_stories": len(stories),
        "train_stories": split_idx,
        "val_stories": len(stories) - split_idx,
        "train_bytes": len(tr_raw),
        "val_bytes": len(va_raw),
    }
    tr = torch.tensor(list(tr_raw), dtype=torch.long)
    va = torch.tensor(list(va_raw), dtype=torch.long)
    return tr, va, meta


def run_part_a_3seed_1m() -> dict:
    print("\n=== PART A: 3-Seed Verification of 1.15M Real English Prose (Seeds 42 [prior], 137, 2026) ===", flush=True)
    tr_data, va_data, meta = load_offline_english_prose()
    v7 = json.loads(Path("results_v7_audit.json").read_text(encoding="utf-8"))
    v7_models = v7["part3_scale_1m_unconfounded"]["new_models"]

    V, T1, T4, T8, steps, batch_size = 256, 256, 1024, 2048, 900, 16
    specs = [
        ("TrueDense-k1-1.15M",       lambda: CleanKroneckerDeltaNet(V, 168, 1, 8, n_layers=4, ff_expand=1.44)),
        ("Kronecker-k2-1.15M",       lambda: CleanKroneckerDeltaNet(V, 144, 2, 8, n_layers=4, ff_expand=2.26)),
        ("GeoSphere-k2-1.15M(S^17)", lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=4, ff_expand=2.26)),
    ]

    summary = {}
    max_start = len(tr_data) - T1 - 1
    for name, ctor in specs:
        r42 = dict(v7_models[name])
        r42["seed"] = 42
        rows = [r42]
        for seed in [137, 2026]:
            set_seed(seed)
            model = ctor().to(DEVICE)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            t0 = time.time()
            model.train()
            for step in range(steps):
                starts = torch.randint(0, max_start, (batch_size,))
                xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
                yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
                lg, _ = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if (step + 1) % 450 == 0:
                    print(f"    [{name} s={seed}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
            el = time.time() - t0
            b1 = eval_bpb(model, va_data, T1, n_batches=20, batch_size=12)
            b4 = eval_bpb(model, va_data, T4, n_batches=12, batch_size=6)
            b8 = eval_bpb(model, va_data, T8, n_batches=8, batch_size=4)
            q4 = eval_quant_safe(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=6), bits=4)
            q3 = eval_quant_safe(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=6), bits=3)
            with torch.no_grad():
                probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(8)]).to(DEVICE)
                sqnr = measure_sqnr_safe(model, probe_x)
                _, _, flat0, _ = model(probe_x, return_extras=True)
                s_act = (flat0.abs().max() / flat0.pow(2).mean().sqrt().clamp_min(1e-8)).item()
            row = {
                "seed": seed, "params": n_params, "sec": round(el, 1),
                "bpb_1x_256": round(b1, 4), "bpb_4x_1024": round(b4, 4), "bpb_8x_2048": round(b8, 4),
                "drift_1x_8x": round(b8 - b1, 4),
                "q4_4x": round(q4, 4), "q4_delta": round(q4 - b4, 4),
                "q3_4x": round(q3, 4), "q3_delta": round(q3 - b4, 4),
                "sqnr_db": sqnr, "s_act": round(s_act, 2),
            }
            rows.append(row)
            print(
                f"  [{name:25s} s={seed:4d}] 1x={b1:.4f} | 4x={b4:.4f} | 8x={b8:.4f} | "
                f"Q4={q4:.4f}({q4-b4:+.4f}) | Q3={q3:.4f} | SQNR={sqnr:4.1f}dB | S={s_act:4.2f} ({el:.1f}s)",
                flush=True,
            )
            del model, opt, sched, probe_x, flat0
            torch.cuda.empty_cache()

        def ms(k):
            vs = [r[k] for r in rows]
            return f"{statistics.mean(vs):.4f} +- {statistics.stdev(vs):.4f}"

        summary[name] = {
            "params": rows[0]["params"],
            "bpb_1x_256": ms("bpb_1x_256"),
            "bpb_4x_1024": ms("bpb_4x_1024"),
            "bpb_8x_2048": ms("bpb_8x_2048"),
            "q4_4x": ms("q4_4x"),
            "q4_delta": ms("q4_delta"),
            "q3_4x": ms("q3_4x"),
            "sqnr_db": ms("sqnr_db"),
            "s_act": ms("s_act"),
            "runs": rows,
        }
        print(
            f"=> {name:25s} 3-SEED | 1x={summary[name]['bpb_1x_256']} | 4x={summary[name]['bpb_4x_1024']} | "
            f"8x={summary[name]['bpb_8x_2048']} | Q4={summary[name]['q4_4x']} | S={summary[name]['s_act']}",
            flush=True,
        )
    return {"corpus": meta, "models": summary}


def run_part_b_8m_tinystories() -> dict:
    print("\n=== PART B: ~8.3M-Parameter Scale-Up on TinyStoriesV2 (20 MB train / 2 MB disjoint val) ===", flush=True)
    tr_data, va_data, meta = load_tinystories_split()
    print(
        f"  TinyStoriesV2 loaded: {meta['train_stories']} train stories ({meta['train_bytes']/1e6:.2f} MB) | "
        f"{meta['val_stories']} val stories ({meta['val_bytes']/1e6:.2f} MB)",
        flush=True,
    )

    V, T1, T4, T8 = 256, 256, 1024, 2048
    micro_bs, grad_accum = 8, 2  # effective batch = 16
    steps = 1200                 # optimizer steps (= 2400 micro-steps)
    seed = 42

    specs = [
        ("TrueDense-k1-8.2M",       lambda: CleanKroneckerDeltaNet(V, 368, 1, 8, n_layers=6, ff_expand=1.60), None),
        ("Kronecker-k2-8.3M",       lambda: CleanKroneckerDeltaNet(V, 352, 2, 8, n_layers=6, ff_expand=1.85), None),
        ("GeoSphere-k2-8.3M(S^21)", lambda: GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85), "geosphere_k2_8m_stories.pt"),
        (
            "GeoSphere-k2-8.3M+C+H",
            lambda: CarbonBrainWrapper(
                GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85),
                vocab_size=V,
                d_state=704,
                use_copy=True,
                use_hash=True,
                n_buckets=131072,
                d_hash=16,
            ),
            None,
        ),
    ]

    # Pre-flight self-check: param range, causality (<1e-5), and single microbatch VRAM (<4.5 GB)
    print("  Running pre-flight invariant & VRAM checks for all 4 ~8.3M models...", flush=True)
    for name, ctor, _ in specs:
        set_seed(0)
        m = ctor().to(DEVICE)
        hash_p = count_params(m.hash_mem.table) if getattr(m, "hash_mem", None) is not None else 0
        neural_p = count_params(m) - hash_p
        assert 8_000_000 <= neural_p <= 8_600_000, f"{name} neural_p={neural_p} outside [8.0M, 8.6M]"

        # Causality check
        m.eval()
        with torch.no_grad():
            x_c = torch.randint(0, V, (1, 48), device=DEVICE)
            x_c2 = x_c.clone()
            x_c2[:, 24:] = (x_c2[:, 24:] + 1) % V
            l1, _ = m(x_c)
            l2, _ = m(x_c2)
            cdiff = (l1[:, :24] - l2[:, :24]).abs().max().item()
            assert cdiff < 1e-5, f"{name} causality leak: {cdiff}"

        # Microbatch VRAM check
        m.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        xm = torch.randint(0, V, (micro_bs, T1), device=DEVICE)
        ym = torch.randint(0, V, (micro_bs, T1), device=DEVICE)
        lg, _ = m(xm)
        F.cross_entropy(lg.reshape(-1, V), ym.reshape(-1)).backward()
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        assert peak_gb < 4.5, f"{name} microbatch VRAM {peak_gb:.2f} GB >= 4.5 GB"
        print(f"    OK {name:24s} | neural={neural_p/1e6:.3f}M | hash={hash_p*2/1048576:.1f} MiB | causal={cdiff:.1e} | peak={peak_gb:.2f} GB", flush=True)
        del m, xm, ym, lg
        torch.cuda.empty_cache()

    results = {}
    max_start = len(tr_data) - T1 - 1
    prompt = b"Once upon a time, a little girl named Lily "
    for name, ctor, ckpt_path in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        hash_p = count_params(model.hash_mem.table) if getattr(model, "hash_mem", None) is not None else 0
        neural_p = count_params(model) - hash_p
        hash_mib = (hash_p * 2) / (1024 * 1024)

        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        t0 = time.time()
        model.train()
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(grad_accum):
                starts = torch.randint(0, max_start, (micro_bs,))
                xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
                yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
                lg, _ = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 300 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss_sum:.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0

        b1 = eval_bpb(model, va_data, T1, n_batches=20, batch_size=8)
        b4 = eval_bpb(model, va_data, T4, n_batches=12, batch_size=4)
        b8 = eval_bpb(model, va_data, T8, n_batches=8, batch_size=2)
        q4 = eval_quant_safe(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=4), bits=4)
        q3 = eval_quant_safe(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=4), bits=3)

        with torch.no_grad():
            probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(4)]).to(DEVICE)
            sqnr = measure_sqnr_safe(model, probe_x)
            _, _, flat0, _ = model(probe_x, return_extras=True)
            s_act = (flat0.abs().max() / flat0.pow(2).mean().sqrt().clamp_min(1e-8)).item()
            sample_txt = sample_top_p(model, prompt, n_gen=200, temp=0.7, top_p=0.9, seed=123)

        if ckpt_path is not None:
            torch.save(model.state_dict(), ckpt_path)

        del opt, sched, probe_x, flat0
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        ms2k, mb2k = bench_prefill_2048(model, va_data)
        ms8k, mb8k = bench_prefill_len(model, va_data, 8192)

        row = {
            "neural_params": neural_p,
            "hash_mib": round(hash_mib, 2),
            "sec": round(el, 1),
            "bpb_1x_256": round(b1, 4),
            "bpb_4x_1024": round(b4, 4),
            "bpb_8x_2048": round(b8, 4),
            "drift_1x_8x": round(b8 - b1, 4),
            "q4_4x": round(q4, 4),
            "q4_delta": round(q4 - b4, 4),
            "q3_4x": round(q3, 4),
            "q3_delta": round(q3 - b4, 4),
            "sqnr_db": sqnr,
            "s_act": round(s_act, 2),
            "prefill_2048_ms": ms2k,
            "prefill_2048_vram_mb": mb2k,
            "prefill_8192_ms": ms8k,
            "prefill_8192_vram_mb": mb8k,
            "sample_200b": sample_txt,
        }
        results[name] = row
        print(
            f"  {name:24s} | {neural_p/1e6:.3f}M (+{hash_mib:.1f}M) | 1x={b1:.3f} | 4x={b4:.3f} | 8x={b8:.3f} | "
            f"Q4={q4:.3f}({q4-b4:+.3f}) | Q3={q3:.3f}({q3-b4:+.3f}) | SQNR={sqnr:4.1f}dB | S={s_act:4.2f} | "
            f"2K={ms2k:.1f}ms/{mb2k:.0f}MB | 8K={ms8k:.1f}ms/{mb8k:.0f}MB ({el:.1f}s)",
            flush=True,
        )
        print(f"    SAMPLE: {repr(sample_txt)}", flush=True)
        del model
        torch.cuda.empty_cache()

    return {"corpus": meta, "models": results}


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    cached_a = Path("results_v8_part_a.json")
    if cached_a.exists():
        _, _, meta = load_offline_english_prose()
        part_a = {"corpus": meta, "models": json.loads(cached_a.read_text(encoding="utf-8"))}
        print("Loaded completed Part A 3-seed results from results_v8_part_a.json", flush=True)
    else:
        part_a = run_part_a_3seed_1m()
    out = {
        "part_a_3seed_1m": part_a,
        "part_b_8m_tinystories": run_part_b_8m_tinystories(),
    }
    Path("results_v8_round2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v8_round2.json", flush=True)


if __name__ == "__main__":
    main()
