"""Matched ~28.8M Baseline Controls for Pillar 5 (LivingMem-28.8M).

Matches bench_v9_pillar5.py identically on corpus, steps, batch size, optimizer, LR, bf16 autocast,
and per-domain/quantization evaluations:
  1. TrueDense-k1-28.7M+Muon       (28,723,392 params, RMSNorm + Householder DeltaNet k=1)
  2. StandardGPT-SwiGLU-28.8M+Muon (28,805,200 params, RMSNorm + RoPE + FlashAttention + SwiGLU)

Merges results cleanly into results_v9_pillar5.json under "pillar5b_28m_controls".
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, set_seed
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v9_pillar1 import StandardGPTSwiGLU, evaluate_full
from bench_v9_pillar4 import build_mixed_english_code_corpus
from gpu_watchdog import wait_until_healthy
from models import count_params
from muon_opt import MuonAdamW

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    res_path = Path("results_v9_pillar5.json")
    assert res_path.exists(), "Missing results_v9_pillar5.json from Pillar 5 run"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    controls = results.get("pillar5b_28m_controls", {})

    tr_mix, _, val_domains, meta = build_mixed_english_code_corpus(
        per_domain_train=4_000_000, per_domain_val=250_000
    )
    print(
        f"Mixed corpus: train={meta['train_bytes']/1e6:.2f} MB | val={meta['val_bytes']/1e6:.2f} MB | {meta['domain_train_bytes']}",
        flush=True,
    )
    tr_t = torch.tensor(list(tr_mix), dtype=torch.long)
    val_dom_t = {k: torch.tensor(list(v), dtype=torch.long) for k, v in val_domains.items()}

    V, T1, T4, T8 = 256, 256, 1024, 2048
    micro_bs, grad_accum = 8, 2  # eff_batch = 16
    steps = 1000
    seed = 42
    max_start = len(tr_t) - T1 - 1

    specs = [
        (
            "TrueDense-k1-28.7M+Muon",
            lambda: CleanKroneckerDeltaNet(V, 592, 1, 8, n_layers=8, ff_expand=1.70, chunk_size=64),
        ),
        (
            "StandardGPT-SwiGLU-28.8M+Muon",
            lambda: StandardGPTSwiGLU(V, d_model=592, n_heads=8, n_layers=8, d_ff=1216),
        ),
    ]

    for name, ctor in specs:
        if name in controls:
            print(f"Skipping cached control: {name}", flush=True)
            continue

        wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        assert 28_300_000 <= n_params <= 29_300_000, f"{name} param count out of range: {n_params}"

        # Pre-flight causality check
        model.eval()
        with torch.no_grad():
            xc = torch.randint(0, V, (1, 32), device=DEVICE)
            xc2 = xc.clone()
            xc2[:, 16:] = (xc2[:, 16:] + 1) % V
            cdiff = (model(xc)[0][:, :16] - model(xc2)[0][:, :16]).abs().max().item()
            assert cdiff < 1e-5, f"{name} causality leak: {cdiff}"
        print(f"\n[{name}] pre-flight OK | params={n_params:,} | causal={cdiff:.1e}", flush=True)

        opt = MuonAdamW(model, lr_muon=0.0025, lr_adamw=1.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model.train()
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(grad_accum):
                starts = torch.randint(0, max_start, (micro_bs,))
                xb = torch.stack([tr_t[s : s + T1] for s in starts]).to(DEVICE)
                yb = torch.stack([tr_t[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = model(xb)
                    loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 250 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss_sum:.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

        model.eval()
        dom_1x = {k: round(eval_bpb(model, vt, T1, n_batches=10, batch_size=6), 4) for k, vt in val_dom_t.items()}
        dom_4x = {k: round(eval_bpb(model, vt, T4, n_batches=6, batch_size=2), 4) for k, vt in val_dom_t.items()}
        dom_8x = {k: round(eval_bpb(model, vt, T8, n_batches=4, batch_size=1), 4) for k, vt in val_dom_t.items()}
        en_metrics = evaluate_full(model, val_dom_t["english"], T1=T1, T4=T4, T8=T8)

        row = {
            "params": n_params,
            "train_sec": round(el, 1),
            "peak_vram_gb": peak_vram_gb,
            "macro_1x_256": round(sum(dom_1x.values()) / 3.0, 4),
            "macro_4x_1024": round(sum(dom_4x.values()) / 3.0, 4),
            "macro_8x_2048": round(sum(dom_8x.values()) / 3.0, 4),
            "domain_1x": dom_1x,
            "domain_4x": dom_4x,
            "domain_8x": dom_8x,
            "english_quant_audit": en_metrics,
        }
        controls[name] = row
        results["pillar5b_28m_controls"] = controls
        res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        print(
            f"  {name} | {n_params/1e6:.3f}M | VRAM={peak_vram_gb:.2f}GB | {el:.1f}s | "
            f"macro 1x={row['macro_1x_256']:.4f} | 4x={row['macro_4x_1024']:.4f} | 8x={row['macro_8x_2048']:.4f} | "
            f"dom4x={dom_4x} | En Q4={en_metrics['q4_4x']} Q2={en_metrics['q2_4x']} S_act={en_metrics['s_act']} S_w={en_metrics['s_w']}",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()

    print("\nUpdated results_v9_pillar5.json with pillar5b_28m_controls", flush=True)


if __name__ == "__main__":
    main()
