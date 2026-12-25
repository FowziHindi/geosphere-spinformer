"""Phase 4 Track 4D: 3-Seed Statistical Confirmation of TrueDense-k1-8.2M+Muon vs GeoSphere-k2-8.3M+Muon.

Reuses seed=42 from results_v9_pillar1.json and runs seeds 137 & 2026 identically (1,200 steps, Muon 0.003,
AdamW 1.5e-3, hybrid bf16 WY, TinyStoriesV2) to settle definitively whether TrueDense-k1 vs GeoSphere-k2
under Muon is statistically significant or within seed noise.
"""

import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from geospin import GeoSphereDelta
from gpu_watchdog import wait_until_healthy
from models import count_params
from muon_opt import MuonAdamW

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    tr_data, va_data, meta = load_tinystories_split()
    p1 = json.loads(Path("results_v9_pillar1.json").read_text(encoding="utf-8"))
    s42_map = {
        "TrueDense-k1-8.2M+Muon(0.003)": p1["part1d_edge_lr_followup"]["TrueDense-k1-8.2M+Muon(0.003,a1.5e-3)"],
        "GeoSphere-k2-8.3M+Muon(0.003)": p1["part1d_edge_lr_followup"]["GeoSphere-k2-8.3M+Muon(0.003,a1.5e-3)"],
    }

    specs = [
        ("TrueDense-k1-8.2M+Muon(0.003)", lambda: CleanKroneckerDeltaNet(256, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64)),
        ("GeoSphere-k2-8.3M+Muon(0.003)", lambda: GeoSphereDelta(256, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64)),
    ]

    V, T1, T4, T8, steps, micro_bs, grad_accum = 256, 256, 1024, 2048, 1200, 8, 2
    max_start = len(tr_data) - T1 - 1
    out = {"corpus": meta, "models": {}}

    for name, ctor in specs:
        r42 = dict(s42_map[name])
        r42["seed"] = 42
        runs = [r42]
        for seed in (137, 2026):
            wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
            set_seed(seed)
            model = ctor().to(DEVICE)
            n_params = count_params(model)
            opt = MuonAdamW(model, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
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
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _ = model(xb)
                        loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
                    loss.backward()
                    loss_sum += loss.item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if (step + 1) % 400 == 0:
                    print(f"    [{name} s={seed}] step {step+1}/{steps} loss={loss_sum:.4f} ({time.time()-t0:.1f}s)", flush=True)
            el = time.time() - t0
            metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
            row = {"seed": seed, "params": n_params, "sec": round(el, 1), **metrics}
            runs.append(row)
            print(
                f"  [{name} s={seed}] 1x={metrics['bpb_1x_256']:.4f} | 4x={metrics['bpb_4x_1024']:.4f} | "
                f"8x={metrics['bpb_8x_2048']:.4f} | Q4={metrics['q4_4x']:.4f} | Q2={metrics['q2_4x']:.4f} | S_act={metrics['s_act']} ({el:.1f}s)",
                flush=True,
            )
            del model, opt, sched
            torch.cuda.empty_cache()

        def ms(k):
            vs = [r[k] for r in runs]
            return f"{statistics.mean(vs):.4f} +- {statistics.stdev(vs):.4f}"

        out["models"][name] = {
            "params": runs[0]["params"],
            "bpb_1x_256": ms("bpb_1x_256"),
            "bpb_4x_1024": ms("bpb_4x_1024"),
            "bpb_8x_2048": ms("bpb_8x_2048"),
            "q4_4x": ms("q4_4x"),
            "q3_4x": ms("q3_4x"),
            "q2_4x": ms("q2_4x"),
            "q158_4x": ms("q158_4x"),
            "s_act": ms("s_act"),
            "runs": runs,
        }
        print(
            f"=> {name} 3-SEED | 1x={out['models'][name]['bpb_1x_256']} | 4x={out['models'][name]['bpb_4x_1024']} | "
            f"8x={out['models'][name]['bpb_8x_2048']} | Q4={out['models'][name]['q4_4x']} | Q2={out['models'][name]['q2_4x']} | S={out['models'][name]['s_act']}",
            flush=True,
        )

    Path("results_v10_track4d_3seed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v10_track4d_3seed.json", flush=True)


if __name__ == "__main__":
    main()
