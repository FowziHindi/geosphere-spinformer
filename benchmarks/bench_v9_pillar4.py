"""Phase 3 Pillar 4 Benchmark: Geodesic-Tension Dynamic Patching (Byte -> Concept) vs Byte GeoSphere & BPE GPT.

Evaluates on a strictly file-separated real mixed English + Python + C++ corpus (~6 MB train / ~600 KB val)
at matched total parameters (~3.0M) AND matched total training FLOPs:
  1. Pure-Byte GeoSphere-k2 (~3.0M, 0-Norm, 0-RoPE)
  2. GeoPatch-Byte2Concept  (~0.5M byte GeoSphere enc/dec + ~2.5M deep concept GeoSphere core, 0 BPE tax)
  3. StandardGPT-BPE (V=2048 lossless byte-level BPE trained strictly on train split, ~3.0M total incl. vocab)

Kill-gate: GeoPatch must beat BOTH Pure-Byte GeoSphere AND BPE StandardGPT in held-out bits-per-UTF-8-byte (bpb)
at matched total FLOPs and matched total parameters.
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, set_seed
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import StandardGPTSwiGLU
from geopatch import GeoPatchModel
from geospin import GeoSphereDelta
from models import count_params

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def build_mixed_english_code_corpus(
    per_domain_train: int = 2_000_000,
    per_domain_val: int = 200_000,
) -> tuple[bytes, bytes, dict[str, bytes], dict]:
    """Build strictly file/story-separated balanced English + Python + C++ corpus."""
    # 1. English prose (TinyStoriesV2 strict story split)
    tr_ts, va_ts, _ = load_tinystories_split()
    en_tr = bytes(tr_ts[:per_domain_train].tolist())
    en_va = bytes(va_ts[:per_domain_val].tolist())

    # 2. Real Python source code (Python stdlib, strict file split)
    py_dir = os.path.dirname(os.__file__)
    py_files = sorted(glob.glob(os.path.join(py_dir, "**", "*.py"), recursive=True))
    py_files = [f for f in py_files if "site-packages" not in f and "__pycache__" not in f]
    py_cut = int(0.85 * len(py_files))

    def read_files_limit(files: list[str], limit: int) -> bytes:
        chunks, tot = [], 0
        for fp in files:
            try:
                b = Path(fp).read_bytes()
            except OSError:
                continue
            if not b:
                continue
            chunks.append(b + b"\n")
            tot += len(b) + 1
            if tot >= limit:
                break
        return b"".join(chunks)[:limit]

    py_tr = read_files_limit(py_files[:py_cut], per_domain_train)
    py_va = read_files_limit(py_files[py_cut:], per_domain_val)

    # 3. Real C/C++ source & headers (cross-platform auto-detection + local cpp/, strict file split)
    env_cpp = os.environ.get("CPP_CORPUS_DIR", "").strip()
    cpp_roots = [
        p for p in [env_cpp, "/usr/include/c++", "/usr/include", "/usr/local/include", r"C:\msys64\ucrt64\include"]
        if p and os.path.isdir(p)
    ]
    cpp_files = []
    for root in cpp_roots:
        cpp_files.extend(glob.glob(os.path.join(root, "**", "*.h"), recursive=True))
        cpp_files.extend(glob.glob(os.path.join(root, "**", "*.hpp"), recursive=True))
        if os.path.isdir(os.path.join(root, "c++")):
            cpp_files.extend(glob.glob(os.path.join(root, "c++", "*", "*"), recursive=True))
    cpp_files = sorted({f for f in cpp_files if os.path.isfile(f)})
    # Append local .cpp files at end of train split (not val!)
    local_cpp = sorted(glob.glob(os.path.join("cpp", "*.cpp")))
    cpp_cut = int(0.85 * len(cpp_files))
    cpp_tr = read_files_limit(local_cpp + cpp_files[:cpp_cut], per_domain_train)
    cpp_va = read_files_limit(cpp_files[cpp_cut:], per_domain_val)

    assert len(en_tr) >= 1_500_000 and len(py_tr) >= 1_500_000 and len(cpp_tr) >= 1_000_000, (
        f"Domain train bytes too small: en={len(en_tr)}, py={len(py_tr)}, cpp={len(cpp_tr)}"
    )
    assert len(en_va) >= 150_000 and len(py_va) >= 150_000 and len(cpp_va) >= 150_000, (
        f"Domain val bytes too small: en={len(en_va)}, py={len(py_va)}, cpp={len(cpp_va)}"
    )

    # Interleave 4 KiB blocks cleanly across all 3 domains so random windows span all 3 domains evenly
    def interleave_blocks(streams: list[bytes], blk: int = 4096) -> bytes:
        n_b = min(len(s) // blk for s in streams)
        out = []
        for i in range(n_b):
            for s in streams:
                out.append(s[i * blk : (i + 1) * blk])
        return b"".join(out)

    tr_mix = interleave_blocks([en_tr, py_tr, cpp_tr], blk=4096)
    va_mix = interleave_blocks([en_va, py_va, cpp_va], blk=4096)
    val_domains = {"english": en_va, "python": py_va, "cpp": cpp_va}
    meta = {
        "train_bytes": len(tr_mix),
        "val_bytes": len(va_mix),
        "domain_train_bytes": {"english": len(en_tr), "python": len(py_tr), "cpp": len(cpp_tr)},
        "domain_val_bytes": {"english": len(en_va), "python": len(py_va), "cpp": len(cpp_va)},
    }
    return tr_mix, va_mix, val_domains, meta


class FastByteBPE:
    """100% lossless byte-level BPE tokenizer trained strictly on training chunks (GPT-2 style space-prefixed)."""

    _CHUNK_RE = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")

    def __init__(self, vocab_size: int = 2048):
        assert vocab_size >= 256
        self.vocab_size = vocab_size
        self.merges: dict[tuple[int, int], int] = {}
        self.id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]

    def train(self, train_bytes: bytes, max_sample_bytes: int = 900_000):
        sample = train_bytes[:max_sample_bytes]
        word_freqs: dict[tuple[int, ...], int] = collections.Counter(
            tuple(m.group(0)) for m in self._CHUNK_RE.finditer(sample)
        )
        n_merges = self.vocab_size - 256
        # Incremental pair counting on unique word table (~15K entries -> ~4s for 1,792 merges!)
        words = list(word_freqs.keys())
        freqs = [word_freqs[w] for w in words]
        pair_counts: dict[tuple[int, int], int] = collections.defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wi)

        for new_id in range(256, 256 + n_merges):
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[best_pair] < 2:
                break
            self.merges[best_pair] = new_id
            self.id_to_bytes.append(self.id_to_bytes[best_pair[0]] + self.id_to_bytes[best_pair[1]])
            a, b = best_pair
            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for wi in affected:
                w = words[wi]
                f = freqs[wi]
                # Remove old pairs for this word
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    if p != best_pair:
                        pair_counts[p] -= f
                        if pair_counts[p] <= 0:
                            pair_counts.pop(p, None)
                            pair_to_words.pop(p, None)
                # Merge occurrences of (a, b) -> new_id
                nw = []
                i = 0
                L = len(w)
                while i < L:
                    if i + 1 < L and w[i] == a and w[i + 1] == b:
                        nw.append(new_id)
                        i += 2
                    else:
                        nw.append(w[i])
                        i += 1
                nw_t = tuple(nw)
                words[wi] = nw_t
                for i in range(len(nw_t) - 1):
                    p = (nw_t[i], nw_t[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wi)
        self.vocab_size = len(self.id_to_bytes)

    def encode(self, data: bytes) -> list[int]:
        cache: dict[bytes, list[int]] = {}
        out: list[int] = []
        merges = self.merges
        for m in self._CHUNK_RE.finditer(data):
            chunk = m.group(0)
            toks = cache.get(chunk)
            if toks is None:
                ids = list(chunk)
                while len(ids) >= 2:
                    best_rank = 1 << 30
                    best_pair = None
                    for i in range(len(ids) - 1):
                        p = (ids[i], ids[i + 1])
                        r = merges.get(p)
                        if r is not None and r < best_rank:
                            best_rank = r
                            best_pair = p
                    if best_pair is None:
                        break
                    a, b = best_pair
                    nid = best_rank
                    nids = []
                    i = 0
                    L = len(ids)
                    while i < L:
                        if i + 1 < L and ids[i] == a and ids[i + 1] == b:
                            nids.append(nid)
                            i += 2
                        else:
                            nids.append(ids[i])
                            i += 1
                    ids = nids
                cache[chunk] = ids
                toks = ids
            out.extend(toks)
        return out

    def decode(self, ids: list[int]) -> bytes:
        return b"".join(self.id_to_bytes[i] for i in ids)


def estimate_step_flops(model_type: str, model, batch_size: int, seq_len: int, patch_ratio: float = 3.5) -> float:
    """Analytical forward+backward FLOPs per training step (6 * active_params * tokens + seq mixing)."""
    if model_type == "byte_geosphere":
        non_emb = count_params(model) - model.tok_emb.weight.numel()
        # Plus Delta-Rule O(T * H * Dh^2)
        dh = (model.C // model.H) * model.k
        mix = model.n_layers * model.H * (dh * dh * 4 + 32 * dh * 2)
        return 6.0 * batch_size * seq_len * (non_emb + mix)
    elif model_type == "geopatch":
        byte_p = (
            count_params(model.byte_enc)
            + count_params(model.byte_dec)
            + count_params(model.router_proj)
            + count_params(model.head)
        )
        core_p = count_params(model.core_blocks) + count_params(model.up_proj) + count_params(model.down_proj)
        P_eff = seq_len / max(patch_ratio, 1.0)
        dh_b = (model.byte_C // model.byte_enc[0].H) * model.byte_k
        dh_c = (model.core_C // model.core_blocks[0].H) * model.core_k
        mix_b = (len(model.byte_enc) + len(model.byte_dec)) * model.byte_enc[0].H * (dh_b * dh_b * 4)
        mix_c = len(model.core_blocks) * model.core_blocks[0].H * (dh_c * dh_c * 4)
        return 6.0 * batch_size * (seq_len * (byte_p + mix_b) + P_eff * (core_p + mix_c))
    elif model_type == "bpe_gpt":
        non_emb = count_params(model) - model.tok_emb.weight.numel()
        # Plus O(T^2 * d) FlashAttention
        attn = len(model.blocks) * (2.0 * seq_len * model.d_model)
        return 6.0 * batch_size * seq_len * (non_emb + attn)
    raise ValueError(model_type)


@torch.no_grad()
def eval_bpe_bpb(model, bpe: FastByteBPE, raw_bytes: bytes, seq_len_tok: int, n_batches: int = 16, batch_size: int = 8) -> float:
    """Exact lossless bits-per-UTF-8-byte on held-out raw bytes for a BPE model."""
    model.eval()
    ids = bpe.encode(raw_bytes)
    t_ids = torch.tensor(ids, dtype=torch.long)
    # Build deterministic non-overlapping windows covering exact byte spans
    max_start = len(t_ids) - seq_len_tok - 1
    if max_start <= 0:
        return float("nan")
    step = max(1, max_start // (n_batches * batch_size))
    starts = [i * step for i in range(n_batches * batch_size) if i * step < max_start]
    tot_nats = 0.0
    tot_bytes = 0
    for bi in range(0, len(starts), batch_size):
        bs = starts[bi : bi + batch_size]
        if not bs:
            break
        xb = torch.stack([t_ids[s : s + seq_len_tok] for s in bs]).to(DEVICE)
        yb = torch.stack([t_ids[s + 1 : s + seq_len_tok + 1] for s in bs]).to(DEVICE)
        lg, _ = model(xb)
        tot_nats += F.cross_entropy(lg.reshape(-1, bpe.vocab_size), yb.reshape(-1), reduction="sum").item()
        for s in bs:
            # Exact UTF-8 byte count of the predicted target tokens!
            tot_bytes += sum(len(bpe.id_to_bytes[ids[s + 1 + j]]) for j in range(seq_len_tok))
    return (tot_nats / max(tot_bytes, 1)) / math.log(2.0)


def run_pillar4(seed: int = 42):
    print("\n=== PILLAR 4: Geodesic-Tension Dynamic Patching vs Pure-Byte GeoSphere & BPE GPT ===", flush=True)
    tr_mix, va_mix, val_domains, meta = build_mixed_english_code_corpus()
    print(f"  Mixed English+Python+C++ corpus: train={meta['train_bytes']/1e6:.2f} MB | val={meta['val_bytes']/1e6:.2f} MB", flush=True)

    # Train lossless Byte-BPE strictly on training split (ZERO val leakage!)
    t_bpe0 = time.time()
    bpe = FastByteBPE(vocab_size=2048)
    bpe.train(tr_mix, max_sample_bytes=900_000)
    # Assert 100% lossless round-trip on held-out val bytes!
    va_ids = bpe.encode(va_mix)
    assert bpe.decode(va_ids) == va_mix, "Byte-BPE failed lossless round-trip!"
    bpe_ratio = len(va_mix) / len(va_ids)
    tr_bpe_ids = torch.tensor(bpe.encode(tr_mix), dtype=torch.long)
    print(
        f"  Byte-BPE trained strictly on train split in {time.time()-t_bpe0:.1f}s | V={bpe.vocab_size} | "
        f"lossless=True | val compression={bpe_ratio:.2f} B/tok",
        flush=True,
    )

    tr_bytes_t = torch.tensor(list(tr_mix), dtype=torch.long)
    va_bytes_t = torch.tensor(list(va_mix), dtype=torch.long)
    val_dom_t = {k: torch.tensor(list(v), dtype=torch.long) for k, v in val_domains.items()}

    # Matched ~3.05M total parameter models (<3% spread across all 3 architectures!)
    byte_ctor = lambda: GeoSphereDelta(256, n_groups=208, k_factor=2, n_heads=8, d_sphere=16, n_layers=6, ff_expand=1.82, chunk_size=32)
    patch_ctor = lambda: GeoPatchModel(
        vocab_size=256,
        byte_groups=112, byte_k=2, byte_heads=8, byte_dsphere=16, byte_enc_layers=2, byte_dec_layers=1, byte_ff=1.55,
        core_groups=208, core_k=2, core_heads=8, core_dsphere=16, core_layers=5, core_ff=1.78,
        target_ratio=round(bpe_ratio, 2), max_patch_len=8, chunk_size=32, ratio_loss_weight=0.30,
    )
    gpt_bpe_ctor = lambda: StandardGPTSwiGLU(bpe.vocab_size, d_model=240, n_heads=6, n_layers=4, d_ff=424)

    # Pre-flight param check & causality self-check
    m_b, m_p, m_g = byte_ctor(), patch_ctor(), gpt_bpe_ctor()
    p_b, p_p, p_g = count_params(m_b), count_params(m_p), count_params(m_g)
    byte_core_p = count_params(m_p.byte_enc) + count_params(m_p.byte_dec) + count_params(m_p.tok_emb) + count_params(m_p.head)
    print(
        f"  Matched ~3.0M Params | Byte-GeoSphere={p_b/1e6:.3f}M | GeoPatch={p_p/1e6:.3f}M (byte={byte_core_p/1e6:.3f}M) | "
        f"BPE-GPT={p_g/1e6:.3f}M (vocab_tax={2*bpe.vocab_size*m_g.d_model/1e6:.3f}M)",
        flush=True,
    )
    assert 2_700_000 <= p_b <= 3_300_000 and 2_700_000 <= p_p <= 3_300_000 and 2_700_000 <= p_g <= 3_300_000

    # Match total training FLOPs budget to Byte-GeoSphere (800 steps x B=16 x T=256 bytes)
    T1_b, T4_b, T8_b = 256, 1024, 2048
    B_tr = 16
    steps_byte = 800
    flops_byte_step = estimate_step_flops("byte_geosphere", m_b, B_tr, T1_b)
    F_budget = flops_byte_step * steps_byte

    # For BPE-GPT: match context length in BYTES (~256B -> T1_tok = round(256 / bpe_ratio)) AND also test T_tok=256!
    T1_tok = max(64, int(round(T1_b / bpe_ratio)))
    T4_tok = int(round(T4_b / bpe_ratio))
    T8_tok = int(round(T8_b / bpe_ratio))
    flops_bpe_step_1x = estimate_step_flops("bpe_gpt", m_g, B_tr, T1_tok)
    steps_bpe_1x = int(round(F_budget / flops_bpe_step_1x))
    # Also run BPE-GPT with full T_tok=256 (~850 bytes context) at matched FLOPs so BPE gets its strongest setting too!
    flops_bpe_step_256 = estimate_step_flops("bpe_gpt", m_g, B_tr, 256)
    steps_bpe_256 = int(round(F_budget / flops_bpe_step_256))

    flops_patch_step_est = estimate_step_flops("geopatch", m_p, B_tr, T1_b, patch_ratio=bpe_ratio)
    steps_patch = int(round(F_budget / flops_patch_step_est))
    print(
        f"  Matched FLOPs Budget = {F_budget/1e12:.2f} TFLOPs | steps: Byte={steps_byte}, "
        f"GeoPatch={steps_patch} (est ratio={bpe_ratio:.2f}), BPE-GPT(T={T1_tok})={steps_bpe_1x}, BPE-GPT(T=256)={steps_bpe_256}",
        flush=True,
    )
    del m_b, m_p, m_g

    results = {
        "corpus": meta,
        "bpe_vocab": bpe.vocab_size,
        "bpe_val_bytes_per_tok": round(bpe_ratio, 3),
        "flops_budget_tflops": round(F_budget / 1e12, 3),
        "models": {},
    }

    # Helper: unaliased 3-domain macro evaluation at 1x (256B), 4x (1024B), 8x (2048B)
    def eval_byte_domains(model):
        d1 = {k: round(eval_bpb(model, vt, T1_b, n_batches=12, batch_size=8), 4) for k, vt in val_dom_t.items()}
        d4 = {k: round(eval_bpb(model, vt, T4_b, n_batches=8, batch_size=4), 4) for k, vt in val_dom_t.items()}
        d8 = {k: round(eval_bpb(model, vt, T8_b, n_batches=6, batch_size=2), 4) for k, vt in val_dom_t.items()}
        return (
            round(sum(d1.values()) / 3.0, 4),
            round(sum(d4.values()) / 3.0, 4),
            round(sum(d8.values()) / 3.0, 4),
            d1, d4, d8,
        )

    def eval_bpe_domains(model):
        d1 = {k: round(eval_bpe_bpb(model, bpe, vb, T1_tok, n_batches=12, batch_size=8), 4) for k, vb in val_domains.items()}
        d4 = {k: round(eval_bpe_bpb(model, bpe, vb, T4_tok, n_batches=8, batch_size=4), 4) for k, vb in val_domains.items()}
        d8 = {k: round(eval_bpe_bpb(model, bpe, vb, T8_tok, n_batches=6, batch_size=2), 4) for k, vb in val_domains.items()}
        return (
            round(sum(d1.values()) / 3.0, 4),
            round(sum(d4.values()) / 3.0, 4),
            round(sum(d8.values()) / 3.0, 4),
            d1, d4, d8,
        )

    # --- 1. Pure-Byte GeoSphere-k2 ---
    set_seed(seed)
    m_b = byte_ctor().to(DEVICE)
    opt = torch.optim.AdamW(m_b.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_byte)
    max_s = len(tr_bytes_t) - T1_b - 1
    t0 = time.time()
    m_b.train()
    for step in range(steps_byte):
        starts = torch.randint(0, max_s, (B_tr,))
        xb = torch.stack([tr_bytes_t[s : s + T1_b] for s in starts]).to(DEVICE)
        yb = torch.stack([tr_bytes_t[s + 1 : s + T1_b + 1] for s in starts]).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m_b(xb)
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_b.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 400 == 0:
            print(f"    [Byte-GeoSphere] step {step+1}/{steps_byte} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
    el = time.time() - t0
    b1, b4, b8, dom_b1, dom_b4, dom_b8 = eval_byte_domains(m_b)
    results["models"]["PureByte-GeoSphere-3.0M"] = {
        "params": count_params(m_b), "steps": steps_byte, "tflops": round(F_budget / 1e12, 3),
        "sec": round(el, 1), "bpb_1x_256B": b1, "bpb_4x_1024B": b4,
        "bpb_8x_2048B": b8, "domain_1x_bpb": dom_b1, "domain_4x_bpb": dom_b4, "domain_8x_bpb": dom_b8,
    }
    print(
        f"  PureByte-GeoSphere-3.0M | 1x={b1:.4f} | 4x={b4:.4f} | 8x={b8:.4f} | dom4x={dom_b4} ({el:.1f}s)",
        flush=True,
    )
    del m_b, opt, sched
    torch.cuda.empty_cache()

    # --- 2. GeoPatch-Byte2Concept (report BOTH matched-bytes @800 steps AND matched-FLOPs!) ---
    set_seed(seed)
    m_p = patch_ctor().to(DEVICE)
    opt = torch.optim.AdamW(m_p.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_patch)
    t0 = time.time()
    m_p.train()
    ratios_seen = []
    matched_bytes_row = None
    for step in range(steps_patch):
        starts = torch.randint(0, max_s, (B_tr,))
        xb = torch.stack([tr_bytes_t[s : s + T1_b] for s in starts]).to(DEVICE)
        yb = torch.stack([tr_bytes_t[s + 1 : s + T1_b + 1] for s in starts]).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, rloss = m_p(xb)
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1)) + rloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_p.parameters(), 1.0)
        opt.step(); sched.step()
        ratios_seen.append(m_p.last_mean_ratio)
        if (step + 1) == steps_byte:
            mb1, mb4, _, _, _, _ = eval_byte_domains(m_p)
            matched_bytes_row = {"step": steps_byte, "bpb_1x_256B": mb1, "bpb_4x_1024B": mb4}
            m_p.train()
        if (step + 1) % max(steps_patch // 3, 1) == 0:
            print(
                f"    [GeoPatch] step {step+1}/{steps_patch} loss={loss.item():.4f} "
                f"ratio={m_p.last_mean_ratio:.2f} B/c ({time.time()-t0:.1f}s)",
                flush=True,
            )
    el = time.time() - t0
    avg_ratio = sum(ratios_seen) / len(ratios_seen)
    actual_tflops = estimate_step_flops("geopatch", m_p, B_tr, T1_b, patch_ratio=avg_ratio) * steps_patch / 1e12
    b1, b4, b8, dom_p1, dom_p4, dom_p8 = eval_byte_domains(m_p)
    results["models"]["GeoPatch-Byte2Concept-3.0M"] = {
        "params": count_params(m_p), "steps": steps_patch, "actual_tflops": round(actual_tflops, 3),
        "mean_patch_ratio": round(avg_ratio, 3), "sec": round(el, 1),
        "bpb_1x_256B": b1, "bpb_4x_1024B": b4, "bpb_8x_2048B": b8,
        "domain_1x_bpb": dom_p1, "domain_4x_bpb": dom_p4, "domain_8x_bpb": dom_p8,
        "at_matched_bytes_800": matched_bytes_row,
    }
    print(
        f"  GeoPatch-Byte2Concept   | 1x={b1:.4f} | 4x={b4:.4f} | 8x={b8:.4f} | "
        f"ratio={avg_ratio:.2f} B/c | TFLOPs={actual_tflops:.2f} | dom4x={dom_p4} ({el:.1f}s)",
        flush=True,
    )
    del m_p, opt, sched
    torch.cuda.empty_cache()

    # --- 3. StandardGPT-BPE (both byte-matched 1x context AND strong T_tok=256 context at matched FLOPs!) ---
    for tag, t_tr, n_stp in [
        (f"StandardGPT-BPE(T={T1_tok}tok~256B)", T1_tok, steps_bpe_1x),
        ("StandardGPT-BPE(T=256tok~610B)", 256, steps_bpe_256),
    ]:
        set_seed(seed)
        m_g = gpt_bpe_ctor().to(DEVICE)
        opt = torch.optim.AdamW(m_g.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_stp)
        max_sg = len(tr_bpe_ids) - t_tr - 1
        t0 = time.time()
        m_g.train()
        for step in range(n_stp):
            starts = torch.randint(0, max_sg, (B_tr,))
            xb = torch.stack([tr_bpe_ids[s : s + t_tr] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_bpe_ids[s + 1 : s + t_tr + 1] for s in starts]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m_g(xb)
                loss = F.cross_entropy(lg.reshape(-1, bpe.vocab_size), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_g.parameters(), 1.0)
            opt.step(); sched.step()
            if (step + 1) % max(n_stp // 3, 1) == 0:
                print(f"    [{tag}] step {step+1}/{n_stp} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0
        g1, g4, g8, dom_g1, dom_g4, dom_g8 = eval_bpe_domains(m_g)
        g_trctx = round(sum(eval_bpe_bpb(m_g, bpe, vb, t_tr, n_batches=8, batch_size=6) for vb in val_domains.values()) / 3.0, 4)
        tf_g = estimate_step_flops("bpe_gpt", m_g, B_tr, t_tr) * n_stp / 1e12
        results["models"][tag] = {
            "params": count_params(m_g), "steps": n_stp, "tflops": round(tf_g, 3), "sec": round(el, 1),
            "bpb_1x_256B": g1, "bpb_4x_1024B": g4, "bpb_8x_2048B": g8,
            "bpb_at_train_ctx": g_trctx, "domain_1x_bpb": dom_g1, "domain_4x_bpb": dom_g4, "domain_8x_bpb": dom_g8,
        }
        print(
            f"  {tag:31s} | 1x={g1:.4f} | 4x={g4:.4f} | 8x={g8:.4f} | trCtx={g_trctx:.4f} | dom4x={dom_g4} ({el:.1f}s)",
            flush=True,
        )
        del m_g, opt, sched
        torch.cuda.empty_cache()

    Path("results_v9_pillar4.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved results_v9_pillar4.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["check", "all"], default="all")
    args = ap.parse_args()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    from geopatch import self_check
    self_check()
    if args.part == "check":
        return
    run_pillar4()


if __name__ == "__main__":
    main()
