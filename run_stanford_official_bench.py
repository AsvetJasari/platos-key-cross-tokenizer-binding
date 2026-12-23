#!/usr/bin/env python3
"""Run Stanford's official Plato's Key 8,800-fact Wikidata benchmark (HazyResearch/platos-key)
on cached Emmy models:
  - mistralai/Mistral-7B-v0.3 (Base — exact Stanford Table 1 anchor!)
  - microsoft/Phi-3.5-mini-instruct (32L, pos>0 r90=1 stress test)
  - allenai/OLMoE-1B-7B-0125-Instruct (16L, 64-expert Sparse MoE)
  - tiiuae/falcon-mamba-7b-instruct (64L, Pure SSM, 0 Softmax attention)

Uses Stanford's exact data/facts.jsonl, 70/15/15% entity-disjoint split, "Fact: " templates,
encode_prompt subject-token indexing, grade(), PlatosKey Eq. 1, check_fit_rows / drop_outlier_rows,
and compares Raw vs. Stanford drop_outlier_rows vs. Drop-PC1 vs. Shuffled Control + Within-Model ceiling
+ Unseen-Answer accuracy + Dark-Memory recovery.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import os
STANFORD_ROOT = Path(os.environ.get("PLATOS_KEY_REPO", "../platos-key"))
sys.path.insert(0, str(STANFORD_ROOT / "src"))

from platos_key import Fact, PlatosKey, grade, load_facts, make_splits, render
from platos_key.data import answers_overlap, entity_key, fact_splits, unique_by_prefix
from platos_key.extract import TokenizerPrefixError, encode_prompt, get_decoder_layers, pad_id
from platos_key.maps import OutlierRowsError, check_fit_rows, drop_outlier_rows


MODELS_CFG = [
    # (short_name, hf_id, L_donor_42pct, L_recip_28pct, batch_size)
    ("mistral_7b_base", "mistralai/Mistral-7B-v0.3", 13, 9, 64),
    ("phi35_mini", "microsoft/Phi-3.5-mini-instruct", 13, 9, 64),
    ("olmoe_1b_7b", "allenai/OLMoE-1B-7B-0125-Instruct", 7, 5, 64),
    ("falcon_mamba_7b", "tiiuae/falcon-mamba-7b-instruct", 27, 18, 64),
]


def _load_hf(hf_id: str, dev: str):
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    mdl = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map=dev if dev == "cuda" else None,
        use_kernels=False,
    )
    if dev != "cuda":
        mdl = mdl.to(dev)
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    return mdl, tok


def _spec_stats(Z: torch.Tensor) -> Dict[str, float]:
    Zc = Z.to(dtype=torch.float64, device="cuda" if torch.cuda.is_available() else "cpu")
    Zc = Zc - Zc.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zc)
    e = (s ** 2).cpu().numpy()
    tot = float(max(e.sum(), 1e-300))
    cum = np.cumsum(e) / tot
    r90 = int(np.searchsorted(cum, 0.90) + 1)
    top1 = float(e[0] / tot)
    ratio12 = float(s[0].item() / max(s[1].item(), 1e-12)) if len(s) > 1 else 0.0
    return {"top1_var": round(top1, 6), "r90": r90, "s1_over_s2": round(ratio12, 3)}


def _fit_drop_pc1_pk(Z_a: torch.Tensor, Z_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop top-1 centered PC of Z_a, then exact Stanford PlatosKey (Eq. 1, float64)."""
    dev_l = "cuda" if torch.cuda.is_available() else "cpu"
    Xa = Z_a.to(dtype=torch.float64, device=dev_l)
    Yb = Z_b.to(dtype=torch.float64, device=dev_l)
    mu_a = Xa.mean(dim=0, keepdim=True)
    mu_b = Yb.mean(dim=0, keepdim=True)
    Xc = Xa - mu_a
    Yc = Yb - mu_b
    _, _, vh = torch.linalg.svd(Xc, full_matrices=False)
    v1 = vh[0:1, :]  # [1, d_a]
    Xw = Xc - (Xc @ v1.T) @ v1
    u, _, vh_p = torch.linalg.svd(Xw.T @ Yc, full_matrices=False)
    R = u @ vh_p
    s_rms = torch.linalg.norm(Yc) / torch.clamp(torch.linalg.norm(Xw), min=1e-12)
    return mu_a.cpu(), mu_b.cpu(), v1.cpu(), (s_rms * R).cpu()


def _apply_drop_pc1_pk(Z_q: torch.Tensor, mu_a: torch.Tensor, mu_b: torch.Tensor, v1: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    Xc = Z_q.to(dtype=torch.float64) - mu_a
    Xw = Xc - (Xc @ v1.T) @ v1
    return (Xw @ W + mu_b).to(dtype=torch.float32)


def _encode_facts_safe(tok, facts_list: Sequence[Fact]) -> Tuple[List[Any], List[int]]:
    encs, valid_idx = [], []
    for idx, f in enumerate(facts_list):
        try:
            encs.append(encode_prompt(tok, render(f)))
            valid_idx.append(idx)
        except (TokenizerPrefixError, Exception):
            pass
    return encs, valid_idx


def _extract_and_eval(
    mdl,
    tok,
    facts_list: Sequence[Fact],
    layers: Sequence[int],
    batch_size: int,
    max_new_tokens: int,
    dev: str,
) -> Dict[str, Any]:
    """Single-pass extraction of subj-last-token states at `layers` + greedy zero-shot evaluation."""
    encs, valid_idx = _encode_facts_safe(tok, facts_list)
    pid = pad_id(tok)
    blocks = get_decoder_layers(mdl)
    in_dev = next(mdl.parameters()).device

    # Sort by length for tight left-padding batches (huge speedup!)
    order = sorted(range(len(encs)), key=lambda i: len(encs[i].input_ids))
    n_tot = len(facts_list)
    d_model = int(getattr(mdl.config, "hidden_size", 0))
    Z_out = {li: torch.zeros((n_tot, d_model), dtype=torch.float32) for li in layers}
    ok_arr = [False] * n_tot
    valid_mask = [False] * n_tot
    for vi in valid_idx:
        valid_mask[vi] = True

    t_s = time.perf_counter()
    for st in range(0, len(order), batch_size):
        b_ord = order[st : st + batch_size]
        b_encs = [encs[i] for i in b_ord]
        b_orig = [valid_idx[i] for i in b_ord]
        max_len = max(len(e.input_ids) for e in b_encs)

        inp = torch.full((len(b_encs), max_len), pid, dtype=torch.long, device=in_dev)
        msk = torch.zeros((len(b_encs), max_len), dtype=torch.long, device=in_dev)
        abs_pos = []
        for bi, e in enumerate(b_encs):
            L = len(e.input_ids)
            pad_l = max_len - L
            inp[bi, pad_l:] = torch.tensor(e.input_ids, dtype=torch.long, device=in_dev)
            msk[bi, pad_l:] = 1
            abs_pos.append(pad_l + e.position("subj"))
        pos_t = torch.tensor(abs_pos, dtype=torch.long, device=in_dev)
        ar_t = torch.arange(len(b_encs), device=in_dev)

        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for li in layers:
            def _mk_hook(layer_id: int):
                def _hk(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if hs.shape[1] == max_len and layer_id not in captured:
                        captured[layer_id] = hs[ar_t.to(hs.device), pos_t.to(hs.device), :].detach().cpu().float()
                return _hk
            handles.append(blocks[li - 1].register_forward_hook(_mk_hook(li)))

        try:
            with torch.no_grad():
                gen = mdl.generate(
                    input_ids=inp,
                    attention_mask=msk,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pid,
                )
        finally:
            for h in handles:
                h.remove()

        for li in layers:
            Z_out[li][b_orig] = captured[li]
        for bi, orig_i in enumerate(b_orig):
            txt = tok.decode(gen[bi, max_len:], skip_special_tokens=True)
            txt = txt.split("\n")[0]
            ok_arr[orig_i] = bool(grade(txt, facts_list[orig_i]).correct)

    elapsed = round(time.perf_counter() - t_s, 1)
    n_ok = sum(ok_arr)
    print(f"    extracted {len(valid_idx)}/{n_tot} valid facts in {elapsed}s | zero-shot recall = {n_ok}/{n_tot} ({n_ok/max(n_tot,1)*100:.1f}%)", flush=True)
    return {"Z": Z_out, "ok": ok_arr, "valid": valid_mask, "elapsed_s": elapsed}


def _eval_swap_batch(
    mdl,
    tok,
    context_facts: Sequence[Fact],
    donor_facts: Sequence[Fact],
    patch_layer: int,
    patch_vecs: torch.Tensor,
    batch_size: int,
    max_new_tokens: int,
) -> Tuple[float, float, int]:
    """Patch `patch_vecs` at `context_facts` subj final token in `patch_layer` and grade against `donor_facts` (new) & `context_facts` (old)."""
    encs, valid_idx = _encode_facts_safe(tok, context_facts)
    if not valid_idx:
        return 0.0, 0.0, 0
    pid = pad_id(tok)
    blocks = get_decoder_layers(mdl)
    in_dev = next(mdl.parameters()).device

    order = sorted(range(len(encs)), key=lambda i: len(encs[i].input_ids))
    hit_new, hit_old = 0, 0
    for st in range(0, len(order), batch_size):
        b_ord = order[st : st + batch_size]
        b_encs = [encs[i] for i in b_ord]
        b_orig = [valid_idx[i] for i in b_ord]
        max_len = max(len(e.input_ids) for e in b_encs)

        inp = torch.full((len(b_encs), max_len), pid, dtype=torch.long, device=in_dev)
        msk = torch.zeros((len(b_encs), max_len), dtype=torch.long, device=in_dev)
        abs_pos = []
        for bi, e in enumerate(b_encs):
            L = len(e.input_ids)
            pad_l = max_len - L
            inp[bi, pad_l:] = torch.tensor(e.input_ids, dtype=torch.long, device=in_dev)
            msk[bi, pad_l:] = 1
            abs_pos.append(pad_l + e.position("subj"))
        pos_t = torch.tensor(abs_pos, dtype=torch.long, device=in_dev)
        ar_t = torch.arange(len(b_encs), device=in_dev)
        b_vecs = patch_vecs[b_orig].to(device=in_dev)

        patched_flag = [False]
        def _hk(_m, _in, out):
            hs = out[0] if isinstance(out, tuple) else out
            if hs.shape[1] == max_len and not patched_flag[0]:
                patched_flag[0] = True
                hs = hs.clone()
                hs[ar_t.to(hs.device), pos_t.to(hs.device), :] = b_vecs.to(device=hs.device, dtype=hs.dtype)
                return (hs,) + out[1:] if isinstance(out, tuple) else hs
            return out

        h = blocks[patch_layer - 1].register_forward_hook(_hk)
        try:
            with torch.no_grad():
                gen = mdl.generate(
                    input_ids=inp,
                    attention_mask=msk,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pid,
                )
        finally:
            h.remove()

        for bi, orig_i in enumerate(b_orig):
            txt = tok.decode(gen[bi, max_len:], skip_special_tokens=True).split("\n")[0]
            if grade(txt, donor_facts[orig_i]).correct:
                hit_new += 1
            if grade(txt, context_facts[orig_i]).correct:
                hit_old += 1

    n_ev = len(valid_idx)
    return round(hit_new / n_ev, 4), round(hit_old / n_ev, 4), n_ev


def _build_test_pairs(facts: Sequence[Fact], test_rows: Sequence[int], max_pairs: int, seed: int) -> List[Tuple[int, int]]:
    """Pair held-out test facts with same relation, different entity, non-overlapping answers (exact Stanford protocol)."""
    by_rel: Dict[str, List[int]] = defaultdict(list)
    for r in test_rows:
        by_rel[facts[r].relation].append(r)
    rng = random.Random(seed)
    pairs: List[Tuple[int, int]] = []
    for rel in sorted(by_rel.keys()):
        rows = list(by_rel[rel])
        if len(rows) < 2:
            continue
        cands = list(rows)
        rng.shuffle(cands)
        for d_r in rows:
            for c_r in cands:
                if d_r == c_r:
                    continue
                if entity_key(facts[d_r].subject) == entity_key(facts[c_r].subject):
                    continue
                if answers_overlap(facts[d_r], facts[c_r]):
                    continue
                pairs.append((d_r, c_r))
                break
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-facts", type=int, default=8800, help="Total facts from Stanford facts.jsonl (default: all 8800)")
    ap.add_argument("--max-test-pairs", type=int, default=300, help="Held-out test swap pairs per pair")
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", type=str, default="./stanford_cache")
    ap.add_argument("--json-out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    facts_path = STANFORD_ROOT / "data" / "facts.jsonl"
    facts = load_facts(facts_path)
    splits = fact_splits(facts_path) or make_splits(facts)
    if args.max_facts < len(facts):
        keep = set(random.Random(args.seed).sample(range(len(facts)), args.max_facts))
        splits = {k: [i for i in v if i in keep] for k, v in splits.items()}

    train_rows = splits["train"]
    test_rows = splits["test"]
    eval_rows = train_rows + test_rows
    pos_of = {r: i for i, r in enumerate(eval_rows)}
    sub_facts = [facts[r] for r in eval_rows]
    print(f"[STANFORD-BENCH] Loaded {len(facts)} total facts | train={len(train_rows)}, test={len(test_rows)}, eval={len(eval_rows)}", flush=True)

    # Phase 1: Extract hidden states (both 42% donor layer and 28% recipient layer) + zero-shot recall for all 4 models
    cache: Dict[str, Dict[str, Any]] = {}
    for m_name, hf_id, ld, lr, bs in MODELS_CFG:
        cfile = cache_dir / f"{m_name}_n{args.max_facts}_t{args.max_new_tokens}.pt"
        if cfile.exists():
            print(f"\n[CACHE-HIT] Loading {m_name} from {cfile}...", flush=True)
            cache[m_name] = torch.load(cfile, weights_only=False)
            continue
        print(f"\n[EXTRACT] {m_name} ({hf_id}, L_donor={ld}, L_recip={lr})...", flush=True)
        mdl, tok = _load_hf(hf_id, "cuda")
        try:
            res = _extract_and_eval(mdl, tok, sub_facts, [ld, lr], bs, args.max_new_tokens, "cuda")
            ok_tr = [res["ok"][pos_of[r]] for r in train_rows]
            ok_te = [res["ok"][pos_of[r]] for r in test_rows]
            # Spectral stats on recalled train facts (Stanford's exact fit pool!)
            rec_tr_pos = [pos_of[r] for r in train_rows if res["ok"][pos_of[r]] and res["valid"][pos_of[r]]]
            Z_d_rec = res["Z"][ld][rec_tr_pos]
            Z_r_rec = res["Z"][lr][rec_tr_pos]
            spec_d = _spec_stats(Z_d_rec)
            spec_r = _spec_stats(Z_r_rec)
            chk_d = check_fit_rows(Z_d_rec, name=f"{m_name}_L{ld}", strict=False)
            chk_r = check_fit_rows(Z_r_rec, name=f"{m_name}_L{lr}", strict=False)
            print(f"    train_recall={sum(ok_tr)}/{len(ok_tr)} ({sum(ok_tr)/len(ok_tr)*100:.1f}%) | test_recall={sum(ok_te)}/{len(ok_te)} ({sum(ok_te)/len(ok_te)*100:.1f}%)", flush=True)
            print(f"    L{ld} spec={spec_d} flagged={chk_d['n_flagged']}/{chk_d['n']} (max_ratio={chk_d['max_over_median_norm']:.1f})", flush=True)
            print(f"    L{lr} spec={spec_r} flagged={chk_r['n_flagged']}/{chk_r['n']} (max_ratio={chk_r['max_over_median_norm']:.1f})", flush=True)
            entry = {
                "hf_id": hf_id,
                "L_d": ld,
                "L_r": lr,
                "bs": bs,
                "Z": res["Z"],
                "ok": res["ok"],
                "valid": res["valid"],
                "train_recall": round(sum(ok_tr) / len(ok_tr), 4),
                "test_recall": round(sum(ok_te) / len(ok_te), 4),
                "n_train_recalled": sum(ok_tr),
                "n_test_recalled": sum(ok_te),
                "spec_donor": spec_d,
                "spec_recip": spec_r,
                "stanford_check_donor": {k: v for k, v in chk_d.items() if k != "flagged_rows"},
                "stanford_check_recip": {k: v for k, v in chk_r.items() if k != "flagged_rows"},
            }
            torch.save(entry, cfile)
            cache[m_name] = entry
        finally:
            del mdl, tok
            gc.collect()
            torch.cuda.empty_cache()

    # Phase 2: Evaluate targeted pairs grouped by RECIPIENT (loads each recipient only ONCE!)
    # Pairs: (donor_name, recip_name)
    eval_plan: Dict[str, List[str]] = {
        "mistral_7b_base": ["mistral_7b_base", "phi35_mini", "olmoe_1b_7b", "falcon_mamba_7b"],
        "falcon_mamba_7b": ["falcon_mamba_7b", "mistral_7b_base"],
        "olmoe_1b_7b": ["olmoe_1b_7b", "mistral_7b_base"],
        "phi35_mini": ["phi35_mini", "mistral_7b_base"],
    }

    pair_results: Dict[str, Dict[str, Any]] = {}
    dark_memory_results: Dict[str, Dict[str, Any]] = {}

    for r_name, donors in eval_plan.items():
        rc = cache[r_name]
        L_r = rc["L_r"]
        print(f"\n[RECIP-EVAL] Loading recipient {r_name} ({rc['hf_id']}, L_r={L_r})...", flush=True)
        mdl_r, tok_r = _load_hf(rc["hf_id"], "cuda")
        try:
            for d_name in donors:
                dc = cache[d_name]
                L_d = dc["L_d"]
                pair_key = f"{d_name}_to_{r_name}"

                # Shared train & test facts recalled by BOTH donor and recipient
                tr_both = unique_by_prefix(
                    facts,
                    [r for r in train_rows if dc["ok"][pos_of[r]] and rc["ok"][pos_of[r]] and dc["valid"][pos_of[r]] and rc["valid"][pos_of[r]]],
                )
                te_both = [r for r in test_rows if dc["ok"][pos_of[r]] and rc["ok"][pos_of[r]] and dc["valid"][pos_of[r]] and rc["valid"][pos_of[r]]]
                te_pairs = _build_test_pairs(facts, te_both, args.max_test_pairs, args.seed)

                if len(tr_both) < 50 or len(te_pairs) < 20:
                    print(f"  [SKIP {pair_key}] tr_both={len(tr_both)}, te_pairs={len(te_pairs)}", flush=True)
                    continue

                d_facts = [facts[d_r] for d_r, _ in te_pairs]
                c_facts = [facts[c_r] for _, c_r in te_pairs]
                d_te_pos = [pos_of[d_r] for d_r, _ in te_pairs]

                # Track which test donor answers NEVER appeared in tr_both (exact Stanford unseen-answer check!)
                seen_tr_ans = {facts[r].object.strip().lower() for r in tr_both}
                unseen_mask = [facts[d_r].object.strip().lower() not in seen_tr_ans for d_r, _ in te_pairs]

                if d_name == r_name:
                    # Within-model ceiling Acc(B -> B) using recipient's own L_r state!
                    V_self = rc["Z"][L_r][d_te_pos]
                    acc_self, old_self, n_ev = _eval_swap_batch(mdl_r, tok_r, c_facts, d_facts, L_r, V_self, rc["bs"], args.max_new_tokens)
                    row = {
                        "donor": d_name, "recipient": r_name, "L_d": L_r, "L_r": L_r,
                        "n_train_both": len(tr_both), "n_test_pairs": n_ev,
                        "within_model_acc": acc_self, "old_answer_rate": old_self,
                    }
                    pair_results[pair_key] = row
                    print(f"  [WITHIN {pair_key}] acc={acc_self*100:5.1f}% (old={old_self*100:4.1f}%, n={n_ev}, tr={len(tr_both)})", flush=True)
                    continue

                Z_a_tr = dc["Z"][L_d][[pos_of[r] for r in tr_both]]
                Z_b_tr = rc["Z"][L_r][[pos_of[r] for r in tr_both]]
                Z_a_te = dc["Z"][L_d][d_te_pos]

                # 1. Raw Stanford PlatosKey (exact Eq. 1)
                pk_raw = PlatosKey().fit(Z_a_tr, Z_b_tr)
                V_raw = pk_raw.transform(Z_a_te).float()
                acc_raw, old_raw, n_ev = _eval_swap_batch(mdl_r, tok_r, c_facts, d_facts, L_r, V_raw, rc["bs"], args.max_new_tokens)

                # 2. Stanford official drop_outlier_rows + PlatosKey
                drop_rows_info: Dict[str, Any] = {}
                try:
                    keep_idx, d_meta = drop_outlier_rows(Z_a_tr, Z_b_tr, name=pair_key)
                    pk_dr = PlatosKey().fit(Z_a_tr[keep_idx], Z_b_tr[keep_idx])
                    V_dr = pk_dr.transform(Z_a_te).float()
                    acc_dr, old_dr, _ = _eval_swap_batch(mdl_r, tok_r, c_facts, d_facts, L_r, V_dr, rc["bs"], args.max_new_tokens)
                    drop_rows_info = {"status": "ok", "n_dropped": d_meta["n_dropped"], "acc": acc_dr, "old": old_dr}
                except OutlierRowsError as exc:
                    drop_rows_info = {"status": "OutlierRowsError", "msg": str(exc)}

                # 3. Drop-PC1 + PlatosKey
                mu_a, mu_b, v1, W_pc1 = _fit_drop_pc1_pk(Z_a_tr, Z_b_tr)
                V_pc1 = _apply_drop_pc1_pk(Z_a_te, mu_a, mu_b, v1, W_pc1)
                acc_pc1, old_pc1, _ = _eval_swap_batch(mdl_r, tok_r, c_facts, d_facts, L_r, V_pc1, rc["bs"], args.max_new_tokens)

                # Unseen-answer subset accuracy for best of raw / drop-pc1
                V_best = V_pc1 if acc_pc1 >= acc_raw else V_raw
                unseen_idx = [i for i, flag in enumerate(unseen_mask) if flag]
                acc_unseen = None
                if len(unseen_idx) >= 10:
                    acc_unseen, _, n_unseen = _eval_swap_batch(
                        mdl_r, tok_r,
                        [c_facts[i] for i in unseen_idx],
                        [d_facts[i] for i in unseen_idx],
                        L_r, V_best[unseen_idx], rc["bs"], args.max_new_tokens,
                    )
                else:
                    n_unseen = len(unseen_idx)

                # 4. Shuffled-donor negative control
                perm = torch.randperm(Z_a_tr.shape[0], generator=torch.Generator().manual_seed(args.seed))
                pk_shuf = PlatosKey().fit(Z_a_tr[perm], Z_b_tr)
                V_shuf = pk_shuf.transform(Z_a_te).float()
                acc_shuf, old_shuf, _ = _eval_swap_batch(mdl_r, tok_r, c_facts, d_facts, L_r, V_shuf, rc["bs"], args.max_new_tokens)

                self_key = f"{r_name}_to_{r_name}"
                within_acc = pair_results.get(self_key, {}).get("within_model_acc", 0.0)
                best_acc = max(acc_raw, acc_pc1)
                ret = round(best_acc / within_acc, 4) if within_acc > 0 else 0.0

                row = {
                    "donor": d_name, "recipient": r_name, "L_d": L_d, "L_r": L_r,
                    "n_train_both": len(tr_both), "n_test_pairs": n_ev,
                    "raw_platos_key_acc": acc_raw, "raw_old": old_raw,
                    "stanford_drop_rows": drop_rows_info,
                    "drop_pc1_acc": acc_pc1, "drop_pc1_old": old_pc1,
                    "shuffled_ctrl_acc": acc_shuf,
                    "within_model_acc": within_acc,
                    "retention_best_over_within": ret,
                    "unseen_answer_acc": acc_unseen, "n_unseen_answers": n_unseen,
                }
                pair_results[pair_key] = row
                dr_s = f"{drop_rows_info['acc']*100:4.1f}% (drop={drop_rows_info['n_dropped']})" if drop_rows_info.get("status") == "ok" else "OutlierRowsError"
                print(
                    f"  [PAIR {pair_key:32s}] raw={acc_raw*100:5.1f}% | drop_rows={dr_s} | Drop-PC1={acc_pc1*100:5.1f}% | shuf={acc_shuf*100:4.1f}% | within={within_acc*100:5.1f}% -> ret={ret*100:5.1f}% | unseen={acc_unseen}",
                    flush=True,
                )

                # Bonus: Real n>d Missed-Fact Recovery (both into Mistral AND into Falcon-Mamba/OLMoE/Phi-3.5!)
                if (r_name == "mistral_7b_base" and d_name in ("falcon_mamba_7b", "phi35_mini", "olmoe_1b_7b")) or (d_name == "mistral_7b_base" and r_name in ("falcon_mamba_7b", "olmoe_1b_7b", "phi35_mini")):
                    miss_rows = [
                        r for r in test_rows
                        if dc["ok"][pos_of[r]] and (not rc["ok"][pos_of[r]]) and dc["valid"][pos_of[r]] and rc["valid"][pos_of[r]]
                    ]
                    if len(miss_rows) >= 15:
                        m_facts = [facts[r] for r in miss_rows]
                        Z_m_a = dc["Z"][L_d][[pos_of[r] for r in miss_rows]]
                        V_m_best = _apply_drop_pc1_pk(Z_m_a, mu_a, mu_b, v1, W_pc1) if acc_pc1 >= acc_raw else pk_raw.transform(Z_m_a).float()
                        V_m_shuf = pk_shuf.transform(Z_m_a).float()
                        rec_rate, _, n_m = _eval_swap_batch(mdl_r, tok_r, m_facts, m_facts, L_r, V_m_best, rc["bs"], args.max_new_tokens)
                        rec_shuf, _, _ = _eval_swap_batch(mdl_r, tok_r, m_facts, m_facts, L_r, V_m_shuf, rc["bs"], args.max_new_tokens)
                        dark_memory_results[pair_key] = {
                            "n_recip_missed_donor_known": n_m,
                            "recovery_rate": rec_rate,
                            "shuffled_ctrl_rate": rec_shuf,
                            "gain_pp": round((rec_rate - rec_shuf) * 100.0, 1),
                        }
                        print(f"    [MISSED-FACT RECOVERY {pair_key}] {rec_rate*100:5.1f}% vs. shuf {rec_shuf*100:4.1f}% (n={n_m})", flush=True)
        finally:
            del mdl_r, tok_r
            gc.collect()
            torch.cuda.empty_cache()

    summary = {
        "benchmark": "Stanford_Official_8800_Wikidata_Facts_Check",
        "source_repo": "HazyResearch/platos-key",
        "max_facts": args.max_facts,
        "max_test_pairs": args.max_test_pairs,
        "seed": args.seed,
        "models": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("Z", "ok", "valid")}
            for k, v in cache.items()
        },
        "pairs": pair_results,
        "missed_fact_recovery": dark_memory_results,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {args.json_out} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
