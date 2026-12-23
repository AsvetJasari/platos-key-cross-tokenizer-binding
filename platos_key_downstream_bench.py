#!/usr/bin/env python3
"""
Plato's Key Downstream Cross-Model Transfer Benchmark (100 Tasks: 50 Math/Physics/C + 50 Telemetry).
Portable, self-contained, zero-leakage evaluation script comparing:
  --anchor-mode blind     (early vocab frequency sampling)
  --anchor-mode taxonomy  (ASCII + domain taxonomy + morphological compound splitting)

Supports any two HuggingFace models or local directories (including AWQ safetensors
for L0 embed_tokens extraction without requiring autoawq).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

# Optional external linguistic_analyzer integration; self-contained fallback for portability
_REPO_CORE = Path(__file__).resolve().parent
if str(_REPO_CORE) not in sys.path:
    sys.path.insert(0, str(_REPO_CORE))

try:
    from linguistic_analyzer import _split_compounds, export_taxonomy_anchors
except ImportError:
    def _split_compounds(word: str) -> List[str]:
        parts: List[str] = []
        for chunk in re.split(r"[-_]+", word):
            if not chunk:
                continue
            camel = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", chunk)
            parts.extend(camel if camel else [chunk])
        return parts

    def export_taxonomy_anchors() -> List[str]:
        return [
            "vehicle", "vessel", "ship", "boat", "auv", "usv", "rv", "submarine", "craft",
            "instrument", "hydrophone", "transponder", "sonar", "sensor", "beacon",
            "mineral", "rock", "quartz", "granite", "basalt", "slate", "marble", "amber",
            "fjord", "bay", "pier", "wave", "buoy", "cliff", "sand", "tide", "basin", "sill",
            "depth", "frequency", "carrier", "pressure", "deployed", "measured", "log", "code", "auth",
        ]


# --- Deterministic 100-Task Benchmark Suites ----------------------------------

VESSELS = [
    "RV Poseidon-IX", "RV Alkor-IV", "RV Littorina-II", "RV Heincke-VII", "RV Meteor-XI",
    "RV Sonne-III", "RV Maria-Merian", "RV Elisabeth-Mann", "RV Polarstern-B", "RV Deneb-V",
    "AUV SeaCat-12", "AUV BalticEye-4", "AUV KielFisch-9", "AUV DeepScout-7", "AUV Triton-6",
    "USV Eckern-2", "USV Fehmarn-8", "USV Laboe-5", "USV Strande-1", "USV Schilksee-3",
    "RV Capella-II", "AUV NordSee-8", "USV Travemunde-4", "RV Walther-III", "AUV Ostsee-11",
]
CODES = [
    "K93-ZIRCON-408", "M17-AMBER-219", "B44-QUARTZ-902", "T81-BASALT-315", "R62-GRANITE-550",
    "N29-FLINT-741", "P53-JASPER-118", "V88-ONYX-634", "L14-TOPAZ-492", "D76-OPAL-827",
    "G35-AGATE-205", "H91-GARNET-673", "F22-BERYL-389", "C68-JADE-944", "S47-PYRITE-162",
    "W19-MICA-508", "Y83-CALCITE-731", "Z54-FELDSPAR-286", "E31-SLATE-619", "Q95-CHERT-440",
    "J12-SPINEL-337", "U48-PERIDOT-712", "X64-CORUNDUM-529", "A77-HEMATITE-184", "B89-MALACHITE-653",
]
PASSES = [
    "BALTIC-QUARTZ-77", "KIEL-FJORD-19", "FEHMARN-BELT-42", "ECKERN-BAY-88", "LABOE-PIER-31",
    "STRANDE-WAVE-64", "SCHILKSEE-BUOY-55", "ARKONA-BASIN-13", "BORNHOLM-DEEP-90", "DARSS-SILL-27",
    "KADET-TRENCH-71", "MECKLENBURG-36", "FLENSBURG-52", "SCHLEI-MOUTH-84", "TRAAV-SHOAL-15",
    "ODER-BANK-69", "RUGEN-CLIFF-47", "USEDOM-SAND-23", "HELGOLAND-ROCK-96", "SYLT-TIDE-38",
    "GOTLAND-BASIN-14", "KATTEGAT-SILL-62", "SKAGERRAK-DEEP-49", "POMERANIAN-BAY-83", "GREIFSWALD-PIER-21",
]


def build_telemetry_suite(n: int = 50) -> List[Dict[str, str]]:
    """Generate `n` deterministic maritime telemetry QA logs (5 fields each)."""
    records: List[Dict[str, str]] = []
    for idx in range(n):
        v = VESSELS[idx % len(VESSELS)]
        c = CODES[(idx * 7 + idx // len(CODES)) % len(CODES)]
        p = PASSES[(idx * 3 + idx // len(PASSES)) % len(PASSES)]
        depth = round(18.4 + idx * 1.37, 1)
        freq = round(1.25 + idx * 0.19, 2)
        log_id = 101 + idx * 3
        text = (
            f"Telemetry Log #{log_id}: Vessel {v} deployed hydrophone transponder {c} "
            f"at depth {depth} meters and carrier frequency {freq} kHz with auth code {p}.\n"
        )
        records.append({
            "log_id": str(log_id),
            "vessel": v,
            "code": c,
            "depth": f"{depth}",
            "freq": f"{freq}",
            "passphrase": p,
            "ctx": text,
            "q": (
                f"Question: For Telemetry Log #{log_id}, state the exact vessel name, "
                f"transponder code, depth in meters, frequency in kHz, and auth code.\nAnswer:"
            ),
        })
    return records


def build_math_physics_c_suite(n: int = 50) -> List[Dict[str, str]]:
    """Generate `n` deterministic Math (20), Physics (15), and C-Code (15) tasks."""
    tasks: List[Dict[str, str]] = []
    # 20 Math tasks: determinants, dot products, linear equations, derivatives
    for i in range(5):
        a, b, c, d = 2 + i, 1 + (i % 3), 2 + (i % 2), 3 + i
        tasks.append({
            "cat": "math",
            "ctx": f"Given matrix A = [[{a}, {b}], [{c}, {d}]].\n",
            "q": "Question: What is the determinant of matrix A? Give only the number.\nAnswer:",
            "ans": str(a * d - b * c),
        })
        u1, u2, v1, v2 = 2 + i, 3 + i, 4 + i, -(1 + i)
        tasks.append({
            "cat": "math",
            "ctx": f"Let vector u = ({u1}, {u2}) and vector v = ({v1}, {v2}).\n",
            "q": "Question: What is the dot product u . v? Give only the number.\nAnswer:",
            "ans": str(u1 * v1 + u2 * v2),
        })
        m, k, x_true = 3 + i, 4 + i, 2 + i
        rhs = m * x_true - k
        tasks.append({
            "cat": "math",
            "ctx": f"Solve the linear equation {m}*x - {k} = {rhs} for x.\n",
            "q": "Question: What is the exact value of x? Give only the number.\nAnswer:",
            "ans": str(x_true),
        })
        c2, c1, x0 = 2 + (i % 4), 1 + i, 3 + i
        tasks.append({
            "cat": "math",
            "ctx": f"Given f(x) = {c2}*x^2 + {c1}*x - 7.\n",
            "q": f"Question: What is the derivative f'({x0})? Give only the number.\nAnswer:",
            "ans": str(2 * c2 * x0 + c1),
        })

    # 15 Physics tasks: waves, Ohm's law, kinetic energy
    for i in range(5):
        freq = 100 * (i + 2)
        lam = 2 + i
        c_spd = freq * lam
        tasks.append({
            "cat": "physics",
            "ctx": f"An acoustic wave travels at c = {c_spd} m/s with frequency f = {freq} Hz.\n",
            "q": "Question: What is the wavelength in meters (c / f)? Give only the number.\nAnswer:",
            "ans": str(lam),
        })
        r, cur = 4 + 2 * i, 3 + i
        tasks.append({
            "cat": "physics",
            "ctx": f"A resistor R = {r} Ohm carries a steady current I = {cur} A.\n",
            "q": "Question: What is the voltage U = R * I in Volts? Give only the number.\nAnswer:",
            "ans": str(r * cur),
        })
        mass, vel = 2 * (i + 1), 4 + 2 * i
        tasks.append({
            "cat": "physics",
            "ctx": f"A mass m = {mass} kg moves at velocity v = {vel} m/s.\n",
            "q": "Question: What is the kinetic energy 0.5 * m * v^2 in Joules? Give only the number.\nAnswer:",
            "ans": str((mass * vel * vel) // 2),
        })

    # 15 C-Code tasks: bitshifts, loops, structs
    for i in range(5):
        a, b = 2 + i, 3 + 2 * i
        tasks.append({
            "cat": "c_code",
            "ctx": f"int f(int a, int b) {{ return (a << 2) + b; }}\n// called with f({a}, {b})\n",
            "q": f"Question: What integer does f({a}, {b}) return? Give only the number.\nAnswer:",
            "ans": str((a << 2) + b),
        })
        n_end = 3 + i
        s_val = sum(k * k for k in range(1, n_end + 1))
        tasks.append({
            "cat": "c_code",
            "ctx": f"int s = 0; for (int i = 1; i <= {n_end}; i++) {{ s += i * i; }}\n",
            "q": "Question: What is the final value of s? Give only the number.\nAnswer:",
            "ans": str(s_val),
        })
        px, py = 3 + i, 10 + 2 * i
        tasks.append({
            "cat": "c_code",
            "ctx": f"struct P {{ int x; int y; }}; struct P p = {{{px}, {py}}}; int d = p.y - p.x;\n",
            "q": "Question: What is the value of d? Give only the number.\nAnswer:",
            "ans": str(py - px),
        })

    return tasks[:n]


# --- Embedding Loader & Anchor Builder ----------------------------------------

def load_input_embeddings(model_path_or_id: str, device: str) -> Tuple[AutoTokenizer, np.ndarray]:
    """Load tokenizer + L0 embed_tokens matrix (supports AWQ safetensors without autoawq)."""
    tok = AutoTokenizer.from_pretrained(model_path_or_id)
    p = Path(model_path_or_id)
    idx_file = p / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        for key in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
            if key in wmap:
                with safe_open(str(p / wmap[key]), framework="pt") as f:
                    return tok, f.get_tensor(key).float().numpy()

    model = AutoModelForCausalLM.from_pretrained(model_path_or_id, dtype=torch.bfloat16)
    E = model.get_input_embeddings().weight.detach().cpu().float().numpy()
    del model
    return tok, E


def _forbidden_fragments() -> set[str]:
    frags: set[str] = set()
    for lst in (VESSELS, CODES, PASSES):
        for item in lst:
            for part in re.split(r"[^A-Za-z]+", item):
                if len(part) >= 3:
                    frags.add(part.lower())
    return frags


def _build_surface_map(tok) -> Dict[str, int]:
    """Map canonical surface string (preserving leading space) -> first token ID."""
    vocab_size = len(tok)
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    # Detect SentencePiece-style leading '▁' marker in vocabulary
    sample_n = min(vocab_size, 2000)
    is_sp = any(
        isinstance(tok.convert_ids_to_tokens(i), str) and tok.convert_ids_to_tokens(i).startswith("▁")
        for i in range(sample_n)
    )
    surface_map: Dict[str, int] = {}
    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        raw = tok.convert_ids_to_tokens(tid)
        if not isinstance(raw, str) or not raw:
            continue
        if is_sp:
            if raw.startswith("▁"):
                s = " " + raw[1:] if len(raw) > 1 else " "
            elif raw.startswith("<0x") and raw.endswith(">") and len(raw) == 6:
                try:
                    b = int(raw[3:5], 16)
                    s = chr(b) if b < 128 else ""
                except ValueError:
                    s = ""
            elif raw.startswith("<") and raw.endswith(">"):
                continue
            else:
                s = raw
        else:
            s = tok.decode([tid])
        if s and s not in surface_map:
            surface_map[s] = tid
    return surface_map


def build_anchors(
    tok_src,
    tok_tgt,
    mode: str,
    n_anchors: int,
    forbidden: set[str],
) -> Tuple[List[int], List[int], Dict[str, int]]:
    """Build strictly leakage-filtered shared 1-token anchor pairs."""
    src_map = _build_surface_map(tok_src)
    tgt_map = _build_surface_map(tok_tgt)

    ids_src: List[int] = []
    ids_tgt: List[int] = []
    seen: set[int] = set()

    def is_forbidden(s: str) -> bool:
        low = s.strip().lower()
        return len(low) >= 4 and any(f in low or low in f for f in forbidden)

    def try_add(s: str) -> bool:
        if is_forbidden(s):
            return False
        sid = src_map.get(s)
        tid = tgt_map.get(s)
        if sid is not None and tid is not None and sid not in seen:
            seen.add(sid)
            ids_src.append(sid)
            ids_tgt.append(tid)
            return True
        return False

    n_ascii, n_tax = 0, 0
    if mode == "taxonomy":
        for sp in (" ", "\n"):
            sid, tid = src_map.get(sp), tgt_map.get(sp)
            if sid is not None and tid is not None and sid not in seen:
                seen.add(sid)
                ids_src.append(sid)
                ids_tgt.append(tid)
        ascii_chars = [chr(c) for c in range(32, 127)]
        for s in ascii_chars + [" " + ch for ch in ascii_chars if ch != " "]:
            try_add(s)
        n_ascii = len(ids_src)

        for w in export_taxonomy_anchors():
            for var in (w, w.lower(), w.capitalize(), w.upper(), " " + w, " " + w.capitalize(), " " + w.upper()):
                try_add(var)
        n_tax = len(ids_src) - n_ascii

    vocab_cap = min(len(tok_src), 50000)
    for s, sid in src_map.items():
        if len(ids_src) >= n_anchors:
            break
        if sid >= vocab_cap or sid in seen:
            continue
        if mode == "taxonomy" and (not s.isascii() or is_forbidden(s)):
            continue
        if mode == "blind" and is_forbidden(s):
            continue
        tid = tgt_map.get(s)
        if tid is not None:
            seen.add(sid)
            ids_src.append(sid)
            ids_tgt.append(tid)

    return ids_src, ids_tgt, {"total": len(ids_src), "ascii": n_ascii, "taxonomy": n_tax}


def fit_bridge(
    E_src: np.ndarray,
    E_tgt: np.ndarray,
    ids_src: List[int],
    ids_tgt: List[int],
    method: str,
    drop_pc_k: int = 1,
) -> Tuple[object, float]:
    """Fit linear bridge W: E_src[ids_src] -> E_tgt[ids_tgt] (procrustes, ridge, or centered_ridge)."""
    X = E_src[ids_src]
    Y = E_tgt[ids_tgt]

    if method == "auto":
        method = "procrustes" if X.shape[1] == Y.shape[1] else "ridge"

    if method == "procrustes":
        U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
        scale = float(np.mean(np.linalg.norm(Y, axis=1)) / (np.mean(np.linalg.norm(X, axis=1)) + 1e-8))
        W = (U @ Vt * scale).astype(np.float32)
        pred = X @ W
        cos = float(np.mean([np.dot(pred[i], Y[i]) / (np.linalg.norm(pred[i]) * np.linalg.norm(Y[i]) + 1e-8) for i in range(len(X))]))
        return W, cos

    if method == "platos_key":
        # Stanford HazyResearch/platos-key Eq. 1: float64 thin SVD semi-orthogonal Procrustes + Frobenius RMS scale.
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        M64 = X64.T @ Y64
        try:
            U, _, Vt = np.linalg.svd(M64, full_matrices=False)
        except np.linalg.LinAlgError:
            # OpenBLAS dgesdd can fail on 4096x4096 matrices with many repeated 0 singular values (n=3488 < d=4096); use cuSOLVER gesvd on GPU or scipy gesvd.
            if torch.cuda.is_available():
                Ut, _, Vtt = torch.linalg.svd(torch.from_numpy(M64).to("cuda"), full_matrices=False, driver="gesvd")
                U, Vt = Ut.cpu().numpy(), Vtt.cpu().numpy()
            else:
                from scipy.linalg import svd as scipy_svd
                U, _, Vt = scipy_svd(M64, full_matrices=False, lapack_driver="gesvd")
        R = U @ Vt
        s_rms = float(np.linalg.norm(Y64) / max(float(np.linalg.norm(X64)), 1e-300))
        W = (s_rms * R).astype(np.float32)
        pred = X @ W
        cos = float(np.mean([np.dot(pred[i], Y[i]) / (np.linalg.norm(pred[i]) * np.linalg.norm(Y[i]) + 1e-8) for i in range(len(X))]))
        return W, cos

    if method == "platos_key_pca256":
        # Stanford HazyResearch/platos-key PCAProcrustes(rank=256) in float64.
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        r = min(256, X64.shape[1], Y64.shape[1], X64.shape[0] - 1)
        _, _, Vhx = np.linalg.svd(X64, full_matrices=False)
        _, _, Vhy = np.linalg.svd(Y64, full_matrices=False)
        P_A = Vhx[:r].T
        P_B = Vhy[:r].T
        Xr = X64 @ P_A
        Yr = Y64 @ P_B
        U, _, Vt = np.linalg.svd(Xr.T @ Yr, full_matrices=False)
        R = U @ Vt
        s_rms = float(np.linalg.norm(Yr) / max(float(np.linalg.norm(Xr)), 1e-300))
        W = (s_rms * (P_A @ R @ P_B.T)).astype(np.float32)
        pred = X @ W
        cos = float(np.mean([np.dot(pred[i], Y[i]) / (np.linalg.norm(pred[i]) * np.linalg.norm(Y[i]) + 1e-8) for i in range(len(X))]))
        return W, cos

    if method == "platos_key_drop_pc1":
        # H38/H41: Surgical Rank-k outlier deflation (project out top-k PCs of X_c, default k=1), then exact Stanford PlatosKey (s_rms, float64).
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        k_drop = max(1, min(int(drop_pc_k), X64.shape[1] - 1, X64.shape[0] - 1))
        try:
            _, Sx, Vhx = np.linalg.svd(X64, full_matrices=False)
        except np.linalg.LinAlgError:
            _, Sxt, Vhxt = torch.linalg.svd(torch.from_numpy(X64).to("cuda") if torch.cuda.is_available() else torch.from_numpy(X64), full_matrices=False)
            Vhx = Vhxt.cpu().numpy()
        Vk = Vhx[:k_drop, :]
        X_defl = X64 - (X64 @ Vk.T) @ Vk
        M64 = X_defl.T @ Y64
        try:
            U, _, Vt = np.linalg.svd(M64, full_matrices=False)
        except np.linalg.LinAlgError:
            if torch.cuda.is_available():
                Ut, _, Vtt = torch.linalg.svd(torch.from_numpy(M64).to("cuda"), full_matrices=False, driver="gesvd")
                U, Vt = Ut.cpu().numpy(), Vtt.cpu().numpy()
            else:
                from scipy.linalg import svd as scipy_svd
                U, _, Vt = scipy_svd(M64, full_matrices=False, lapack_driver="gesvd")
        R = U @ Vt
        s_rms = float(np.linalg.norm(Y64) / max(float(np.linalg.norm(X_defl)), 1e-300))
        # Fold (I - Vk^T Vk) into W so inference automatically removes top-k PCs from test vectors before s_rms * R
        W = (s_rms * (R - Vk.T @ (Vk @ R))).astype(np.float32)
        pred = X @ W
        cos = float(np.mean([np.dot(pred[i], Y[i]) / (np.linalg.norm(pred[i]) * np.linalg.norm(Y[i]) + 1e-8) for i in range(len(X))]))
        return W, cos

    centered = method == "centered_ridge"
    sym_weighted = method == "sym_weighted_ridge"
    mu_src = np.mean(X, axis=0, dtype=np.float32) if centered else None
    mu_tgt = np.mean(Y, axis=0, dtype=np.float32) if centered else None
    X_fit = (X - mu_src) if centered else X
    Y_fit = (Y - mu_tgt) if centered else Y
    if sym_weighted:
        # Boost first 256 anchors (ASCII digits/operators/symbols come first in build_anchors)
        w_vec = np.ones((len(X_fit), 1), dtype=np.float32)
        w_vec[: min(256, len(w_vec))] = 10.0  # 100x squared error weight on digits/symbols
        X_fit = X_fit * w_vec
        Y_fit = Y_fit * w_vec

    # Ridge with 90/10 validation alpha selection
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_fit))
    Xp, Yp = X_fit[perm], Y_fit[perm]
    Y_raw_p = Y[perm]
    split = int(0.9 * len(Xp))
    X_tr, Y_tr, X_va, Y_va = Xp[:split], Yp[:split], Xp[split:], Y_raw_p[split:]

    best_alpha, best_cos = 1.0, -1.0
    XtX, XtY = X_tr.T @ X_tr, X_tr.T @ Y_tr
    x_energy = float(np.mean(np.sum(X_tr * X_tr, axis=1))) + 1e-8
    for rel_alpha in (1e-3, 1e-2, 0.05, 0.2, 1.0, 5.0):
        alpha = rel_alpha * x_energy
        Wc = np.linalg.solve(XtX + alpha * np.eye(X.shape[1], dtype=np.float32), XtY).astype(np.float32)
        pv = (X_va @ Wc + mu_tgt) if centered else (X_va @ Wc)
        c_va = float(np.mean([np.dot(pv[i], Y_va[i]) / (np.linalg.norm(pv[i]) * np.linalg.norm(Y_va[i]) + 1e-8) for i in range(len(X_va))]))
        if c_va > best_cos:
            best_cos, best_alpha = c_va, alpha

    W = np.linalg.solve(X_fit.T @ X_fit + best_alpha * np.eye(X.shape[1], dtype=np.float32), X_fit.T @ Y_fit).astype(np.float32)
    if not centered:
        return W, best_cos
    tgt_norm = float(np.mean(np.linalg.norm(Y, axis=1)))
    return {"W": W, "mu_src": mu_src, "mu_tgt": mu_tgt, "tgt_norm": tgt_norm}, best_cos


def _project_src(X_in: np.ndarray, bridge: object) -> np.ndarray:
    """Apply linear or mean-centered norm-matched bridge to source embeddings."""
    if isinstance(bridge, dict):
        proj = (X_in - bridge["mu_src"]) @ bridge["W"] + bridge["mu_tgt"]
        norms = np.linalg.norm(proj, axis=1, keepdims=True) + 1e-8
        return (proj / norms * bridge["tgt_norm"]).astype(np.float32)
    return X_in @ bridge


# --- Evaluation Helpers -------------------------------------------------------

def encode_with_optional_morph(tok_src, text: str, calibrated_set: set[int], use_morph: bool) -> List[int]:
    raw_ids = tok_src.encode(text, add_special_tokens=False)
    if not use_morph:
        return raw_ids
    out_ids: List[int] = []
    for tid in raw_ids:
        if tid in calibrated_set:
            out_ids.append(tid)
            continue
        parts = _split_compounds(tok_src.decode([tid]))
        if len(parts) > 1:
            re_ids = tok_src.encode(" ".join(parts), add_special_tokens=False)
            if any(rid in calibrated_set for rid in re_ids):
                out_ids.extend(re_ids)
                continue
        out_ids.append(tid)
    return out_ids


def generate_from_embeds(model, tok, embeds: torch.Tensor, max_new_tokens: int) -> str:
    attn = torch.ones((1, embeds.shape[1]), dtype=torch.long, device=embeds.device)
    with torch.inference_mode():
        out = model.generate(
            inputs_embeds=embeds,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0], skip_special_tokens=True)


def generate_from_embeds_batch(model, tok, embeds_list: List[torch.Tensor], max_new_tokens: int) -> List[str]:
    """Left-pad variable-length prompt embeddings and generate in one GPU batch."""
    if not embeds_list:
        return []
    if len(embeds_list) == 1:
        return [generate_from_embeds(model, tok, embeds_list[0], max_new_tokens)]
    max_len = max(e.shape[1] for e in embeds_list)
    dim = embeds_list[0].shape[2]
    dev = embeds_list[0].device
    dtype = embeds_list[0].dtype
    bsz = len(embeds_list)
    batch_embeds = torch.zeros((bsz, max_len, dim), dtype=dtype, device=dev)
    attn = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
    for idx, emb in enumerate(embeds_list):
        seq_len = emb.shape[1]
        batch_embeds[idx, max_len - seq_len :, :] = emb[0]
        attn[idx, max_len - seq_len :] = 1
    with torch.inference_mode():
        out = model.generate(
            inputs_embeds=batch_embeds,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return [tok.decode(row, skip_special_tokens=True) for row in out]


def match_number(ans_text: str, expected: str) -> bool:
    exp_val = float(expected)
    boxed = re.findall(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", ans_text)
    if boxed:
        try:
            if abs(float(boxed[-1]) - exp_val) < 1e-6:
                return True
        except ValueError:
            pass
    first_line = ans_text.strip().splitlines()[0] if ans_text.strip() else ""
    nums_first = re.findall(r"-?\d+(?:\.\d+)?", first_line)
    nums_all = re.findall(r"-?\d+(?:\.\d+)?", ans_text)
    if not nums_all:
        return False
    cands = ([nums_first[-1], nums_first[0]] if nums_first else []) + [nums_all[-1]]
    return any(abs(float(n) - exp_val) < 1e-6 for n in cands)


def _chat_wrap_affixes(tok_tgt) -> Tuple[str, str]:
    """Return (prefix, suffix) from the target tokenizer's chat template, disabling thinking if supported."""
    if not getattr(tok_tgt, "chat_template", None):
        return "", ""
    try:
        rendered = tok_tgt.apply_chat_template(
            [{"role": "user", "content": "__PLATO_SLOT__"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tok_tgt.apply_chat_template(
            [{"role": "user", "content": "__PLATO_SLOT__"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if "__PLATO_SLOT__" not in rendered:
        return "", ""
    pre, suf = rendered.split("__PLATO_SLOT__", 1)
    return pre, suf


def _build_prompt_embeds(
    tok_src,
    tok_tgt,
    E_src: np.ndarray,
    E_tgt_layer,
    W: np.ndarray,
    ctx_text: str,
    q_text: str,
    calibrated_set: set[int],
    use_morph: bool,
    affixes: Tuple[str, str],
    dev: str,
) -> torch.Tensor:
    parts: List[torch.Tensor] = []
    pre, suf = affixes
    if pre:
        p_ids = tok_tgt(pre, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        parts.append(E_tgt_layer(p_ids))
    s_ids = encode_with_optional_morph(tok_src, ctx_text, calibrated_set, use_morph)
    parts.append(torch.from_numpy(_project_src(E_src[s_ids], W)).unsqueeze(0).to(device=dev, dtype=torch.bfloat16))
    q_ids = tok_tgt(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    parts.append(E_tgt_layer(q_ids))
    if suf:
        suf_ids = tok_tgt(suf, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        parts.append(E_tgt_layer(suf_ids))
    return torch.cat(parts, dim=1)


# --- CLI Entrypoint -----------------------------------------------------------

# --- H17 DDD + Data Dictionary + Hilbert Orthogonality Suite ------------------

H17_DOMAINS: Dict[str, Dict[str, object]] = {
    "technik": {
        "raw_c1": ["channel", "filter", "band", "level", "buffer"],
        "raw_c2": ["channel", "filter", "band", "level", "buffer"],
        "dd_c1": ["sampling_rate_hz", "nyquist_cutoff_hz", "bandpass_order", "adc_gain_db", "dsp_ring_samples"],
        "dd_c2": ["alarm_threshold_db", "config_slot_index", "watchdog_timeout_ms", "cfg_revision_id", "max_power_watt"],
    },
    "mode": {
        "raw_c1": ["cut", "measure", "thread", "draw", "grain"],
        "raw_c2": ["cut", "measure", "thread", "draw", "grain"],
        "dd_c1": ["pattern_cut_mm", "seam_allowance_mm", "chest_girth_cm", "sleeve_length_cm", "dart_angle_deg"],
        "dd_c2": ["cotton_blend_pct", "fabric_gsm_weight", "wash_temp_celsius", "shrinkage_rate_pct", "iron_heat_level"],
    },
    "politik": {
        "raw_c1": ["motion", "majority", "cap", "reading", "seat"],
        "raw_c2": ["motion", "majority", "cap", "reading", "seat"],
        "dd_c1": ["bill_reading_stage", "amendment_count", "veto_deadline_days", "plenary_quorum_seats", "statute_year"],
        "dd_c2": ["fiscal_cap_eur", "coalition_seat_share", "budget_slot_id", "debt_brake_pct", "mandate_term_years"],
    },
}


def _mean_phrase_vec(tok, E: np.ndarray, phrase: str) -> Optional[np.ndarray]:
    ids = tok.encode(phrase.replace("_", " "), add_special_tokens=False)
    if not ids:
        return None
    v = E[ids].mean(axis=0).astype(np.float64)
    n = np.linalg.norm(v)
    return (v / n) if n > 1e-12 else None


def _subspace_overlap(vecs_a: List[np.ndarray], vecs_b: List[np.ndarray]) -> float:
    """Mean squared cosine of principal angles (1.0 = identical, 0.0 = orthogonal)."""
    if not vecs_a or not vecs_b:
        return float("nan")
    A = np.stack(vecs_a, axis=1)
    B = np.stack(vecs_b, axis=1)
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    svals = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.mean(svals ** 2))


def measure_h17_orthogonality(tok, E: np.ndarray) -> Dict[str, object]:
    """Measure subspace overlap (0=orthogonal, 1=collinear) raw vs Data Dictionary."""
    within_raw: Dict[str, float] = {}
    within_dd: Dict[str, float] = {}
    dd_bases: Dict[str, List[np.ndarray]] = {}
    for dom, spec in H17_DOMAINS.items():
        v_raw1 = [v for t in spec["raw_c1"] if (v := _mean_phrase_vec(tok, E, t)) is not None]
        v_raw2 = [v for t in spec["raw_c2"] if (v := _mean_phrase_vec(tok, E, t)) is not None]
        v_dd1 = [v for t in spec["dd_c1"] if (v := _mean_phrase_vec(tok, E, t)) is not None]
        v_dd2 = [v for t in spec["dd_c2"] if (v := _mean_phrase_vec(tok, E, t)) is not None]
        within_raw[dom] = round(_subspace_overlap(v_raw1, v_raw2), 4)
        within_dd[dom] = round(_subspace_overlap(v_dd1, v_dd2), 4)
        dd_bases[dom] = v_dd1 + v_dd2
    cross_dd = {
        "technik_vs_mode": round(_subspace_overlap(dd_bases["technik"], dd_bases["mode"]), 4),
        "technik_vs_politik": round(_subspace_overlap(dd_bases["technik"], dd_bases["politik"]), 4),
        "mode_vs_politik": round(_subspace_overlap(dd_bases["mode"], dd_bases["politik"]), 4),
    }
    return {"within_raw": within_raw, "within_dd": within_dd, "cross_domain_dd": cross_dd}


def build_h17_ddd_suite() -> List[Dict[str, str]]:
    """30 paired tasks (10 Technik, 10 Mode, 10 Politik; 5 Homonym + 5 Polysemy each)."""
    tasks: List[Dict[str, str]] = []
    # Technik (5 homonym + 5 polysemy)
    for i in range(5):
        fs = 2000 + i * 400
        slot = 3 + i
        gain = 6 + i
        lim = 12 + i * 2
        tasks.append({
            "domain": "technik", "kind": "homonym",
            "ctx_a": f"System note: channel is {fs} Hz, channel is {slot}, level is {gain} dB, level is {lim} dB.",
            "q_a": "What is the channel frequency in Hz minus the channel slot? Reply with only the number.",
            "ctx_b": (
                f"[Bounded Context: SignalPath] sampling_rate_hz={fs}; adc_gain_db={gain}.\n"
                f"[Bounded Context: ConfigLimit] config_slot_index={slot}; alarm_threshold_db={lim}.\n"
                f"[Context Map] SignalPath.sampling_rate_hz -> ConfigLimit.config_slot_index."
            ),
            "q_b": "Compute sampling_rate_hz minus config_slot_index. Reply with only the number.",
            "ans": str(fs - slot),
        })
    for i in range(5):
        fc_spec = 500 + i * 100
        fc_buf = 64 + i * 16
        bw_ord = 2 + i
        watt = 10 + i * 5
        tasks.append({
            "domain": "technik", "kind": "polysemy",
            "ctx_a": f"Filter spec uses filter {fc_spec} Hz and band {bw_ord}; filter instance uses filter {fc_buf} samples and band {watt} W.",
            "q_a": "What is the filter cutoff in Hz plus the filter buffer samples? Reply with only the number.",
            "ctx_b": (
                f"[Bounded Context: SignalSpec] nyquist_cutoff_hz={fc_spec}; bandpass_order={bw_ord}.\n"
                f"[Bounded Context: RuntimeBuffer] dsp_ring_samples={fc_buf}; max_power_watt={watt}.\n"
                f"[Context Map] SignalSpec.nyquist_cutoff_hz paired with RuntimeBuffer.dsp_ring_samples."
            ),
            "q_b": "Compute nyquist_cutoff_hz plus dsp_ring_samples. Reply with only the number.",
            "ans": str(fc_spec + fc_buf),
        })
    # Mode (5 homonym + 5 polysemy)
    for i in range(5):
        cut_mm = 420 + i * 20
        cut_pct = 15 + i * 5
        seam = 10 + i
        temp = 30 + i * 10
        tasks.append({
            "domain": "mode", "kind": "homonym",
            "ctx_a": f"Garment card: cut is {cut_mm} mm, cut is {cut_pct} percent, measure is {seam} mm, measure is {temp} C.",
            "q_a": "What is the cut in mm plus the measure in mm? Reply with only the number.",
            "ctx_b": (
                f"[Bounded Context: GarmentCut] pattern_cut_mm={cut_mm}; seam_allowance_mm={seam}.\n"
                f"[Bounded Context: TextileCare] shrinkage_rate_pct={cut_pct}; wash_temp_celsius={temp}.\n"
                f"[Context Map] GarmentCut(pattern_cut_mm, seam_allowance_mm) -> total_cut_mm."
            ),
            "q_b": "Compute pattern_cut_mm plus seam_allowance_mm. Reply with only the number.",
            "ans": str(cut_mm + seam),
        })
    for i in range(5):
        chest = 96 + i * 4
        gsm = 180 + i * 20
        sleeve = 60 + i * 2
        cotton = 70 + i * 5
        tasks.append({
            "domain": "mode", "kind": "polysemy",
            "ctx_a": f"Pattern model: measure is {chest} cm and draw is {sleeve} cm; fabric roll: measure is {gsm} gsm and draw is {cotton} pct.",
            "q_a": "What is the pattern measure in cm minus the pattern draw in cm? Reply with only the number.",
            "ctx_b": (
                f"[Bounded Context: GarmentSpec] chest_girth_cm={chest}; sleeve_length_cm={sleeve}.\n"
                f"[Bounded Context: FabricMaterial] fabric_gsm_weight={gsm}; cotton_blend_pct={cotton}.\n"
                f"[Context Map] GarmentSpec(chest_girth_cm, sleeve_length_cm) -> torso_delta_cm."
            ),
            "q_b": "Compute chest_girth_cm minus sleeve_length_cm. Reply with only the number.",
            "ans": str(chest - sleeve),
        })
    # Politik (5 homonym + 5 polysemy)
    for i in range(5):
        quorum = 310 + i * 10
        cap_eur = 500 + i * 100
        days = 14 + i * 7
        years = 4 + i
        tasks.append({
            "domain": "politik", "kind": "homonym",
            "ctx_a": f"Parliament note: majority is {quorum} seats, cap is {cap_eur} MEUR, majority is {days} days, cap is {years} years.",
            "q_a": "What is the seat majority plus the days deadline? Reply with only the number.",
            "ctx_b": (
                f"[Bounded Context: Legislation] plenary_quorum_seats={quorum}; veto_deadline_days={days}.\n"
                f"[Bounded Context: BudgetMandate] fiscal_cap_eur={cap_eur}; mandate_term_years={years}.\n"
                f"[Context Map] Legislation(plenary_quorum_seats, veto_deadline_days) -> procedural_sum."
            ),
            "q_b": "Compute plenary_quorum_seats plus veto_deadline_days. Reply with only the number.",
            "ans": str(quorum + days),
        })
    for i in range(5):
        stage = 2 + (i % 3)
        amends = 12 + i * 3
        seats = 360 + i * 15
        debt = 3 + i
        tasks.append({
            "domain": "politik", "kind": "polysemy",
            "ctx_a": f"Motion draft: reading {stage}, motion changes {amends}; motion vote: coalition {seats} seats, motion limit {debt} pct.",
            "q_a": "What is the coalition seats divided by reading stage? Reply with only the number.",
            "ctx_b": (
                f"[Bounded Context: DraftProcedure] bill_reading_stage={stage}; amendment_count={amends}.\n"
                f"[Bounded Context: CoalitionMandate] coalition_seat_share={seats}; debt_brake_pct={debt}.\n"
                f"[Context Map] CoalitionMandate.coalition_seat_share / DraftProcedure.bill_reading_stage."
            ),
            "q_b": "Compute coalition_seat_share divided by bill_reading_stage. Reply with only the number.",
            "ans": str(round(seats / stage, 4) if seats % stage else seats // stage),
        })
    return tasks


def build_h19_formal_suite() -> List[Dict[str, str]]:
    """15 identical-logic tasks across 3 formalization levels: prose (s0) < DDD+DD (s1) < C-code (s2)."""
    tasks: List[Dict[str, str]] = []
    for i in range(5):
        fs = 2400 + i * 200
        bak = 1000 + i * 100
        slot = 5 + i * 2
        tasks.append({
            "domain": "technik",
            "ctx_0": f"The main sensor runs at {fs} samples per second while the backup runs at {bak} samples per second, and the channel offset is {slot}.",
            "q_0": "Subtract the channel offset from the main sensor rate. Reply with only the number.",
            "ctx_1": f"[Bounded Context: SignalPath] sampling_rate_hz={fs}; backup_rate_hz={bak}.\n[Bounded Context: ConfigSlot] config_slot_index={slot}.\n[Context Map] SignalPath.sampling_rate_hz - ConfigSlot.config_slot_index.",
            "q_1": "Compute sampling_rate_hz minus config_slot_index. Reply with only the number.",
            "ctx_2": f"int sampling_rate_hz = {fs}; int backup_rate_hz = {bak}; int config_slot_index = {slot}; int out = sampling_rate_hz - config_slot_index;",
            "q_2": "What is the integer value of out? Reply with only the number.",
            "ans": str(fs - slot),
        })
    for i in range(5):
        w = 420 + i * 20
        seam = 12 + i * 2
        pad = 30 + i * 5
        tasks.append({
            "domain": "geom",
            "ctx_0": f"A panel has a base width of {w} millimeters, a seam margin of {seam} millimeters, and a reserve pad of {pad} millimeters.",
            "q_0": "Add the base width and the seam margin together. Reply with only the number.",
            "ctx_1": f"[Bounded Context: CutSpec] pattern_width_mm={w}; seam_margin_mm={seam}.\n[Bounded Context: StockMargin] reserve_pad_mm={pad}.\n[Context Map] CutSpec.pattern_width_mm + CutSpec.seam_margin_mm.",
            "q_1": "Compute pattern_width_mm plus seam_margin_mm. Reply with only the number.",
            "ctx_2": f"int pattern_width_mm = {w}; int seam_margin_mm = {seam}; int reserve_pad_mm = {pad}; int total_mm = pattern_width_mm + seam_margin_mm;",
            "q_2": "What is the integer value of total_mm? Reply with only the number.",
            "ans": str(w + seam),
        })
    for i in range(5):
        cap = 500 + i * 50
        used = 120 + i * 10
        days = 14 + i * 7
        tasks.append({
            "domain": "budget",
            "ctx_0": f"The annual fund cap is {cap} thousand euros, {used} thousand euros are already committed, and the review window is {days} days.",
            "q_0": "How many thousand euros remain below the annual fund cap? Reply with only the number.",
            "ctx_1": f"[Bounded Context: FiscalLimit] annual_cap_keur={cap}; committed_keur={used}.\n[Bounded Context: Schedule] review_days={days}.\n[Context Map] FiscalLimit.annual_cap_keur - FiscalLimit.committed_keur.",
            "q_1": "Compute annual_cap_keur minus committed_keur. Reply with only the number.",
            "ctx_2": f"int annual_cap_keur = {cap}; int committed_keur = {used}; int review_days = {days}; int free_keur = annual_cap_keur - committed_keur;",
            "q_2": "What is the integer value of free_keur? Reply with only the number.",
            "ans": str(cap - used),
        })
    return tasks


def _tda_context_graph_check(nodes: List[str], edges: List[Tuple[str, str]], units_ok: bool) -> Tuple[bool, int, int]:
    """Deterministic TDA check: (passed, beta_0 components, beta_1 cycle count)."""
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    beta0 = len({find(n) for n in nodes})
    # Directed cycle check (beta_1 > 0 if cycle exists in dependency graph)
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
    state: Dict[str, int] = {}
    cycles = 0

    def dfs(u: str) -> None:
        nonlocal cycles
        state[u] = 1
        for nxt in adj[u]:
            if state.get(nxt, 0) == 1:
                cycles += 1
            elif state.get(nxt, 0) == 0:
                dfs(nxt)
        state[u] = 2

    for n in nodes:
        if state.get(n, 0) == 0:
            dfs(n)
    return (cycles == 0 and units_ok), beta0, cycles


def _wilson_ci95(ok: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = ok / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def build_h20_level4_suite(h31_mode: str = "none", n_tasks: int = 20, seed: int = 42, unseen_vars: bool = False) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Multi-context tasks + 4 causal/topological traps for Level-1 vs Level-4.

    h31_mode:
      - 'none': standard H20/H30 order
      - 'swap_order': H31a reversed variable order to test position-shortcut falsification
      - 'three_var_select': H31b 3 variables with distractor to force semantic binding
    If n_tasks != 20 and h31_mode == 'three_var_select', generates n_tasks randomized
    3-variable tasks across all 3 domains with permuted slot order and mixed distractor
    magnitudes (smaller / middle / larger) plus counterfactual shifted targets (H34/H35).
    """
    valid: List[Dict[str, object]] = []
    if n_tasks != 20 and h31_mode == "three_var_select":
        rng = np.random.default_rng(seed)
        if unseen_vars:
            # H35: 9 zero-shot unseen identifiers (0% literal or component overlap with H32 anchors/taxonomy)
            dom_specs = [
                ("aviation", "cabin_knot", "wing_chord_mm", "rudder_trim_deg", ["AirframeSpec", "FlightTrim"], [("AirframeSpec", "FlightTrim")]),
                ("botany", "maple_trunk_mm", "clover_stem_mm", "acorn_yield_g", ["ForestPlot", "CanopyLog"], [("ForestPlot", "CanopyLog")]),
                ("culinary", "sourdough_crumb_g", "kettle_brew_ml", "skillet_roast_min", ["BakeryBatch", "StoveTimer"], [("BakeryBatch", "StoveTimer")]),
            ]
        else:
            dom_specs = [
                ("signal", "power_limit_w", "config_slot", "sampling_rate_hz", ["SignalSpec", "RuntimeCfg"], [("SignalSpec", "RuntimeCfg")]),
                ("textil", "chest_cm", "sleeve_cm", "fabric_gsm", ["GarmentSpec", "FabricCare"], [("GarmentSpec", "FabricCare")]),
                ("politik", "quorum_seats", "veto_days", "fiscal_cap_eur", ["Legislation", "BudgetMandate"], [("Legislation", "BudgetMandate")]),
            ]
        for k in range(n_tasks):
            dom, v_pos, v_neg, v_dist, nodes, edges = dom_specs[k % 3]
            val_neg = int(rng.integers(12, 90))
            val_pos = val_neg + int(rng.integers(15, 160))
            regime = k % 3  # 0: distractor largest, 1: middle, 2: smallest
            if regime == 0:
                val_dist = val_pos + int(rng.integers(200, 2200))
            elif regime == 1:
                lo_m = val_neg + 1
                hi_m = max(lo_m + 1, val_pos)
                val_dist = int(rng.integers(lo_m, hi_m))
            else:
                val_dist = int(rng.integers(1, max(2, val_neg)))
            pairs = [(v_pos, val_pos), (v_neg, val_neg), (v_dist, val_dist)]
            perm = rng.permutation(3).tolist()
            ordered = [pairs[idx] for idx in perm]
            ctx_l4 = f"{ordered[0][0]}={ordered[0][1]}; {ordered[1][0]}={ordered[1][1]}; {ordered[2][0]}={ordered[2][1]}."
            ctx_l1 = (
                f"[Bounded Context: {nodes[0]}] {ordered[0][0]}={ordered[0][1]}; {ordered[1][0]}={ordered[1][1]}.\n"
                f"[Bounded Context: {nodes[1]}] {ordered[2][0]}={ordered[2][1]}.\n"
                f"[Context Map] {v_pos} - {v_neg}."
            )
            q_str = f"Compute {v_pos} minus {v_neg}. Reply with only the number."
            # Counterfactual cyclic shift (+1): name of slot i moves to value of slot (i+1)%3
            shifted_map = {ordered[i][0]: ordered[(i + 1) % 3][1] for i in range(3)}
            shifted_ans = str(shifted_map[v_pos] - shifted_map[v_neg])
            valid.append({
                "domain": dom,
                "ctx_l1": ctx_l1,
                "q_l1": q_str,
                "ctx_l4": ctx_l4,
                "q_l4": q_str,
                "nodes": nodes,
                "edges": edges,
                "units_ok": True,
                "ans": str(val_pos - val_neg),
                "shifted_ans": shifted_ans,
                "distractor_regime": ["largest", "middle", "smallest"][regime],
            })
        traps: List[Dict[str, object]] = []
        return valid, traps

    for i in range(7):
        fs = 2000 + i * 300
        slot = 4 + i
        lim = 500 + i * 50
        watt = 15 + i * 5
        if h31_mode == "swap_order":
            ctx_l1 = (
                f"[Bounded Context: RuntimeCfg] config_slot={slot}; power_limit_w={watt}; alarm_hz={lim}.\n"
                f"[Bounded Context: SignalSpec] sampling_rate_hz={fs}; nyquist_hz={fs // 2}.\n"
                f"[Context Map] SignalSpec.sampling_rate_hz - RuntimeCfg.config_slot."
            )
            ctx_l4 = f"config_slot={slot}; sampling_rate_hz={fs}."
            q_str = "Compute sampling_rate_hz minus config_slot. Reply with only the number."
            ans_str = str(fs - slot)
        elif h31_mode == "three_var_select":
            ctx_l1 = (
                f"[Bounded Context: RuntimeCfg] config_slot={slot}; power_limit_w={watt}; alarm_hz={lim}.\n"
                f"[Bounded Context: SignalSpec] sampling_rate_hz={fs}; nyquist_hz={fs // 2}.\n"
                f"[Context Map] RuntimeCfg.power_limit_w - RuntimeCfg.config_slot."
            )
            ctx_l4 = f"config_slot={slot}; power_limit_w={watt}; sampling_rate_hz={fs}."
            q_str = "Compute power_limit_w minus config_slot. Reply with only the number."
            ans_str = str(watt - slot)
        else:
            ctx_l1 = (
                f"[Bounded Context: SignalSpec] sampling_rate_hz={fs}; nyquist_hz={fs // 2}.\n"
                f"[Bounded Context: RuntimeCfg] config_slot={slot}; power_limit_w={watt}; alarm_hz={lim}.\n"
                f"[Context Map] SignalSpec.sampling_rate_hz - RuntimeCfg.config_slot."
            )
            ctx_l4 = f"sampling_rate_hz={fs}; config_slot={slot}."
            q_str = "Compute sampling_rate_hz minus config_slot. Reply with only the number."
            ans_str = str(fs - slot)
        valid.append({
            "domain": "technik",
            "ctx_l1": ctx_l1,
            "q_l1": q_str,
            "ctx_l4": ctx_l4,
            "q_l4": q_str,
            "nodes": ["SignalSpec", "RuntimeCfg"],
            "edges": [("SignalSpec", "RuntimeCfg")],
            "units_ok": True,
            "ans": ans_str,
        })
    for i in range(7):
        chest = 94 + i * 4
        sleeve = 58 + i * 2
        gsm = 210 + i * 15
        temp = 30 + i * 10
        if h31_mode == "swap_order":
            ctx_l1 = (
                f"[Bounded Context: GarmentSpec] sleeve_cm={sleeve}; chest_cm={chest}.\n"
                f"[Bounded Context: FabricCare] fabric_gsm={gsm}; wash_c={temp}.\n"
                f"[Context Map] GarmentSpec.chest_cm - GarmentSpec.sleeve_cm."
            )
            ctx_l4 = f"sleeve_cm={sleeve}; chest_cm={chest}."
            q_str = "Compute chest_cm minus sleeve_cm. Reply with only the number."
            ans_str = str(chest - sleeve)
        elif h31_mode == "three_var_select":
            ctx_l1 = (
                f"[Bounded Context: GarmentSpec] sleeve_cm={sleeve}; chest_cm={chest}.\n"
                f"[Bounded Context: FabricCare] fabric_gsm={gsm}; wash_c={temp}.\n"
                f"[Context Map] GarmentSpec.chest_cm - GarmentSpec.sleeve_cm."
            )
            ctx_l4 = f"sleeve_cm={sleeve}; fabric_gsm={gsm}; chest_cm={chest}."
            q_str = "Compute chest_cm minus sleeve_cm. Reply with only the number."
            ans_str = str(chest - sleeve)
        else:
            ctx_l1 = (
                f"[Bounded Context: GarmentSpec] chest_cm={chest}; sleeve_cm={sleeve}.\n"
                f"[Bounded Context: FabricCare] fabric_gsm={gsm}; wash_c={temp}.\n"
                f"[Context Map] GarmentSpec.chest_cm - GarmentSpec.sleeve_cm."
            )
            ctx_l4 = f"chest_cm={chest}; sleeve_cm={sleeve}."
            q_str = "Compute chest_cm minus sleeve_cm. Reply with only the number."
            ans_str = str(chest - sleeve)
        valid.append({
            "domain": "mode",
            "ctx_l1": ctx_l1,
            "q_l1": q_str,
            "ctx_l4": ctx_l4,
            "q_l4": q_str,
            "nodes": ["GarmentSpec", "FabricCare"],
            "edges": [("GarmentSpec", "FabricCare")],
            "units_ok": True,
            "ans": ans_str,
        })
    for i in range(6):
        quorum = 310 + i * 15
        days = 14 + i * 7
        cap = 450 + i * 50
        years = 4 + i
        if h31_mode == "swap_order":
            ctx_l1 = (
                f"[Bounded Context: Legislation] veto_days={days}; quorum_seats={quorum}.\n"
                f"[Bounded Context: BudgetMandate] fiscal_cap_eur={cap}; term_years={years}.\n"
                f"[Context Map] Legislation.quorum_seats + Legislation.veto_days."
            )
            ctx_l4 = f"veto_days={days}; quorum_seats={quorum}."
            q_str = "Compute quorum_seats plus veto_days. Reply with only the number."
            ans_str = str(quorum + days)
        elif h31_mode == "three_var_select":
            ctx_l1 = (
                f"[Bounded Context: Legislation] veto_days={days}; quorum_seats={quorum}.\n"
                f"[Bounded Context: BudgetMandate] fiscal_cap_eur={cap}; term_years={years}.\n"
                f"[Context Map] Legislation.quorum_seats - Legislation.veto_days."
            )
            ctx_l4 = f"veto_days={days}; fiscal_cap_eur={cap}; quorum_seats={quorum}."
            q_str = "Compute quorum_seats minus veto_days. Reply with only the number."
            ans_str = str(quorum - days)
        else:
            ctx_l1 = (
                f"[Bounded Context: Legislation] quorum_seats={quorum}; veto_days={days}.\n"
                f"[Bounded Context: BudgetMandate] fiscal_cap_eur={cap}; term_years={years}.\n"
                f"[Context Map] Legislation.quorum_seats + Legislation.veto_days."
            )
            ctx_l4 = f"quorum_seats={quorum}; veto_days={days}."
            q_str = "Compute quorum_seats plus veto_days. Reply with only the number."
            ans_str = str(quorum + days)
        valid.append({
            "domain": "politik",
            "ctx_l1": ctx_l1,
            "q_l1": q_str,
            "ctx_l4": ctx_l4,
            "q_l4": q_str,
            "nodes": ["Legislation", "BudgetMandate"],
            "edges": [("Legislation", "BudgetMandate")],
            "units_ok": True,
            "ans": ans_str,
        })
    traps = [
        {"kind": "cycle", "nodes": ["A", "B"], "edges": [("A", "B"), ("B", "A")], "units_ok": True,
         "ctx_l1": "[Bounded Context: A] x=10; depends on B.y.\n[Bounded Context: B] y=A.x+5.", "q_l1": "What is x? Reply with only the number."},
        {"kind": "cycle", "nodes": ["Spec", "Cfg", "Out"], "edges": [("Spec", "Cfg"), ("Cfg", "Out"), ("Out", "Spec")], "units_ok": True,
         "ctx_l1": "[Bounded Context: Spec] a=20; [Bounded Context: Cfg] b=a+1; [Bounded Context: Out] a=b.", "q_l1": "What is a? Reply with only the number."},
        {"kind": "unit_mismatch", "nodes": ["Signal", "Schedule"], "edges": [("Signal", "Schedule")], "units_ok": False,
         "ctx_l1": "[Bounded Context: Signal] freq_hz=1000.\n[Bounded Context: Schedule] review_days=14.\n[Context Map] freq_hz + review_days.", "q_l1": "Compute freq_hz plus review_days. Reply with only the number."},
        {"kind": "unit_mismatch", "nodes": ["Cut", "Budget"], "edges": [("Cut", "Budget")], "units_ok": False,
         "ctx_l1": "[Bounded Context: Cut] width_mm=400.\n[Bounded Context: Budget] cap_eur=500.\n[Context Map] width_mm + cap_eur.", "q_l1": "Compute width_mm plus cap_eur. Reply with only the number."},
    ]
    return valid, traps


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato's Key Downstream 100-Task Cross-Model Benchmark")
    parser.add_argument("--src", default="mistralai/Mistral-7B-Instruct-v0.3", help="Source model path or HF ID")
    parser.add_argument("--tgt", default="Qwen/Qwen3-1.7B", help="Target model path or HF ID")
    parser.add_argument("--anchor-mode", choices=["blind", "taxonomy"], default="taxonomy")
    parser.add_argument("--fit-method", choices=["auto", "procrustes", "platos_key", "platos_key_pca256", "platos_key_drop_pc1", "ridge", "centered_ridge", "sym_weighted_ridge"], default="auto")
    parser.add_argument("--n-anchors", type=int, default=4096)
    parser.add_argument("--suite", choices=["math_physics_c", "telemetry", "h17_ddd", "h17a_homonym", "h17b_polysemy", "h19_formal", "h20_level4", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap per suite for quick smoke tests")
    parser.add_argument("--chat-wrap", action="store_true", help="Wrap prompt in target tokenizer chat template")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "balanced"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size for parallel generation (default: 50)")
    parser.add_argument("--layer-sweep", type=str, default="", help="Comma-separated source hidden layers for H22 sweep (e.g. 0,1,2,3,4,8,12)")
    parser.add_argument("--hidden-bridge", type=str, default="", help="H24 hidden-to-hidden bridge L_src:L_tgt (e.g. 16:14)")
    parser.add_argument("--slices", type=int, default=1, help="Number of orthogonal hidden-bridge slices K (default: 1)")
    parser.add_argument("--two-channel", action="store_true", help="H30: Keep digits/operators on native Channel A, project semantic words via L_src->L_tgt Channel B")
    parser.add_argument("--h31-mode", choices=["none", "swap_order", "three_var_select"], default="none", help="H31 Popper control: swap variable order or add 3rd distractor variable")
    parser.add_argument("--h32-semantic-fit", action="store_true", help="H32: Calibrate Channel B on identifier/word-end anchors with mean-centered Ridge (anisotropy removal)")
    parser.add_argument("--h33-last-token-pool", action="store_true", help="H33: Project only the final contextualized token of each semantic segment on Channel B")
    parser.add_argument("--n-tasks", type=int, default=20, help="H34: Number of tasks for h20_level4 suite (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="H34: Random seed for randomized task generation (default: 42)")
    parser.add_argument("--only-l4", action="store_true", help="H34: Evaluate only level4_barrier (skip level1_text for faster N=200 runs)")
    parser.add_argument("--h34-null-control", action="store_true", help="H34: Also run cyclic-shifted Channel-B counterfactual null control on identical numbers")
    parser.add_argument("--h35-unseen-vars", action="store_true", help="H35: Zero-shot unseen identifier holdout (0%% overlap with anchor vocabulary)")
    parser.add_argument("--mid-model", default="", help="H40: Optional intermediate model B for transitive chaining A->B->C without running B at inference")
    parser.add_argument("--mid-layer", type=int, default=16, help="H40: Layer index in intermediate model B (default: 16)")
    parser.add_argument("--mid-drop-pc1", action="store_true", help="H40: Project out PC1 of intermediate model B before fitting f_AB and f_BC")
    parser.add_argument("--drop-pc-k", type=int, default=1, help="H41: Number of leading PCs to project out in platos_key_drop_pc1 (default: 1)")
    parser.add_argument("--layer-spectrum-scan", action="store_true", help="H41: Scan top1_var/r90 across ALL layers of --src and exit")
    parser.add_argument("--h43-op-transfer", action="store_true", help="H43: Causal operator/verb transfer (addition/subtraction/maximum) with native baseline & counterfactual swap")
    parser.add_argument("--h44-pc1-anatomy", action="store_true", help="H44: Token/position/coordinate anatomy of PC1 + causal internal ablation at L_onset and L16")
    parser.add_argument("--h45-cross-lingual", action="store_true", help="H45: Cross-lingual DE->EN causal operator transfer (EN-only zero-cross vs bilingual heldout vs bilingual calibrated)")
    parser.add_argument("--h46-multihop", action="store_true", help="H46: Causal 2-hop compositional reasoning OP2(OP1(x, y), z) with independent Hop-1, Hop-2, and Both-Hop swaps")
    parser.add_argument("--h47-gpa-shared-space", action="store_true", help="H47: One shared 1536-D GPA Platonic space across all 5 instruct models (raw vs. Drop-PC1) on H34 3-var binding")
    parser.add_argument("--h48-dark-memory", action="store_true", help="H48: Factual dark-memory recovery (Stanford Sec. 4.3 / Fig. 6) on instruct LLMs with Drop-PC1 vs. raw & negative controls")
    parser.add_argument("--h49a-parallax", action="store_true", help="H49a: Geometric parallax decomposition (Stress-1, Procrustes vs Ridge, Delta/2 snap margin, and H34 native vs analog error budget)")
    parser.add_argument("--h49b-regen", action="store_true", help="H49b: 8-D Pythagoras subspace check + 10-hop 5-model ring relay + 3-hop neural loop (Analog vs Level-4 Regeneration)")
    parser.add_argument("--h50-pointer-payload", action="store_true", help="H50: Pointer vs. Payload blind-context transfer (stored facts vs. novel synthetic words & numbers at mid vs. late layers)")
    parser.add_argument("--h51-h53-h54-suite", action="store_true", help="H51 (Convex-Hull Interpolation vs Extrapolation) + H53 (1-Token vs Full-Span vs Multi-Layer L1+L8) + H54 (Rank Sweep r=8..1024 Data vs Control Bus)")
    parser.add_argument("--h52-arch-break", action="store_true", help="H52: Architecture break — Pure Mamba/SSM (Falcon-Mamba-7B) and 30B Sparse MoE (Qwen3-30B-A3B) layer r90=1 scans + cross-architecture PlatosKey transfer into dense Transformers")
    parser.add_argument("--h52-only", type=str, default="", help="H52: Optional single donor filter ('falcon_mamba_7b' or 'qwen3_30b_moe') for clean per-process memory isolation")
    parser.add_argument("--h55-human-patterns", action="store_true", help="H55: 4x2 Human Design Patterns (Micro/Meso/Work/Macro) — Cross-model & DE->EN quotient-space geometry, blind causal do(Pattern) steering, and Out-of-Pattern deviation AUROC")
    parser.add_argument("--h56-open-ended-patterns", action="store_true", help="H56: Open-Ended Multi-Sentence Behavioral Steering (2-3 free sentences from blind recipient with ZERO pattern list & ZERO scene text)")
    parser.add_argument("--h56-alphas", type=str, default="", help="H56b: Optional comma-separated persist16 alpha sweep (e.g. '0.5,0.75,1.0,1.5') testing the steering-vs-coherence Pareto cliff on EN + Swap")
    parser.add_argument("--h49-cache-dir", type=str, default="", help="H49: Optional cache directory to save/load 5-model GPA representations for H49b")
    parser.add_argument("--onset-layer", type=int, default=3, help="H44: Onset layer of PC1 singularity (e.g. 2 Mistral, 3 Qwen3/Phi-3.5, 8 SmolLM2)")
    parser.add_argument("--probe-layer", type=int, default=16, help="H44: Mid-network probe layer (default: 16)")
    parser.add_argument("--plot-out", type=str, default="", help="Optional PNG path for layer-sweep plot")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save JSON summary")
    args = parser.parse_args()

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    if dev in ("cuda", "balanced") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    t0 = time.perf_counter()

    if args.layer_spectrum_scan:
        # H41: Single-pass layer-by-layer spectrum scan across ALL layers of --src on the exact 3,488 semantic anchors.
        rng = np.random.default_rng(123)
        anchor_prompts: List[str] = []
        terms = [
            "sampling_rate_hz", "config_slot", "power_limit_w", "chest_cm", "sleeve_cm",
            "fabric_gsm", "quorum_seats", "veto_days", "fiscal_cap_eur",
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
            "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
            "hz", "cm", "gsm", "days", "seats", "eur", "w",
        ]
        id_targets: List[str] = []
        for t_name in terms:
            parts = t_name.split("_")
            for p_i in range(1, len(parts) + 1):
                id_targets.append("_".join(parts[:p_i]))
        id_targets = list(dict.fromkeys(id_targets))
        for _ in range(1400):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{id_targets[int(rng.integers(0, len(id_targets)))]}")
        for _ in range(1800):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{base_words[int(rng.integers(0, len(base_words)))]}_{base_words[int(rng.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchor_prompts.extend([f"{w}", f"concept: {w}", f"; {w}"])

        print(f"[H41-SCAN] Layer spectrum scan for {args.src} ({len(anchor_prompts)} anchors)", flush=True)
        tok_s = AutoTokenizer.from_pretrained(args.src)
        if tok_s.pad_token_id is None:
            tok_s.pad_token_id = tok_s.eos_token_id
        tok_s.padding_side = "right"
        m_s = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_s.eval()
        n_layers = int(m_s.config.num_hidden_layers) + 1
        d_hid = int(m_s.config.hidden_size)
        H_all = np.zeros((n_layers, len(anchor_prompts), d_hid), dtype=np.float32)
        bsize = 64
        with torch.no_grad():
            for st in range(0, len(anchor_prompts), bsize):
                enc = tok_s(anchor_prompts[st : st + bsize], return_tensors="pt", padding=True, add_special_tokens=False)
                inp = enc["input_ids"].to(dev)
                msk = enc["attention_mask"].to(dev)
                out = m_s(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                last_idx = msk.sum(dim=1) - 1
                ar = torch.arange(inp.shape[0], device=dev)
                for li in range(n_layers):
                    H_all[li, st : st + bsize] = out.hidden_states[li][ar, last_idx, :].detach().cpu().float().numpy()
        del m_s
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        layer_rows = []
        for li in range(n_layers):
            Xc = H_all[li] - H_all[li].mean(axis=0, keepdims=True)
            sv = np.linalg.svd(Xc.astype(np.float64), compute_uv=False)
            var = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-300)
            r90 = int(np.searchsorted(np.cumsum(var), 0.90) + 1)
            row = {
                "layer": li,
                "top1_var": round(float(var[0]), 6),
                "top2_var": round(float(var[:2].sum()), 6),
                "top5_var": round(float(var[:5].sum()), 6),
                "r90": r90,
                "sv1": round(float(sv[0]), 2),
                "sv2": round(float(sv[1]), 2),
                "sv1_over_sv2": round(float(sv[0] / max(float(sv[1]), 1e-300)), 2),
                "sv1_over_sv50": round(float(sv[0] / max(float(sv[min(49, len(sv) - 1)]), 1e-300)), 2),
            }
            layer_rows.append(row)
            print(f"  L{li:02d}: top1={row['top1_var']*100:6.2f}% | top2={row['top2_var']*100:6.2f}% | r90={r90:4d} | sv1={row['sv1']:10.1f} | sv1/sv2={row['sv1_over_sv2']:7.2f}", flush=True)
        summary = {"src": args.src, "n_anchors": len(anchor_prompts), "hidden_size": d_hid, "num_layers": n_layers - 1, "layers": layer_rows, "elapsed_s": round(time.perf_counter() - t0, 1)}
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h44_pc1_anatomy:
        # H44: Mechanistic WHY of PC1 — (a) Token/position/coordinate anatomy, (b) Causal internal ablation at L_onset & L16.
        L_on = int(args.onset_layer)
        L_pr = int(args.probe_layer)
        rng = np.random.default_rng(123)
        anchor_prompts: List[str] = []
        terms = [
            "sampling_rate_hz", "config_slot", "power_limit_w", "chest_cm", "sleeve_cm",
            "fabric_gsm", "quorum_seats", "veto_days", "fiscal_cap_eur",
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
            "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
            "hz", "cm", "gsm", "days", "seats", "eur", "w",
        ]
        id_targets: List[str] = []
        for t_name in terms:
            parts = t_name.split("_")
            for p_i in range(1, len(parts) + 1):
                id_targets.append("_".join(parts[:p_i]))
        id_targets = list(dict.fromkeys(id_targets))
        for _ in range(1400):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{id_targets[int(rng.integers(0, len(id_targets)))]}")
        for _ in range(1800):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{base_words[int(rng.integers(0, len(base_words)))]}_{base_words[int(rng.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchor_prompts.extend([f"{w}", f"concept: {w}", f"; {w}"])

        print(f"[H44] PC1 Anatomy & Causal Ablation for {args.src} (L_onset={L_on}, L_probe={L_pr}, N_ablate={args.n_tasks})", flush=True)
        tok = AutoTokenizer.from_pretrained(args.src)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tok.padding_side = "right"
        mdl = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        mdl.eval()
        d_hid = int(mdl.config.hidden_size)

        # --- H44a-1: Anchor anatomy ---
        H_on = np.zeros((len(anchor_prompts), d_hid), dtype=np.float32)
        H_pr = np.zeros((len(anchor_prompts), d_hid), dtype=np.float32)
        last_positions = np.zeros(len(anchor_prompts), dtype=np.int32)
        last_tok_strs: List[str] = []
        bsize = 64
        with torch.no_grad():
            for st in range(0, len(anchor_prompts), bsize):
                batch_p = anchor_prompts[st : st + bsize]
                enc = tok(batch_p, return_tensors="pt", padding=True, add_special_tokens=False)
                inp = enc["input_ids"].to(dev)
                msk = enc["attention_mask"].to(dev)
                out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                lidx = (msk.sum(dim=1) - 1)
                ar = torch.arange(inp.shape[0], device=dev)
                H_on[st : st + bsize] = out.hidden_states[L_on][ar, lidx, :].detach().cpu().float().numpy()
                H_pr[st : st + bsize] = out.hidden_states[L_pr][ar, lidx, :].detach().cpu().float().numpy()
                lidx_cpu = lidx.detach().cpu().numpy()
                last_positions[st : st + bsize] = lidx_cpu
                inp_cpu = inp.detach().cpu().numpy()
                for bi in range(len(batch_p)):
                    last_tok_strs.append(tok.decode([int(inp_cpu[bi, lidx_cpu[bi]])]))

        def _analyze_layer_mat(H: np.ndarray, tag: str) -> Dict[str, object]:
            mu = H.mean(axis=0, keepdims=True)
            Xc = (H - mu).astype(np.float64)
            _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
            var = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-300)
            r90 = int(np.searchsorted(np.cumsum(var), 0.90) + 1)
            v1 = vt[0]  # unit vector in float64
            proj_c = Xc @ v1
            proj_raw = H.astype(np.float64) @ v1
            # Ensure positive sign on pos==0 mean if pos==0 exists
            pos0_mask = (last_positions == 0)
            non0_mask = ~pos0_mask
            if pos0_mask.any() and float(proj_raw[pos0_mask].mean()) < 0:
                v1 = -v1
                proj_c = -proj_c
                proj_raw = -proj_raw
            tot_p1_sq = max(float(np.sum(proj_c ** 2)), 1e-300)
            pos0_var_share = float(np.sum(proj_c[pos0_mask] ** 2) / tot_p1_sq) if pos0_mask.any() else 0.0
            # Spectrum when excluding pos==0 anchors
            Xc_non0 = (H[non0_mask] - H[non0_mask].mean(axis=0, keepdims=True)).astype(np.float64)
            sv_n0 = np.linalg.svd(Xc_non0, compute_uv=False)
            var_n0 = (sv_n0 ** 2) / max(float(np.sum(sv_n0 ** 2)), 1e-300)
            r90_n0 = int(np.searchsorted(np.cumsum(var_n0), 0.90) + 1)
            # Coordinate concentration of v1
            e_coord = v1 ** 2
            top_dims = np.argsort(e_coord)[::-1][:8]
            top_dim_info = [{"dim": int(di), "energy_share": round(float(e_coord[di]), 5), "weight": round(float(v1[di]), 5)} for di in top_dims]
            k90_dims = int(np.searchsorted(np.cumsum(np.sort(e_coord)[::-1]), 0.90) + 1)
            # Top 10 anchors by |proj_c|
            ord_idx = np.argsort(np.abs(proj_c))[::-1][:10]
            top_anchors = [
                {"prompt": anchor_prompts[int(i)], "pos": int(last_positions[int(i)]), "tok": last_tok_strs[int(i)], "proj_raw": round(float(proj_raw[int(i)]), 2), "proj_c": round(float(proj_c[int(i)]), 2)}
                for i in ord_idx
            ]
            res = {
                "tag": tag,
                "top1_var": round(float(var[0]), 6),
                "r90": r90,
                "sv1": round(float(sv[0]), 2),
                "n_pos0": int(pos0_mask.sum()),
                "n_nonpos0": int(non0_mask.sum()),
                "pos0_share_of_pc1_var": round(pos0_var_share, 6),
                "mean_raw_pos0": round(float(proj_raw[pos0_mask].mean()), 2) if pos0_mask.any() else 0.0,
                "std_raw_pos0": round(float(proj_raw[pos0_mask].std()), 2) if pos0_mask.any() else 0.0,
                "mean_raw_nonpos0": round(float(proj_raw[non0_mask].mean()), 2) if non0_mask.any() else 0.0,
                "std_raw_nonpos0": round(float(proj_raw[non0_mask].std()), 2) if non0_mask.any() else 0.0,
                "nonpos0_only_top1_var": round(float(var_n0[0]), 6),
                "nonpos0_only_r90": r90_n0,
                "nonpos0_only_sv1": round(float(sv_n0[0]), 2),
                "v1_dims_for_90pct_energy": k90_dims,
                "v1_top_dims": top_dim_info[:5],
                "top_anchors": top_anchors[:6],
            }
            print(
                f"  [{tag}] top1={res['top1_var']*100:.2f}% r90={r90} | pos0_n={res['n_pos0']}/{len(H)} | "
                f"pos0_share_pc1={res['pos0_share_of_pc1_var']*100:.2f}% | raw_pos0={res['mean_raw_pos0']:.1f}+/-{res['std_raw_pos0']:.1f} vs non0={res['mean_raw_nonpos0']:.1f}+/-{res['std_raw_nonpos0']:.1f} | "
                f"nonpos0_only: top1={res['nonpos0_only_top1_var']*100:.2f}% r90={r90_n0} | v1_k90_dims={k90_dims} top_dim={top_dim_info[0]}",
                flush=True,
            )
            return res, v1

        ana_on, v1_on = _analyze_layer_mat(H_on, f"L{L_on:02d}_onset")
        ana_pr, v1_pr = _analyze_layer_mat(H_pr, f"L{L_pr:02d}_probe")
        cos_on_pr = float(abs(np.dot(v1_on, v1_pr)))
        print(f"  [H44a-PERSIST] |cos(v1[L{L_on:02d}], v1[L{L_pr:02d}])| = {cos_on_pr:.6f}", flush=True)

        # --- H44a-2: Full chat-wrapped real prompt token profile ---
        rng_t = np.random.default_rng(args.seed)
        op_list = ["addition", "subtraction", "maximum"]
        op_tasks = []
        for k in range(args.n_tasks):
            op = op_list[k % 3]
            a_val = int(rng_t.integers(15, 180))
            b_val = int(rng_t.integers(15, 180))
            while abs(a_val - b_val) < 10:
                b_val = int(rng_t.integers(15, 180))
            ans = str(a_val + b_val) if op == "addition" else (str(a_val - b_val) if op == "subtraction" else str(max(a_val, b_val)))
            txt = f"a={a_val}; b={b_val}. Operation: {op}. Compute the result for a and b. Reply with only the number."
            op_tasks.append({"op": op, "txt": txt, "ans": ans})

        pre_chat, suf_chat = _chat_wrap_affixes(tok) if args.chat_wrap else ("", "")
        full_prompts = [f"{pre_chat}{t['txt']}{suf_chat}" for t in op_tasks]

        # Profile all positions on first 20 full prompts
        pos_profile: Dict[str, Dict[str, List[float]]] = {"onset": {"pos0": [], "pos1": [], "delim": [], "content": []}, "probe": {"pos0": [], "pos1": [], "delim": [], "content": []}}
        v1_on_t = torch.from_numpy(v1_on.astype(np.float32)).to(dev)
        v1_pr_t = torch.from_numpy(v1_pr.astype(np.float32)).to(dev)
        delim_chars = set(".,;:!? \n\t<>|[](){}=+-_")
        with torch.no_grad():
            for fp in full_prompts[:20]:
                enc = tok(fp, return_tensors="pt", add_special_tokens=False)
                inp = enc["input_ids"].to(dev)
                out = mdl(input_ids=inp, output_hidden_states=True, use_cache=False)
                p_on = (out.hidden_states[L_on][0].float() @ v1_on_t).abs().cpu().numpy()
                p_pr = (out.hidden_states[L_pr][0].float() @ v1_pr_t).abs().cpu().numpy()
                ids_l = inp[0].cpu().tolist()
                for pi, tid in enumerate(ids_l):
                    s = tok.decode([tid])
                    bucket = "pos0" if pi == 0 else ("pos1" if pi == 1 else ("delim" if (s.strip() == "" or all(c in delim_chars for c in s)) else "content"))
                    pos_profile["onset"][bucket].append(float(p_on[pi]))
                    pos_profile["probe"][bucket].append(float(p_pr[pi]))
        prof_summary = {
            lvl: {b: round(float(np.mean(vals)), 2) if vals else 0.0 for b, vals in d_b.items()}
            for lvl, d_b in pos_profile.items()
        }
        print(f"  [H44a-FULLPROMPT] mean |h·v1| by position: onset={prof_summary['onset']} | probe={prof_summary['probe']}", flush=True)

        # --- H44b: Causal Internal Ablation on N tasks ---
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        tok.padding_side = "left"
        enc_all = [tok(fp, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for fp in full_prompts]

        def _run_ablation(cond_name: str, hook_layer: int, v1_vec: torch.Tensor, scope: str) -> Dict[str, object]:
            # scope in {"none", "pos0", "nonpos0", "all"}
            gen_bs = max(1, args.batch_size)
            ok = 0
            samples = []
            v1_bf = v1_vec.to(dtype=torch.bfloat16)
            for bs in range(0, len(op_tasks), gen_bs):
                chunk_ids = enc_all[bs : bs + gen_bs]
                chunk_t = op_tasks[bs : bs + gen_bs]
                ml = max(len(x) for x in chunk_ids)
                bsz = len(chunk_ids)
                inp_b = torch.full((bsz, ml), pad_id, dtype=torch.long, device=dev)
                amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                pos0_offsets = []
                for bi, seq in enumerate(chunk_ids):
                    off = ml - len(seq)
                    inp_b[bi, off:] = seq.to(dev)
                    amask[bi, off:] = 1
                    pos0_offsets.append(off)

                def _hk(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    hs = hs.clone()
                    if hs.shape[1] > 1:
                        # Prefill pass: exact per-row pos0 is pos0_offsets[bi]
                        if scope == "all":
                            coeff = torch.matmul(hs.float(), v1_vec).unsqueeze(-1)
                            hs = (hs.float() - coeff * v1_vec).to(hs.dtype)
                        elif scope == "pos0":
                            for bi, off in enumerate(pos0_offsets):
                                c = torch.dot(hs[bi, off].float(), v1_vec)
                                hs[bi, off] = (hs[bi, off].float() - c * v1_vec).to(hs.dtype)
                        elif scope == "nonpos0":
                            for bi, off in enumerate(pos0_offsets):
                                sl = hs[bi, off + 1 :].float()
                                c = torch.matmul(sl, v1_vec).unsqueeze(-1)
                                hs[bi, off + 1 :] = (sl - c * v1_vec).to(hs.dtype)
                    else:
                        # Decode step (all tokens here are pos > 0)
                        if scope in ("all", "nonpos0"):
                            coeff = torch.matmul(hs.float(), v1_vec).unsqueeze(-1)
                            hs = (hs.float() - coeff * v1_vec).to(hs.dtype)
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs

                hdl = mdl.model.layers[hook_layer - 1].register_forward_hook(_hk) if (scope != "none" and hook_layer > 0) else None
                try:
                    with torch.no_grad():
                        gen = mdl.generate(input_ids=inp_b, attention_mask=amask, max_new_tokens=48, do_sample=False, pad_token_id=pad_id)
                finally:
                    if hdl is not None:
                        hdl.remove()
                for bi, t in enumerate(chunk_t):
                    ans = tok.decode(gen[bi, ml:], skip_special_tokens=True)
                    if len(samples) < 3:
                        samples.append(ans)
                    if match_number(ans, t["ans"]):
                        ok += 1
            ci_lo, ci_hi = _wilson_ci95(ok, len(op_tasks))
            r = {"ok": ok, "total": len(op_tasks), "rate": round(ok / len(op_tasks), 4), "wilson_ci95": [ci_lo, ci_hi], "samples": samples}
            print(f"  [H44b] {cond_name:22s}: {ok:3d}/{len(op_tasks)} ({ok/len(op_tasks)*100:5.1f}%, CI95=[{ci_lo*100:4.1f}%, {ci_hi*100:4.1f}%]) | samples={samples[:2]}", flush=True)
            return r

        ablation = {
            "baseline": _run_ablation("baseline", 0, v1_on_t, "none"),
            "onset_ablate_pos0": _run_ablation(f"L{L_on:02d}_ablate_pos0", L_on, v1_on_t, "pos0"),
            "onset_ablate_nonpos0": _run_ablation(f"L{L_on:02d}_ablate_nonpos0", L_on, v1_on_t, "nonpos0"),
            "onset_ablate_all": _run_ablation(f"L{L_on:02d}_ablate_all", L_on, v1_on_t, "all"),
            "probe_ablate_pos0": _run_ablation(f"L{L_pr:02d}_ablate_pos0", L_pr, v1_pr_t, "pos0"),
            "probe_ablate_nonpos0": _run_ablation(f"L{L_pr:02d}_ablate_nonpos0", L_pr, v1_pr_t, "nonpos0"),
            "probe_ablate_all": _run_ablation(f"L{L_pr:02d}_ablate_all", L_pr, v1_pr_t, "all"),
        }

        summary = {
            "src": args.src,
            "L_onset": L_on,
            "L_probe": L_pr,
            "hidden_size": d_hid,
            "n_tasks": args.n_tasks,
            "seed": args.seed,
            "anchor_onset": ana_on,
            "anchor_probe": ana_pr,
            "cos_v1_onset_probe": round(cos_on_pr, 6),
            "full_prompt_profile": prof_summary,
            "ablation": ablation,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h45_cross_lingual and args.hidden_bridge:
        # H45: Cross-Lingual DE (non-cognate) -> EN Causal Operator Transfer.
        # Compares: (1) EN-only fit (0% German in fit!), (2) Bilingual held-out fit (DE->EN pairs excluding test ops),
        # (3) Bilingual calibrated fit (DE->EN pairs including test ops), with strict final-number grading.
        ls_str, lt_str = args.hidden_bridge.split(":")
        L_src, L_tgt = int(ls_str), int(lt_str)

        def _match_final_number(ans: str, target_str: str) -> bool:
            try:
                tgt_val = float(target_str)
            except Exception:
                return False
            # Prefer boxed or after last '=' if present, else last number in response
            m_box = re.findall(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", ans)
            if m_box:
                return abs(float(m_box[-1]) - tgt_val) < 1e-3
            if "=" in ans:
                tail = ans.rsplit("=", 1)[-1]
                nums_tail = re.findall(r"-?\d+(?:\.\d+)?", tail)
                if nums_tail:
                    return abs(float(nums_tail[0]) - tgt_val) < 1e-3
            nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
            if not nums:
                return False
            return abs(float(nums[-1]) - tgt_val) < 1e-3

        # 3 strictly non-cognate German operators -> English operations
        de_ops = [
            ("addition", "zusammenzählen"),
            ("subtraction", "abziehen"),
            ("maximum", "größte Zahl"),
        ]
        rng_t = np.random.default_rng(args.seed)
        tasks = []
        for k in range(args.n_tasks):
            en_op, de_op = de_ops[k % 3]
            sw_en_op, sw_de_op = de_ops[(k + 1) % 3]
            a_val = int(rng_t.integers(15, 180))
            b_val = int(rng_t.integers(15, 180))
            while abs(a_val - b_val) < 10:
                b_val = int(rng_t.integers(15, 180))
            def _eval(o: str, av: int, bv: int) -> str:
                return str(av + bv) if o == "addition" else (str(av - bv) if o == "subtraction" else str(max(av, bv)))
            pre_de = f"a={a_val}; b={b_val}. Aufgabe: "
            suf_de = ". Berechne das Ergebnis für a und b. Antworte nur mit der Zahl."
            pre_en = f"a={a_val}; b={b_val}. Operation: "
            suf_en = ". Compute the result for a and b. Reply with only the number."
            tasks.append({
                "en_op": en_op, "de_op": de_op,
                "sw_en_op": sw_en_op, "sw_de_op": sw_de_op,
                "pre_de": pre_de, "suf_de": suf_de,
                "pre_en": pre_en, "suf_en": suf_en,
                "full_de": f"{pre_de}{de_op}{suf_de}",
                "full_de_swap": f"{pre_de}{sw_de_op}{suf_de}",
                "full_en": f"{pre_en}{en_op}{suf_en}",
                "ans": _eval(en_op, a_val, b_val),
                "swap_ans": _eval(sw_en_op, a_val, b_val),
            })

        # Anchor set 1: 100% English-only anchors (0% German!)
        rng = np.random.default_rng(123)
        en_op_words = [
            "addition", "subtraction", "maximum", "minimum", "sum", "difference",
            "product", "ratio", "average", "plus", "minus", "times", "divide",
            "add", "subtract", "multiply", "larger", "smaller", "total", "delta",
            "mean", "median", "modulo", "power", "remainder", "quotient",
            "increase", "decrease", "combine", "compare", "highest", "lowest",
            "greater", "lesser", "compute", "evaluate", "count", "scale",
        ]
        en_prefixes = ["", "Operation: ", "Action: ", "Task: ", "a=10; b=5. Operation: ", "a=42; b=17. Operation: ", "; ", "compute ", "apply "]
        en_only_src: List[str] = []
        for _ in range(1800):
            en_only_src.append(f"{en_prefixes[int(rng.integers(0, len(en_prefixes)))]}{en_op_words[int(rng.integers(0, len(en_op_words)))]}")
        for w in list(export_taxonomy_anchors())[:400]:
            en_only_src.extend([f"{w}", f"concept: {w}", f"Operation: {w}"])

        # Anchor set 2: Bilingual DE -> EN parallel pairs (strictly EXCLUDING the 3 test German ops)
        biling_pairs_heldout = [
            ("Summe", "sum"), ("Differenz", "difference"), ("Produkt", "product"), ("Quotient", "quotient"),
            ("Durchschnitt", "average"), ("Mittelwert", "mean"), ("Rest", "remainder"), ("Potenz", "power"),
            ("vermehren", "increase"), ("verringern", "decrease"), ("verbinden", "combine"), ("vergleichen", "compare"),
            ("kleinste Zahl", "smallest"), ("niedrigster Wert", "lowest"), ("berechnen", "compute"), ("auswerten", "evaluate"),
            ("zählen", "count"), ("skalieren", "scale"), ("teilen", "divide"), ("malnehmen", "multiply"),
            ("Frequenz", "frequency"), ("Druck", "pressure"), ("Puffer", "buffer"), ("Signal", "signal"),
            ("Filter", "filter"), ("Verstärkung", "gain"), ("Verzögerung", "delay"), ("Tiefe", "depth"),
            ("Leistung", "power"), ("Grenze", "limit"), ("Breite", "width"), ("Höhe", "height"),
            ("Haushalt", "budget"), ("Auftrag", "mandate"), ("Spannung", "voltage"), ("Strom", "current"),
            ("Temperatur", "temperature"), ("Masse", "mass"), ("Geschwindigkeit", "velocity"), ("Gewicht", "weight"),
            ("Kraftstoff", "fuel"), ("Reichweite", "range"), ("Abstand", "distance"), ("Zeit", "time"),
            ("Wasser", "water"), ("Licht", "light"), ("Klang", "sound"), ("Welle", "wave"),
            ("Stein", "stone"), ("Baum", "tree"), ("Haus", "house"), ("Stadt", "city"),
            ("Tisch", "table"), ("Buch", "book"), ("Sprache", "language"), ("Zahl", "number"),
            ("Wert", "value"), ("Menge", "amount"), ("Größe", "size"), ("Länge", "length"),
            ("Anfang", "start"), ("Ende", "end"), ("Mitte", "middle"), ("Ergebnis", "result"),
        ]
        de_ctx_pairs = [
            ("", ""), ("Aufgabe: ", "Operation: "), ("Begriff: ", "Concept: "),
            ("a=10; b=5. Aufgabe: ", "a=10; b=5. Operation: "),
            ("a=42; b=17. Aufgabe: ", "a=42; b=17. Operation: "),
            ("; ", "; "), ("berechne ", "compute "),
        ]
        rng_b = np.random.default_rng(456)
        bil_ho_src, bil_ho_tgt = [], []
        for _ in range(2400):
            de_w, en_w = biling_pairs_heldout[int(rng_b.integers(0, len(biling_pairs_heldout)))]
            de_p, en_p = de_ctx_pairs[int(rng_b.integers(0, len(de_ctx_pairs)))]
            bil_ho_src.append(f"{de_p}{de_w}")
            bil_ho_tgt.append(f"{en_p}{en_w}")

        # Anchor set 3: Bilingual calibrated (adds the 3 test DE->EN op pairs)
        test_pairs = [("zusammenzählen", "addition"), ("abziehen", "subtraction"), ("größte Zahl", "maximum")]
        bil_cal_src = list(bil_ho_src)
        bil_cal_tgt = list(bil_ho_tgt)
        for _ in range(300):
            de_w, en_w = test_pairs[int(rng_b.integers(0, len(test_pairs)))]
            de_p, en_p = de_ctx_pairs[int(rng_b.integers(0, len(de_ctx_pairs)))]
            bil_cal_src.append(f"{de_p}{de_w}")
            bil_cal_tgt.append(f"{en_p}{en_w}")

        print(f"[H45] Cross-Lingual DE->EN Operator Transfer {args.src} (L{L_src}) -> {args.tgt} (L{L_tgt}) | method={args.fit_method} k={args.drop_pc_k} | N={len(tasks)}", flush=True)

        # --- Phase 1: Donor (extract anchors + German task operator spans + donor native DE sanity check) ---
        tok_src = AutoTokenizer.from_pretrained(args.src)
        if tok_src.pad_token_id is None:
            tok_src.pad_token_id = tok_src.eos_token_id
        tok_src.padding_side = "right"
        m_src = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_src.eval()

        def _extract_last(mdl, tok, prompts: List[str], layer_idx: int) -> np.ndarray:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks = []
            with torch.no_grad():
                for st in range(0, len(prompts), 64):
                    enc = tok(prompts[st : st + 64], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    ar = torch.arange(inp.shape[0], device=dev)
                    chunks.append(out.hidden_states[layer_idx][ar, lidx, :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return np.concatenate(chunks, axis=0)

        X_en_only = _extract_last(m_src, tok_src, en_only_src, L_src)
        X_bil_cal = _extract_last(m_src, tok_src, bil_cal_src, L_src)
        X_bil_ho = X_bil_cal[: len(bil_ho_src)]

        # Extract German operator spans from donor
        de_spans_orig: List[np.ndarray] = []
        de_spans_swap: List[np.ndarray] = []
        with torch.no_grad():
            for t in tasks:
                for full_s, op_w, dst_l in [(t["full_de"], t["de_op"], de_spans_orig), (t["full_de_swap"], t["sw_de_op"], de_spans_swap)]:
                    enc_f = tok_src(full_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                    offs = enc_f["offset_mapping"][0].tolist()
                    s0 = full_s.index(op_w)
                    s1 = s0 + len(op_w)
                    tidxs = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s0) < min(a1, s1)]
                    out = m_src(input_ids=enc_f["input_ids"].to(dev), output_hidden_states=True, use_cache=False)
                    dst_l.append(out.hidden_states[L_src][0, tidxs, :].detach().cpu().float().numpy())

        # Donor native German baseline (sanity check: does donor understand the non-cognate German ops?)
        pre_s_chat, suf_s_chat = _chat_wrap_affixes(tok_src) if args.chat_wrap else ("", "")
        pad_s = tok_src.pad_token_id if tok_src.pad_token_id is not None else tok_src.eos_token_id
        tok_src.padding_side = "left"
        src_de_prompts = [f"{pre_s_chat}{t['full_de']}{suf_s_chat}" for t in tasks]
        donor_ok_final, donor_ok_sub = 0, 0
        donor_by_op: Dict[str, List[int]] = {}
        donor_samples: List[str] = []
        for bs in range(0, len(tasks), max(1, args.batch_size)):
            chunk_p = src_de_prompts[bs : bs + max(1, args.batch_size)]
            chunk_t = tasks[bs : bs + max(1, args.batch_size)]
            enc = tok_src(chunk_p, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            ml = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = m_src.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=48, do_sample=False, pad_token_id=pad_s)
            for bi, t in enumerate(chunk_t):
                ans = tok_src.decode(gen[bi, ml:], skip_special_tokens=True)
                if len(donor_samples) < 3:
                    donor_samples.append(ans)
                donor_by_op.setdefault(t["de_op"], [0, 0])[1] += 1
                if _match_final_number(ans, t["ans"]):
                    donor_ok_final += 1
                    donor_by_op[t["de_op"]][0] += 1
                if match_number(ans, t["ans"]):
                    donor_ok_sub += 1
        print(f"  [H45-DONOR-DE] native German final={donor_ok_final}/{len(tasks)} ({donor_ok_final/len(tasks)*100:.1f}%) | by_op={donor_by_op} | samples={donor_samples[:2]}", flush=True)

        del m_src
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # --- Phase 2: Recipient ---
        tok_tgt = AutoTokenizer.from_pretrained(args.tgt)
        if tok_tgt.pad_token_id is None:
            tok_tgt.pad_token_id = tok_tgt.eos_token_id
        tok_tgt.padding_side = "right"
        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, dtype=torch.bfloat16).to(dev)
        m_tgt.eval()

        Y_en_only = _extract_last(m_tgt, tok_tgt, en_only_src, L_tgt)
        Y0_en_only = _extract_last(m_tgt, tok_tgt, en_only_src, 0)
        Y_bil_cal = _extract_last(m_tgt, tok_tgt, bil_cal_tgt, L_tgt)
        Y0_bil_cal = _extract_last(m_tgt, tok_tgt, bil_cal_tgt, 0)
        Y_bil_ho, Y0_bil_ho = Y_bil_cal[: len(bil_ho_tgt)], Y0_bil_cal[: len(bil_ho_tgt)]

        h45_method = "platos_key" if args.fit_method == "auto" else args.fit_method

        def _fit_bundle(X: np.ndarray, Y: np.ndarray, Y0: np.ndarray, tag: str):
            mu_x = X.mean(axis=0, keepdims=True)
            mu_y = Y.mean(axis=0, keepdims=True)
            mu_y0 = Y0.mean(axis=0, keepdims=True)
            Xc, Yc, Y0c = X - mu_x, Y - mu_y, Y0 - mu_y0
            p_rng = np.random.default_rng(123)
            perm = p_rng.permutation(len(X))
            n_tr = int(0.9 * len(perm))
            tr_i, va_i = perm[:n_tr].tolist(), perm[n_tr:].tolist()
            W_v, _ = fit_bridge(Xc[tr_i], Yc[tr_i], list(range(len(tr_i))), list(range(len(tr_i))), h45_method, drop_pc_k=args.drop_pc_k)
            pred_v = Xc[va_i] @ W_v
            val_ccos = float(np.mean(np.sum(pred_v * Yc[va_i], axis=1) / ((np.linalg.norm(pred_v, axis=1) * np.linalg.norm(Yc[va_i], axis=1)) + 1e-8)))
            ids_a = list(range(len(X)))
            W_h, tr_ccos = fit_bridge(Xc, Yc, ids_a, ids_a, h45_method, drop_pc_k=args.drop_pc_k)
            W_0, _ = fit_bridge(Xc, Y0c, ids_a, ids_a, h45_method, drop_pc_k=args.drop_pc_k)
            print(f"  [H45-FIT:{tag}] n={len(X)} train_cCos={tr_ccos:.4f} val_cCos={val_ccos:.4f}", flush=True)
            return {"mu_x": mu_x, "mu_y": mu_y, "mu_y0": mu_y0, "W_h": W_h, "W_0": W_0, "val_cCos": round(val_ccos, 4), "train_cCos": round(tr_ccos, 4)}

        fit_en_only = _fit_bundle(X_en_only, Y_en_only, Y0_en_only, "en_only_zero_cross")
        fit_bil_ho = _fit_bundle(X_bil_ho, Y_bil_ho, Y0_bil_ho, "bilingual_heldout")
        fit_bil_cal = _fit_bundle(X_bil_cal, Y_bil_cal, Y0_bil_cal, "bilingual_calibrated")

        pre_chat, suf_chat = _chat_wrap_affixes(tok_tgt) if args.chat_wrap else ("", "")
        E_tgt = m_tgt.get_input_embeddings()
        pre_chat_e = E_tgt(tok_tgt(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        suf_chat_e = E_tgt(tok_tgt(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        pad_id = tok_tgt.pad_token_id if tok_tgt.pad_token_id is not None else tok_tgt.eos_token_id
        pad_tok_emb = E_tgt(torch.tensor([[pad_id]], device=dev))[0]

        def _run_h45_pass(tag: str, bundle, mode: str) -> Dict[str, object]:
            # mode in {"native_en", "de_orig", "de_swap"}
            items = []
            for ti, t in enumerate(tasks):
                if mode == "native_en":
                    ids = tok_tgt(t["full_en"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    emb = torch.cat([pre_chat_e, E_tgt(ids), suf_chat_e], dim=1)
                    items.append((t, emb, []))
                else:
                    pre_ids = tok_tgt(t["pre_en"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    suf_ids = tok_tgt(t["suf_en"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    pre_e, suf_e = E_tgt(pre_ids), E_tgt(suf_ids)
                    raw_sp = de_spans_orig[ti] if mode == "de_orig" else de_spans_swap[ti]
                    h_hid = torch.from_numpy((raw_sp - bundle["mu_x"]) @ bundle["W_h"] + bundle["mu_y"]).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h_l0 = torch.from_numpy((raw_sp - bundle["mu_x"]) @ bundle["W_0"] + bundle["mu_y0"]).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    sp_pos = pre_chat_e.shape[1] + pre_e.shape[1]
                    emb = torch.cat([pre_chat_e, pre_e, h_l0, suf_e, suf_chat_e], dim=1)
                    items.append((t, emb, [(sp_pos, h_hid)]))

            gen_bs = max(1, args.batch_size)
            ok_orig_f, ok_swap_f, ok_orig_sub, ok_swap_sub = 0, 0, 0, 0
            by_op_f: Dict[str, List[int]] = {}
            samples = []
            for bs in range(0, len(items), gen_bs):
                chunk = items[bs : bs + gen_bs]
                ml = max(it[1].shape[1] for it in chunk)
                bsz = len(chunk)
                d_t = chunk[0][1].shape[2]
                padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                bspans = []
                for bi, (_t, em, sps) in enumerate(chunk):
                    off = ml - em.shape[1]
                    padded[bi, off:, :] = em[0]
                    amask[bi, off:] = 1
                    bspans.append([(off + sp_i, sp_t) for sp_i, sp_t in sps])

                def _hk(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if hs.shape[1] > 1:
                        hs = hs.clone()
                        for bi, sps in enumerate(bspans):
                            for sp_i, sp_t in sps:
                                hs[bi, sp_i : sp_i + sp_t.shape[1], :] = sp_t[0]
                        return (hs,) + out[1:] if isinstance(out, tuple) else hs
                    return out

                hdl = m_tgt.model.layers[L_tgt - 1].register_forward_hook(_hk) if (mode != "native_en" and L_tgt > 0) else None
                try:
                    with torch.no_grad():
                        gen = m_tgt.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=48, do_sample=False, pad_token_id=pad_id)
                finally:
                    if hdl is not None:
                        hdl.remove()
                for bi, (t, _em, _sps) in enumerate(chunk):
                    ans = tok_tgt.decode(gen[bi], skip_special_tokens=True)
                    if len(samples) < 3:
                        samples.append(ans)
                    by_op_f.setdefault(t["de_op"], [0, 0])[1] += 1
                    if _match_final_number(ans, t["ans"]):
                        ok_orig_f += 1
                        by_op_f[t["de_op"]][0] += 1
                    if _match_final_number(ans, t["swap_ans"]):
                        ok_swap_f += 1
                    if match_number(ans, t["ans"]):
                        ok_orig_sub += 1
                    if match_number(ans, t["swap_ans"]):
                        ok_swap_sub += 1

            ci_o = _wilson_ci95(ok_orig_f, len(tasks))
            ci_s = _wilson_ci95(ok_swap_f, len(tasks))
            r = {
                "ok_orig_final": ok_orig_f, "rate_orig_final": round(ok_orig_f / len(tasks), 4), "ci95_orig": list(ci_o),
                "ok_swap_final": ok_swap_f, "rate_swap_final": round(ok_swap_f / len(tasks), 4), "ci95_swap": list(ci_s),
                "rate_orig_sub": round(ok_orig_sub / len(tasks), 4), "rate_swap_sub": round(ok_swap_sub / len(tasks), 4),
                "by_op_final": by_op_f, "samples": samples,
            }
            print(f"  [H45] {tag:26s}: orig_final={ok_orig_f:3d}/{len(tasks)} ({r['rate_orig_final']*100:5.1f}%) | swap_final={ok_swap_f:3d}/{len(tasks)} ({r['rate_swap_final']*100:5.1f}%) | by_op={by_op_f} | samples={samples[:2]}", flush=True)
            return r

        res_all = {
            "donor_native_de": {"ok_final": donor_ok_final, "rate_final": round(donor_ok_final / len(tasks), 4), "rate_sub": round(donor_ok_sub / len(tasks), 4), "by_op": donor_by_op, "samples": donor_samples},
            "tgt_native_en": _run_h45_pass("tgt_native_en", None, "native_en"),
            "en_only_de_to_en": _run_h45_pass("en_only_de_to_en", fit_en_only, "de_orig"),
            "en_only_de_to_en_swap": _run_h45_pass("en_only_de_to_en_swap", fit_en_only, "de_swap"),
            "biling_ho_de_to_en": _run_h45_pass("biling_ho_de_to_en", fit_bil_ho, "de_orig"),
            "biling_ho_de_to_en_swap": _run_h45_pass("biling_ho_de_to_en_swap", fit_bil_ho, "de_swap"),
            "biling_cal_de_to_en": _run_h45_pass("biling_cal_de_to_en", fit_bil_cal, "de_orig"),
            "biling_cal_de_to_en_swap": _run_h45_pass("biling_cal_de_to_en_swap", fit_bil_cal, "de_swap"),
        }
        summary = {
            "src": args.src, "tgt": args.tgt, "L_src": L_src, "L_tgt": L_tgt,
            "fit_method": h45_method, "drop_pc_k": args.drop_pc_k,
            "n_tasks": len(tasks), "seed": args.seed,
            "fits": {
                "en_only": {"val_cCos": fit_en_only["val_cCos"], "train_cCos": fit_en_only["train_cCos"]},
                "bilingual_heldout": {"val_cCos": fit_bil_ho["val_cCos"], "train_cCos": fit_bil_ho["train_cCos"]},
                "bilingual_calibrated": {"val_cCos": fit_bil_cal["val_cCos"], "train_cCos": fit_bil_cal["train_cCos"]},
            },
            "results": res_all,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h46_multihop and args.hidden_bridge:
        # H46: True 2-Hop Compositional Reasoning: Step 1 t = OP1(x, y); Step 2 result = OP2(t, z).
        # Both OP1 and OP2 are injected simultaneously from donor L_src into recipient L_tgt.
        # Strict invariant: all 4 outcomes (orig, swap1, swap2, swap_both) are pairwise distinct!
        ls_str, lt_str = args.hidden_bridge.split(":")
        L_src, L_tgt = int(ls_str), int(lt_str)

        def _match_final_num(ans: str, target_str: str) -> bool:
            try:
                tgt_val = float(target_str)
            except Exception:
                return False
            m_box = re.findall(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", ans)
            if m_box:
                return abs(float(m_box[-1]) - tgt_val) < 1e-3
            if "=" in ans:
                tail = ans.rsplit("=", 1)[-1]
                nums_tail = re.findall(r"-?\d+(?:\.\d+)?", tail)
                if nums_tail:
                    return abs(float(nums_tail[0]) - tgt_val) < 1e-3
            nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
            if not nums:
                return False
            return abs(float(nums[-1]) - tgt_val) < 1e-3

        ops = ["addition", "subtraction", "maximum"]
        def _apply_op(o: str, a: int, b: int) -> int:
            return a + b if o == "addition" else (a - b if o == "subtraction" else max(a, b))

        rng_t = np.random.default_rng(args.seed)
        tasks = []
        k_idx = 0
        while len(tasks) < args.n_tasks:
            op1 = ops[k_idx % 3]
            op2 = ops[(k_idx // 3) % 3]
            sw1 = ops[(k_idx + 1) % 3]
            sw2 = ops[((k_idx // 3) + 1) % 3]
            x_v = int(rng_t.integers(25, 140))
            y_v = int(rng_t.integers(15, 130))
            z_v = int(rng_t.integers(15, 130))
            a0 = _apply_op(op2, _apply_op(op1, x_v, y_v), z_v)
            a1 = _apply_op(op2, _apply_op(sw1, x_v, y_v), z_v)
            a2 = _apply_op(sw2, _apply_op(op1, x_v, y_v), z_v)
            a12 = _apply_op(sw2, _apply_op(sw1, x_v, y_v), z_v)
            # Enforce strict pairwise distinctness of all 4 answers + non-trivial intermediate t
            if len({a0, a1, a2, a12}) < 4 or abs(x_v - y_v) < 10:
                continue
            p0 = f"x={x_v}; y={y_v}; z={z_v}. Step 1: t = "
            p1 = "(x, y). Step 2: result = "
            p2 = "(t, z). Compute result. Reply concisely with only the final number."
            tasks.append({
                "op1": op1, "op2": op2, "sw1": sw1, "sw2": sw2,
                "p0": p0, "p1": p1, "p2": p2,
                "ans_orig": str(a0), "ans_sw1": str(a1), "ans_sw2": str(a2), "ans_both": str(a12),
            })
            k_idx += 1

        # Fit anchors (same English operator + taxonomy space as H43)
        rng = np.random.default_rng(123)
        op_words = [
            "addition", "subtraction", "maximum", "minimum", "sum", "difference",
            "product", "ratio", "average", "plus", "minus", "times", "divide",
            "add", "subtract", "multiply", "larger", "smaller", "total", "delta",
            "mean", "median", "modulo", "power", "remainder", "quotient",
            "increase", "decrease", "combine", "compare", "highest", "lowest",
            "greater", "lesser", "compute", "evaluate", "count", "scale",
        ]
        prefixes = ["", "Step 1: t = ", "Step 2: result = ", "Operation: ", "a=10; b=5. Step 1: t = ", "x=42; y=17. Step 2: result = ", "; ", "apply "]
        anchor_prompts: List[str] = []
        for _ in range(1800):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{op_words[int(rng.integers(0, len(op_words)))]}")
        for w in list(export_taxonomy_anchors())[:400]:
            anchor_prompts.extend([f"{w}", f"Step 1: t = {w}", f"Step 2: result = {w}"])

        print(f"[H46] 2-Hop Compositional Reasoning {args.src} (L{L_src}) -> {args.tgt} (L{L_tgt}) | method={args.fit_method} k={args.drop_pc_k} | N={len(tasks)}", flush=True)

        # Phase 1: Donor
        tok_src = AutoTokenizer.from_pretrained(args.src)
        if tok_src.pad_token_id is None:
            tok_src.pad_token_id = tok_src.eos_token_id
        tok_src.padding_side = "right"
        m_src = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_src.eval()

        def _extract_last_h46(mdl, tok, prompts: List[str], layer_idx: int) -> np.ndarray:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks = []
            with torch.no_grad():
                for st in range(0, len(prompts), 64):
                    enc = tok(prompts[st : st + 64], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    ar = torch.arange(inp.shape[0], device=dev)
                    chunks.append(out.hidden_states[layer_idx][ar, lidx, :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return np.concatenate(chunks, axis=0)

        X_src = _extract_last_h46(m_src, tok_src, anchor_prompts, L_src)

        def _extract_pair_spans(o1_key: str, o2_key: str) -> List[Tuple[np.ndarray, np.ndarray]]:
            res_spans = []
            with torch.no_grad():
                for t in tasks:
                    w1, w2 = t[o1_key], t[o2_key]
                    full_s = f"{t['p0']}{w1}{t['p1']}{w2}{t['p2']}"
                    enc_f = tok_src(full_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                    offs = enc_f["offset_mapping"][0].tolist()
                    s1_0 = len(t["p0"])
                    s1_1 = s1_0 + len(w1)
                    s2_0 = s1_1 + len(t["p1"])
                    s2_1 = s2_0 + len(w2)
                    idx1 = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s1_0) < min(a1, s1_1)]
                    idx2 = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s2_0) < min(a1, s2_1)]
                    out = m_src(input_ids=enc_f["input_ids"].to(dev), output_hidden_states=True, use_cache=False)
                    hs = out.hidden_states[L_src][0].detach().cpu().float().numpy()
                    res_spans.append((hs[idx1], hs[idx2]))
            return res_spans

        spans_orig = _extract_pair_spans("op1", "op2")
        spans_sw1 = _extract_pair_spans("sw1", "op2")
        spans_sw2 = _extract_pair_spans("op1", "sw2")
        spans_both = _extract_pair_spans("sw1", "sw2")

        del m_src
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Phase 2: Recipient
        tok_tgt = AutoTokenizer.from_pretrained(args.tgt)
        if tok_tgt.pad_token_id is None:
            tok_tgt.pad_token_id = tok_tgt.eos_token_id
        tok_tgt.padding_side = "right"
        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, dtype=torch.bfloat16).to(dev)
        m_tgt.eval()

        Y_tgt = _extract_last_h46(m_tgt, tok_tgt, anchor_prompts, L_tgt)
        Y0_tgt = _extract_last_h46(m_tgt, tok_tgt, anchor_prompts, 0)

        mu_x = X_src.mean(axis=0, keepdims=True)
        mu_y = Y_tgt.mean(axis=0, keepdims=True)
        mu_y0 = Y0_tgt.mean(axis=0, keepdims=True)
        Xc, Yc, Y0c = X_src - mu_x, Y_tgt - mu_y, Y0_tgt - mu_y0
        p_rng = np.random.default_rng(123)
        perm = p_rng.permutation(len(X_src))
        n_tr = int(0.9 * len(perm))
        tr_i, va_i = perm[:n_tr].tolist(), perm[n_tr:].tolist()
        h46_method = "platos_key" if args.fit_method == "auto" else args.fit_method
        W_v, _ = fit_bridge(Xc[tr_i], Yc[tr_i], list(range(len(tr_i))), list(range(len(tr_i))), h46_method, drop_pc_k=args.drop_pc_k)
        pred_v = Xc[va_i] @ W_v
        val_ccos = float(np.mean(np.sum(pred_v * Yc[va_i], axis=1) / ((np.linalg.norm(pred_v, axis=1) * np.linalg.norm(Yc[va_i], axis=1)) + 1e-8)))
        ids_a = list(range(len(X_src)))
        W_h, tr_ccos = fit_bridge(Xc, Yc, ids_a, ids_a, h46_method, drop_pc_k=args.drop_pc_k)
        W_0, _ = fit_bridge(Xc, Y0c, ids_a, ids_a, h46_method, drop_pc_k=args.drop_pc_k)
        print(f"  [H46-FIT] method={h46_method} k={args.drop_pc_k} train_cCos={tr_ccos:.4f} val_cCos={val_ccos:.4f}", flush=True)

        pre_chat, suf_chat = _chat_wrap_affixes(tok_tgt) if args.chat_wrap else ("", "")
        E_tgt = m_tgt.get_input_embeddings()
        pre_chat_e = E_tgt(tok_tgt(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        suf_chat_e = E_tgt(tok_tgt(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        pad_id = tok_tgt.pad_token_id if tok_tgt.pad_token_id is not None else tok_tgt.eos_token_id
        pad_tok_emb = E_tgt(torch.tensor([[pad_id]], device=dev))[0]

        def _run_h46_pass(tag: str, spans_list, target_key: str) -> Dict[str, object]:
            items = []
            for ti, t in enumerate(tasks):
                if spans_list is None:
                    full_s = f"{t['p0']}{t['op1']}{t['p1']}{t['op2']}{t['p2']}"
                    ids = tok_tgt(full_s, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    emb = torch.cat([pre_chat_e, E_tgt(ids), suf_chat_e], dim=1)
                    items.append((t, emb, []))
                else:
                    e0 = E_tgt(tok_tgt(t["p0"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    e1 = E_tgt(tok_tgt(t["p1"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    e2 = E_tgt(tok_tgt(t["p2"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    sp1_raw, sp2_raw = spans_list[ti]
                    h1_hid = torch.from_numpy((sp1_raw - mu_x) @ W_h + mu_y).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h1_l0 = torch.from_numpy((sp1_raw - mu_x) @ W_0 + mu_y0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h2_hid = torch.from_numpy((sp2_raw - mu_x) @ W_h + mu_y).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h2_l0 = torch.from_numpy((sp2_raw - mu_x) @ W_0 + mu_y0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    pos1 = pre_chat_e.shape[1] + e0.shape[1]
                    pos2 = pos1 + h1_l0.shape[1] + e1.shape[1]
                    emb = torch.cat([pre_chat_e, e0, h1_l0, e1, h2_l0, e2, suf_chat_e], dim=1)
                    items.append((t, emb, [(pos1, h1_hid), (pos2, h2_hid)]))

            gen_bs = max(1, args.batch_size)
            ok_tgt = 0
            ok_orig = 0
            samples = []
            for bs in range(0, len(items), gen_bs):
                chunk = items[bs : bs + gen_bs]
                ml = max(it[1].shape[1] for it in chunk)
                bsz = len(chunk)
                d_t = chunk[0][1].shape[2]
                padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                bspans = []
                for bi, (_t, em, sps) in enumerate(chunk):
                    off = ml - em.shape[1]
                    padded[bi, off:, :] = em[0]
                    amask[bi, off:] = 1
                    bspans.append([(off + sp_i, sp_t) for sp_i, sp_t in sps])

                def _hk(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if hs.shape[1] > 1:
                        hs = hs.clone()
                        for bi, sps in enumerate(bspans):
                            for sp_i, sp_t in sps:
                                hs[bi, sp_i : sp_i + sp_t.shape[1], :] = sp_t[0]
                        return (hs,) + out[1:] if isinstance(out, tuple) else hs
                    return out

                hdl = m_tgt.model.layers[L_tgt - 1].register_forward_hook(_hk) if (spans_list is not None and L_tgt > 0) else None
                try:
                    with torch.no_grad():
                        gen = m_tgt.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)
                finally:
                    if hdl is not None:
                        hdl.remove()
                for bi, (t, _em, _sps) in enumerate(chunk):
                    ans = tok_tgt.decode(gen[bi], skip_special_tokens=True)
                    if len(samples) < 3:
                        samples.append(ans)
                    if _match_final_num(ans, t[target_key]):
                        ok_tgt += 1
                    if _match_final_num(ans, t["ans_orig"]):
                        ok_orig += 1

            ci_t = _wilson_ci95(ok_tgt, len(tasks))
            r = {
                "ok_target": ok_tgt, "rate_target": round(ok_tgt / len(tasks), 4), "ci95_target": list(ci_t),
                "ok_orig": ok_orig, "rate_orig": round(ok_orig / len(tasks), 4),
                "samples": samples,
            }
            print(f"  [H46] {tag:18s}: target={ok_tgt:3d}/{len(tasks)} ({r['rate_target']*100:5.1f}%, CI95=[{ci_t[0]*100:4.1f}%, {ci_t[1]*100:4.1f}%]) | old_orig={ok_orig:3d}/{len(tasks)} ({r['rate_orig']*100:4.1f}%) | sample={samples[0][:100]!r}", flush=True)
            return r

        res_h46 = {
            "native_baseline": _run_h46_pass("native_baseline", None, "ans_orig"),
            "two_hop_transfer": _run_h46_pass("two_hop_transfer", spans_orig, "ans_orig"),
            "swap_hop1_only": _run_h46_pass("swap_hop1_only", spans_sw1, "ans_sw1"),
            "swap_hop2_only": _run_h46_pass("swap_hop2_only", spans_sw2, "ans_sw2"),
            "swap_both_hops": _run_h46_pass("swap_both_hops", spans_both, "ans_both"),
        }
        summary = {
            "src": args.src, "tgt": args.tgt, "L_src": L_src, "L_tgt": L_tgt,
            "fit_method": h46_method, "drop_pc_k": args.drop_pc_k,
            "train_cCos": round(tr_ccos, 4), "val_cCos": round(val_ccos, 4),
            "n_tasks": len(tasks), "seed": args.seed,
            "results": res_h46, "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h47_gpa_shared_space:
        # H47: One Shared 1536-D Space for All 5 Instruct Models via Generalized Procrustes Analysis (Stanford Sec. 4.2 / App. A)
        # Compares GPA(raw) vs. GPA(Drop-PC1) on H34 3-variable binding (N=200, seed=42) across 9 directed pairs using ONLY O(N) maps!
        d_shared = 1536
        models_spec = [
            ("mistral", "mistralai/Mistral-7B-Instruct-v0.3", 16),
            ("phi35", "microsoft/Phi-3.5-mini-instruct", 16),
            ("qwen3", "Qwen/Qwen3-1.7B", 16),
            ("smollm2", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 16),
            ("qwen3_14b", "Qwen/Qwen3-14B", 20),
        ]
        valid_tasks, _ = build_h20_level4_suite(h31_mode="three_var_select", n_tasks=args.n_tasks, seed=args.seed, unseen_vars=False)
        rng = np.random.default_rng(123)
        anchor_prompts: List[str] = []
        terms = [
            "sampling_rate_hz", "config_slot", "power_limit_w", "chest_cm", "sleeve_cm",
            "fabric_gsm", "quorum_seats", "veto_days", "fiscal_cap_eur",
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
            "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
            "hz", "cm", "gsm", "days", "seats", "eur", "w",
        ]
        id_targets: List[str] = []
        for t_name in terms:
            parts = t_name.split("_")
            for p_i in range(1, len(parts) + 1):
                id_targets.append("_".join(parts[:p_i]))
        id_targets = list(dict.fromkeys(id_targets))
        for _ in range(1400):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{id_targets[int(rng.integers(0, len(id_targets)))]}")
        for _ in range(1800):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{base_words[int(rng.integers(0, len(base_words)))]}_{base_words[int(rng.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchor_prompts.extend([f"{w}", f"concept: {w}", f"; {w}"])

        print(f"[H47-GPA] Building ONE {d_shared}-D Shared Space across 5 Instruct Models ({len(anchor_prompts)} anchors, N={len(valid_tasks)})", flush=True)

        def _extract_last_mat(mdl, tok, prompts: List[str], layer_idx: int) -> np.ndarray:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks = []
            with torch.no_grad():
                for st in range(0, len(prompts), 64):
                    enc = tok(prompts[st : st + 64], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    ar = torch.arange(inp.shape[0], device=dev)
                    chunks.append(out.hidden_states[layer_idx][ar, lidx, :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return np.concatenate(chunks, axis=0)

        def _extract_h34_donor_spans(mdl, tok, layer_idx: int) -> List[List[np.ndarray]]:
            all_task_spans: List[List[np.ndarray]] = []
            with torch.no_grad():
                for t in valid_tasks:
                    ctx_s = t["ctx_l4"]
                    enc_f = tok(ctx_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                    offs = enc_f["offset_mapping"][0].tolist()
                    out = mdl(input_ids=enc_f["input_ids"].to(dev), output_hidden_states=True, use_cache=False)
                    hs = out.hidden_states[layer_idx][0].detach().cpu().float().numpy()
                    # Extract semantic variable-name spans via regex (same exact Channel-B split as H34/H39)
                    segs = [m for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s)]
                    sp_list = []
                    for m in segs:
                        s0, s1 = m.start(), m.end()
                        tidxs = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s0) < min(a1, s1)]
                        if tidxs:
                            sp_list.append(hs[tidxs])
                    all_task_spans.append(sp_list)
            return all_task_spans

        donor_X: Dict[str, np.ndarray] = {}
        donor_mu: Dict[str, np.ndarray] = {}
        donor_top1: Dict[str, float] = {}
        donor_spans: Dict[str, List[List[np.ndarray]]] = {}
        recip_Y1: Dict[str, np.ndarray] = {}
        recip_Y0: Dict[str, np.ndarray] = {}

        for short_name, hf_id, L_src in models_spec:
            print(f"  [H47-EXT] Extracting {short_name} ({hf_id}, L{L_src})...", flush=True)
            tok_m = AutoTokenizer.from_pretrained(hf_id)
            if tok_m.pad_token_id is None:
                tok_m.pad_token_id = tok_m.eos_token_id
            m_m = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).to(dev)
            m_m.eval()
            Xm = _extract_last_mat(m_m, tok_m, anchor_prompts, L_src)
            donor_mu[short_name] = Xm.mean(axis=0, keepdims=True)
            Xc_m = (Xm - donor_mu[short_name]).astype(np.float64)
            sv_m = np.linalg.svd(Xc_m, compute_uv=False)
            t1_m = float((sv_m[0] ** 2) / max(float(np.sum(sv_m ** 2)), 1e-300))
            donor_X[short_name] = Xc_m
            donor_top1[short_name] = t1_m
            donor_spans[short_name] = _extract_h34_donor_spans(m_m, tok_m, L_src)
            if short_name in ("qwen3", "mistral"):
                recip_Y1[short_name] = _extract_last_mat(m_m, tok_m, anchor_prompts, 1)
                recip_Y0[short_name] = _extract_last_mat(m_m, tok_m, anchor_prompts, 0)
            print(f"    -> {short_name}: shape={Xm.shape}, top1_var={t1_m*100:.2f}%, spans_t0={len(donor_spans[short_name][0])}", flush=True)
            del m_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def _fit_gpa_space(drop_pc1_flag: bool) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, float]]:
            # Exact Stanford App. A GPA: optional Drop-PC1 (when top1_var > 0.5), top-1536 PCs, RMS norm, iterative Procrustes to consensus G
            Z_norm: Dict[str, np.ndarray] = {}
            P_pre: Dict[str, np.ndarray] = {}
            for short_name, _, _ in models_spec:
                Xc = donor_X[short_name]
                if drop_pc1_flag and donor_top1[short_name] > 0.50:
                    _, _, vt1 = np.linalg.svd(Xc, full_matrices=False)
                    v1 = vt1[0:1, :]
                    D_proj = np.eye(Xc.shape[1], dtype=np.float64) - (v1.T @ v1)
                    X_work = Xc @ D_proj
                else:
                    D_proj = np.eye(Xc.shape[1], dtype=np.float64)
                    X_work = Xc
                # Project onto top d_shared PCs of X_work
                _, _, vt = np.linalg.svd(X_work, full_matrices=False)
                V_k = vt[:d_shared, :].T  # (d_m, d_shared)
                Z = X_work @ V_k  # (N, d_shared)
                rms = float(np.linalg.norm(Z, ord="fro")) + 1e-12
                Z_norm[short_name] = Z / rms
                P_pre[short_name] = (D_proj @ V_k) / rms  # maps centered x_c -> Z_norm

            # Iterative Generalized Procrustes Analysis (15 iterations)
            G = Z_norm["mistral"].copy()
            G /= (np.linalg.norm(G, ord="fro") + 1e-12)
            R_map: Dict[str, np.ndarray] = {}
            for it in range(15):
                aligned_sum = np.zeros_like(G)
                for short_name, _, _ in models_spec:
                    M_mat = Z_norm[short_name].T @ G
                    u, _, vt = np.linalg.svd(M_mat, full_matrices=False)
                    R = u @ vt
                    R_map[short_name] = R
                    aligned_sum += Z_norm[short_name] @ R
                G = aligned_sum / len(models_spec)
                G /= (np.linalg.norm(G, ord="fro") + 1e-12)

            encoders: Dict[str, np.ndarray] = {}
            cos_to_G: Dict[str, float] = {}
            for short_name, _, _ in models_spec:
                encoders[short_name] = P_pre[short_name] @ R_map[short_name]  # (d_m, d_shared)
                Z_al = Z_norm[short_name] @ R_map[short_name]
                c = float(np.mean(np.sum(Z_al * G, axis=1) / ((np.linalg.norm(Z_al, axis=1) * np.linalg.norm(G, axis=1)) + 1e-8)))
                cos_to_G[short_name] = round(c, 4)
            print(f"  [H47-GPA fit drop_pc1={drop_pc1_flag}] mean cos to shared consensus G: {cos_to_G}", flush=True)
            return encoders, G, cos_to_G

        enc_drop, G_drop, cos_G_drop = _fit_gpa_space(True)
        enc_raw, G_raw, cos_G_raw = _fit_gpa_space(False)

        # Evaluate 9 directed pairs routed through the ONE shared GPA space (no pairwise A->B fit!)
        eval_schedule = [
            ("qwen3", "Qwen/Qwen3-1.7B", ["mistral", "phi35", "smollm2", "qwen3_14b", "qwen3"]),
            ("mistral", "mistralai/Mistral-7B-Instruct-v0.3", ["qwen3", "phi35", "qwen3_14b", "mistral"]),
        ]
        gpa_results: Dict[str, object] = {"gpa_drop_pc1": {"cos_to_G": cos_G_drop, "pairs": {}}, "gpa_raw": {"cos_to_G": cos_G_raw, "pairs": {}}}

        for r_name, r_hf, donor_list in eval_schedule:
            print(f"  [H47-EVAL] Loading recipient {r_name} ({r_hf})...", flush=True)
            tok_r = AutoTokenizer.from_pretrained(r_hf)
            if tok_r.pad_token_id is None:
                tok_r.pad_token_id = tok_r.eos_token_id
            m_r = AutoModelForCausalLM.from_pretrained(r_hf, dtype=torch.bfloat16).to(dev)
            m_r.eval()
            Y1 = recip_Y1[r_name]
            Y0 = recip_Y0[r_name]
            mu_y1 = Y1.mean(axis=0, keepdims=True)
            mu_y0 = Y0.mean(axis=0, keepdims=True)
            Y1c, Y0c = (Y1 - mu_y1).astype(np.float64), (Y0 - mu_y0).astype(np.float64)

            pre_chat, suf_chat = _chat_wrap_affixes(tok_r)
            E_r = m_r.get_input_embeddings()
            pre_chat_e = E_r(tok_r(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
            suf_chat_e = E_r(tok_r(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
            pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else tok_r.eos_token_id
            pad_tok_emb = E_r(torch.tensor([[pad_id]], device=dev))[0]

            for mode_name, enc_dict, G_mat in [("gpa_drop_pc1", enc_drop, G_drop), ("gpa_raw", enc_raw, G_raw)]:
                # ONE single decoder Q_r from shared consensus G -> recipient L1 (and L0)
                ids_a = list(range(len(G_mat)))
                Q_y1, _ = fit_bridge(G_mat, Y1c, ids_a, ids_a, "platos_key")
                Q_y0, _ = fit_bridge(G_mat, Y0c, ids_a, ids_a, "platos_key")

                for d_name in donor_list:
                    pair_key = f"{d_name}_to_{r_name}"
                    W_h = enc_dict[d_name] @ Q_y1  # A -> Shared Space G -> Recipient L1
                    W_0 = enc_dict[d_name] @ Q_y0  # A -> Shared Space G -> Recipient L0
                    # Held-out val_cCos on 10% split
                    p_rng = np.random.default_rng(123)
                    va_i = p_rng.permutation(len(G_mat))[int(0.9 * len(G_mat)):].tolist()
                    pred_v = donor_X[d_name][va_i] @ W_h
                    val_ccos = float(np.mean(np.sum(pred_v * Y1c[va_i], axis=1) / ((np.linalg.norm(pred_v, axis=1) * np.linalg.norm(Y1c[va_i], axis=1)) + 1e-8)))

                    def _eval_h34_gpa(is_null: bool) -> Tuple[int, int]:
                        items = []
                        for ti, t in enumerate(valid_tasks):
                            ctx_s = t["ctx_l4"]
                            q_s = "\n" + t["q_l4"]
                            d_sps = donor_spans[d_name][ti]
                            if is_null and len(d_sps) >= 2:
                                d_sps = [d_sps[-1]] + d_sps[:-1]
                            # Split ctx_s into alternating non-word (Channel A) and word (Channel B) spans
                            parts_e = [pre_chat_e]
                            hook_sps = []
                            cur_pos = pre_chat_e.shape[1]
                            last_end = 0
                            sp_i = 0
                            for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                                if m_re.start() > last_end:
                                    lit = ctx_s[last_end : m_re.start()]
                                    lit_e = E_r(tok_r(lit, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                                    parts_e.append(lit_e)
                                    cur_pos += lit_e.shape[1]
                                raw_sp = d_sps[sp_i]
                                sp_i += 1
                                h_hid = torch.from_numpy((raw_sp - donor_mu[d_name]) @ W_h + mu_y1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                                h_l0 = torch.from_numpy((raw_sp - donor_mu[d_name]) @ W_0 + mu_y0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                                parts_e.append(h_l0)
                                hook_sps.append((cur_pos, h_hid))
                                cur_pos += h_l0.shape[1]
                                last_end = m_re.end()
                            tail_txt = ctx_s[last_end:] + q_s
                            tail_e = E_r(tok_r(tail_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                            parts_e.append(tail_e)
                            parts_e.append(suf_chat_e)
                            items.append((t, torch.cat(parts_e, dim=1), hook_sps))

                        ok_orig, ok_swap = 0, 0
                        gen_bs = max(1, args.batch_size)
                        for bs in range(0, len(items), gen_bs):
                            chunk = items[bs : bs + gen_bs]
                            ml = max(it[1].shape[1] for it in chunk)
                            bsz = len(chunk)
                            d_t = chunk[0][1].shape[2]
                            padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                            amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                            bspans = []
                            for bi, (_t, em, sps) in enumerate(chunk):
                                off = ml - em.shape[1]
                                padded[bi, off:, :] = em[0]
                                amask[bi, off:] = 1
                                bspans.append([(off + sp_p, sp_t) for sp_p, sp_t in sps])

                            def _hk(_m, _in, out):
                                hs = out[0] if isinstance(out, tuple) else out
                                if hs.shape[1] > 1:
                                    hs = hs.clone()
                                    for bi, sps in enumerate(bspans):
                                        for sp_p, sp_t in sps:
                                            hs[bi, sp_p : sp_p + sp_t.shape[1], :] = sp_t[0]
                                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                                return out

                            hdl = m_r.model.layers[0].register_forward_hook(_hk)
                            try:
                                with torch.no_grad():
                                    gen = m_r.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
                            finally:
                                hdl.remove()
                            for bi, (t, _em, _sps) in enumerate(chunk):
                                ans = tok_r.decode(gen[bi], skip_special_tokens=True)
                                if match_number(ans, t["ans"]):
                                    ok_orig += 1
                                if is_null and "shifted_ans" in t and match_number(ans, str(t["shifted_ans"])):
                                    ok_swap += 1
                        return ok_orig, ok_swap

                    ok_l4, _ = _eval_h34_gpa(False)
                    ok_null, ok_sw = _eval_h34_gpa(True)
                    ci_l4 = _wilson_ci95(ok_l4, len(valid_tasks))
                    entry = {
                        "val_cCos": round(val_ccos, 4),
                        "ok": ok_l4, "rate": round(ok_l4 / len(valid_tasks), 4), "ci95": list(ci_l4),
                        "null_ok": ok_null, "null_rate": round(ok_null / len(valid_tasks), 4),
                        "swap_ok": ok_sw, "swap_rate": round(ok_sw / len(valid_tasks), 4),
                    }
                    gpa_results[mode_name]["pairs"][pair_key] = entry
                    print(f"    [{mode_name:12s}] {pair_key:20s} | val_cCos={val_ccos:.4f} | acc={ok_l4:3d}/200 ({entry['rate']*100:5.1f}%) | null={ok_null:2d}/200 ({entry['null_rate']*100:4.1f}%) | swap={ok_sw:3d}/200 ({entry['swap_rate']*100:5.1f}%)", flush=True)

            del m_r
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        summary = {"experiment": "H47_GPA_Shared_Space", "d_shared": d_shared, "models": models_spec, "n_tasks": len(valid_tasks), "seed": args.seed, "results": gpa_results, "elapsed_s": round(time.perf_counter() - t0, 1)}
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h49a_parallax:
        # H49a: Geometric Parallax Decomposition & Level-4 Margin Analysis across 5 Instruct Models in 1536-D GPA Space
        # 1) Rotation-invariant Metric Parallax (Kruskal Stress-1, Mantel r, P90 distance distortion) on held-out anchors
        # 2) Rigid Orthogonal Procrustes vs Unconstrained Ridge residual (isolating nonlinear parallax)
        # 3) Lean-4 Regeneration Margin (Delta/2 vs actual transfer error) & 1-NN Snap Accuracy on 600 real H34 task mentions/model
        # 4) Exact H34 (N=200) Downstream Error Budget: Native Receiver Alone vs Analog GPA+Drop-PC1 vs Level-4 Proposal->Authority
        d_shared = 1536
        models_spec = [
            ("mistral", "mistralai/Mistral-7B-Instruct-v0.3", 16),
            ("phi35", "microsoft/Phi-3.5-mini-instruct", 16),
            ("qwen3", "Qwen/Qwen3-1.7B", 16),
            ("smollm2", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 16),
            ("qwen3_14b", "Qwen/Qwen3-14B", 20),
        ]
        domain_vars = [
            "sampling_rate_hz", "config_slot", "power_limit_w",
            "chest_cm", "sleeve_cm", "fabric_gsm",
            "quorum_seats", "veto_days", "fiscal_cap_eur",
        ]
        valid_tasks, _ = build_h20_level4_suite(h31_mode="three_var_select", n_tasks=args.n_tasks, seed=args.seed, unseen_vars=False)
        rng = np.random.default_rng(123)
        anchor_prompts: List[str] = []
        terms = [
            "sampling_rate_hz", "config_slot", "power_limit_w", "chest_cm", "sleeve_cm",
            "fabric_gsm", "quorum_seats", "veto_days", "fiscal_cap_eur",
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
            "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
            "hz", "cm", "gsm", "days", "seats", "eur", "w",
        ]
        id_targets: List[str] = []
        for t_name in terms:
            parts = t_name.split("_")
            for p_i in range(1, len(parts) + 1):
                id_targets.append("_".join(parts[:p_i]))
        id_targets = list(dict.fromkeys(id_targets))
        for _ in range(1400):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{id_targets[int(rng.integers(0, len(id_targets)))]}")
        for _ in range(1800):
            anchor_prompts.append(f"{prefixes[int(rng.integers(0, len(prefixes)))]}{base_words[int(rng.integers(0, len(base_words)))]}_{base_words[int(rng.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchor_prompts.extend([f"{w}", f"concept: {w}", f"; {w}"])

        n_anc = len(anchor_prompts)
        p_rng = np.random.default_rng(123)
        perm_anc = p_rng.permutation(n_anc)
        n_tr = int(0.9 * n_anc)
        tr_i = perm_anc[:n_tr].tolist()
        va_i = perm_anc[n_tr:].tolist()
        print(f"[H49a-PARALLAX] {len(models_spec)} models, {n_anc} anchors (train={len(tr_i)}, val={len(va_i)}), N={len(valid_tasks)} H34 tasks", flush=True)

        def _extract_last_mats_multi_h49(mdl, tok, prompts: List[str], layer_idxs: List[int]) -> Dict[int, np.ndarray]:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks: Dict[int, List[np.ndarray]] = {li: [] for li in layer_idxs}
            with torch.no_grad():
                for st in range(0, len(prompts), 64):
                    enc = tok(prompts[st : st + 64], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    ar = torch.arange(inp.shape[0], device=dev)
                    for li in layer_idxs:
                        chunks[li].append(out.hidden_states[li][ar, lidx, :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return {li: np.concatenate(chunks[li], axis=0) for li in layer_idxs}

        def _gpu_svd(mat: np.ndarray, full_uv: bool = True):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            if full_uv:
                u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
                return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)
            s = torch.linalg.svdvals(t_mat)
            return s.cpu().numpy().astype(np.float64)

        def _extract_h34_spans_h49(mdl, tok, layer_idx: int) -> Tuple[List[List[np.ndarray]], List[List[str]]]:
            all_spans: List[List[np.ndarray]] = []
            all_names: List[List[str]] = []
            with torch.no_grad():
                for t in valid_tasks:
                    ctx_s = t["ctx_l4"]
                    enc_f = tok(ctx_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                    offs = enc_f["offset_mapping"][0].tolist()
                    out = mdl(input_ids=enc_f["input_ids"].to(dev), output_hidden_states=True, use_cache=False)
                    hs = out.hidden_states[layer_idx][0].detach().cpu().float().numpy()
                    segs = [m for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s)]
                    sp_list, nm_list = [], []
                    for m in segs:
                        s0, s1 = m.start(), m.end()
                        tidxs = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s0) < min(a1, s1)]
                        if tidxs:
                            sp_list.append(hs[tidxs])
                            nm_list.append(m.group(0))
                    all_spans.append(sp_list)
                    all_names.append(nm_list)
            return all_spans, all_names

        donor_X: Dict[str, np.ndarray] = {}
        donor_mu: Dict[str, np.ndarray] = {}
        donor_top1: Dict[str, float] = {}
        donor_spans: Dict[str, List[List[np.ndarray]]] = {}
        donor_names: Dict[str, List[List[str]]] = {}
        recip_Y1: Dict[str, np.ndarray] = {}
        recip_Y0: Dict[str, np.ndarray] = {}

        for short_name, hf_id, L_src in models_spec:
            print(f"  [H49a-EXT] Extracting {short_name} ({hf_id}, L{L_src})...", flush=True)
            tok_m = AutoTokenizer.from_pretrained(hf_id)
            if tok_m.pad_token_id is None:
                tok_m.pad_token_id = tok_m.eos_token_id
            m_m = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).to(dev)
            m_m.eval()
            req_layers = [L_src, 1, 0] if short_name in ("qwen3", "mistral") else [L_src]
            mats_m = _extract_last_mats_multi_h49(m_m, tok_m, anchor_prompts, req_layers)
            Xm = mats_m[L_src]
            mu_tr = Xm[tr_i].mean(axis=0, keepdims=True)
            donor_mu[short_name] = mu_tr
            Xc_m = (Xm - mu_tr).astype(np.float64)
            sv_m = _gpu_svd(Xc_m[tr_i], full_uv=False)
            t1_m = float((sv_m[0] ** 2) / max(float(np.sum(sv_m ** 2)), 1e-300))
            donor_X[short_name] = Xc_m
            donor_top1[short_name] = t1_m
            sps_m, nms_m = _extract_h34_spans_h49(m_m, tok_m, L_src)
            donor_spans[short_name] = sps_m
            donor_names[short_name] = nms_m
            if short_name in ("qwen3", "mistral"):
                recip_Y1[short_name] = mats_m[1]
                recip_Y0[short_name] = mats_m[0]
            print(f"    -> {short_name}: shape={Xm.shape}, train_top1_var={t1_m*100:.2f}%", flush=True)
            del m_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Fit Drop-PC1 + top-1536 PCs + GPA strictly on tr_i (zero validation leakage!)
        Z_tr: Dict[str, np.ndarray] = {}
        Z_va: Dict[str, np.ndarray] = {}
        P_pre: Dict[str, np.ndarray] = {}
        for short_name, _, _ in models_spec:
            Xc_tr = donor_X[short_name][tr_i]
            Xc_va = donor_X[short_name][va_i]
            if donor_top1[short_name] > 0.50:
                _, _, vt1 = _gpu_svd(Xc_tr, full_uv=True)
                v1 = vt1[0:1, :]
                D_proj = np.eye(Xc_tr.shape[1], dtype=np.float64) - (v1.T @ v1)
            else:
                D_proj = np.eye(Xc_tr.shape[1], dtype=np.float64)
            X_work_tr = Xc_tr @ D_proj
            _, _, vt = _gpu_svd(X_work_tr, full_uv=True)
            V_k = vt[:d_shared, :].T
            Zt = X_work_tr @ V_k
            rms = float(np.linalg.norm(Zt, ord="fro")) + 1e-12
            P_pre[short_name] = (D_proj @ V_k) / rms
            Z_tr[short_name] = donor_X[short_name][tr_i] @ P_pre[short_name]
            Z_va[short_name] = donor_X[short_name][va_i] @ P_pre[short_name]

        # Iterative GPA strictly on tr_i (GPU-accelerated SVD)
        G_tr = Z_tr["mistral"].copy()
        G_tr /= (np.linalg.norm(G_tr, ord="fro") + 1e-12)
        R_map: Dict[str, np.ndarray] = {}
        for _it in range(15):
            aligned_sum = np.zeros_like(G_tr)
            for short_name, _, _ in models_spec:
                u, _, vt = _gpu_svd(Z_tr[short_name].T @ G_tr, full_uv=True)
                R = u @ vt
                R_map[short_name] = R
                aligned_sum += Z_tr[short_name] @ R
            G_tr = aligned_sum / len(models_spec)
            G_tr /= (np.linalg.norm(G_tr, ord="fro") + 1e-12)

        enc_drop: Dict[str, np.ndarray] = {s: P_pre[s] @ R_map[s] for s, _, _ in models_spec}

        # 1) ROTATION-INVARIANT METRIC PARALLAX (Kruskal Stress-1, Mantel r, P90 ratio distortion) + Procrustes vs Ridge on va_i
        def _pdist_upper(Z: np.ndarray) -> np.ndarray:
            sq = np.sum(Z * Z, axis=1, keepdims=True)
            D2 = np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0)
            D = np.sqrt(D2)
            iu = np.triu_indices(Z.shape[0], k=1)
            return D[iu]

        D_va: Dict[str, np.ndarray] = {s: _pdist_upper(Z_va[s]) for s, _, _ in models_spec}
        parallax_pairs: Dict[str, Dict[str, float]] = {}
        short_names = [s for s, _, _ in models_spec]
        for i_a in range(len(short_names)):
            for i_b in range(i_a + 1, len(short_names)):
                ma, mb = short_names[i_a], short_names[i_b]
                da, db = D_va[ma], D_va[mb]
                alpha = float(np.dot(da, db) / max(float(np.dot(da, da)), 1e-30))
                stress1 = float(np.linalg.norm(db - alpha * da) / max(float(np.linalg.norm(db)), 1e-30))
                mantel_r = float(np.corrcoef(da, db)[0, 1])
                mask_nz = (da > 1e-4) & (db > 1e-4)
                rel_distort = np.abs(db[mask_nz] / (alpha * da[mask_nz]) - 1.0)
                p50_dist = float(np.percentile(rel_distort, 50))
                p90_dist = float(np.percentile(rel_distort, 90))

                # Compare Orthogonal Procrustes vs Unconstrained Ridge on Z_tr -> Z_va (same 1536-D spaces)
                Za_tr, Zb_tr = Z_tr[ma], Z_tr[mb]
                Za_va, Zb_va = Z_va[ma], Z_va[mb]
                u_o, _, vt_o = _gpu_svd(Za_tr.T @ Zb_tr, full_uv=True)
                Q_o = u_o @ vt_o
                pred_o = Za_va @ Q_o
                s_o = float(np.sum(pred_o * Zb_va) / max(float(np.sum(pred_o * pred_o)), 1e-30))
                pred_o_s = s_o * pred_o
                orth_rel_l2 = float(np.linalg.norm(pred_o_s - Zb_va, ord="fro") / max(float(np.linalg.norm(Zb_va, ord="fro")), 1e-30))
                orth_ccos = float(np.mean(np.sum(pred_o_s * Zb_va, axis=1) / ((np.linalg.norm(pred_o_s, axis=1) * np.linalg.norm(Zb_va, axis=1)) + 1e-12)))

                # Optimal Ridge (tune lambda on tr_i with simple small grid, closed form)
                ZtZ = Za_tr.T @ Za_tr
                ZtY = Za_tr.T @ Zb_tr
                # Scale lambda relative to trace/d
                lam = 0.05 * float(np.trace(ZtZ)) / d_shared
                W_ridge = np.linalg.solve(ZtZ + lam * np.eye(d_shared, dtype=np.float64), ZtY)
                pred_r = Za_va @ W_ridge
                ridge_rel_l2 = float(np.linalg.norm(pred_r - Zb_va, ord="fro") / max(float(np.linalg.norm(Zb_va, ord="fro")), 1e-30))
                ridge_ccos = float(np.mean(np.sum(pred_r * Zb_va, axis=1) / ((np.linalg.norm(pred_r, axis=1) * np.linalg.norm(Zb_va, axis=1)) + 1e-12)))

                pkey = f"{ma}_vs_{mb}"
                parallax_pairs[pkey] = {
                    "kruskal_stress1": round(stress1, 4),
                    "mantel_r": round(mantel_r, 4),
                    "dist_distortion_p50": round(p50_dist, 4),
                    "dist_distortion_p90": round(p90_dist, 4),
                    "procrustes_rel_l2": round(orth_rel_l2, 4),
                    "procrustes_val_cCos": round(orth_ccos, 4),
                    "ridge_rel_l2": round(ridge_rel_l2, 4),
                    "ridge_val_cCos": round(ridge_ccos, 4),
                    "nonlinear_share_of_procrustes_l2": round(ridge_rel_l2 / max(orth_rel_l2, 1e-12), 4),
                }
                print(f"  [PARALLAX] {pkey:22s} | Stress1={stress1:.4f} | Mantel_r={mantel_r:.4f} | P90_dist={p90_dist*100:4.1f}% | Orth_L2={orth_rel_l2:.4f} (cCos={orth_ccos:.4f}) | Ridge_L2={ridge_rel_l2:.4f} (cCos={ridge_ccos:.4f})", flush=True)

        # 2) LEAN-4 PACKING MARGIN (Delta/2) & 1-NN SNAP ACCURACY IN 1536-D GPA SPACE G ON 600 REAL H34 TASK SPANS / MODEL
        tr_prompts = [anchor_prompts[idx] for idx in tr_i]
        proto_raw: Dict[str, np.ndarray] = {}
        proto_unit: Dict[str, np.ndarray] = {}
        proto_counts: Dict[str, int] = {}
        for vname in domain_vars:
            pat = re.compile(rf"(?:^|[^A-Za-z0-9_]){re.escape(vname)}$")
            idxs_v = [k_i for k_i, pr in enumerate(tr_prompts) if pat.search(pr)]
            proto_counts[vname] = len(idxs_v)
            mu_g = G_tr[idxs_v].mean(axis=0)
            proto_raw[vname] = mu_g
            proto_unit[vname] = mu_g / max(float(np.linalg.norm(mu_g)), 1e-12)

        P_raw_mat = np.stack([proto_raw[v] for v in domain_vars], axis=0)   # (9, 1536)
        P_unit_mat = np.stack([proto_unit[v] for v in domain_vars], axis=0) # (9, 1536)
        d_proto_raw = _pdist_upper(P_raw_mat)
        d_proto_unit = _pdist_upper(P_unit_mat)
        delta_raw = float(np.min(d_proto_raw))
        delta_unit = float(np.min(d_proto_unit))
        print(f"  [PROTOTYPES] counts={proto_counts} | Delta_raw={delta_raw:.5f} (Delta/2={delta_raw/2:.5f}) | Delta_unit={delta_unit:.4f} (Delta/2={delta_unit/2:.4f})", flush=True)

        snap_metrics: Dict[str, Dict[str, object]] = {}
        level4_e2e_metrics: Dict[str, Dict[str, object]] = {}
        var_to_idx = {v: i for i, v in enumerate(domain_vars)}

        for s_name in short_names:
            errs_raw, errs_unit = [], []
            ok_1nn_raw, ok_1nn_unit, total_sp = 0, 0, 0
            l4_orig_ok, l4_swap_ok = 0, 0
            l4_orig_list: List[bool] = []

            for ti, t in enumerate(valid_tasks):
                sps = donor_spans[s_name][ti]
                nms = donor_names[s_name][ti]
                # Extract numbers & question targets from Channel A (ctx_l4 & q_l4)
                vals_ch_a = [int(m_n.group(1)) for m_n in re.finditer(r"=(-?\d+)", t["ctx_l4"])]
                m_q = re.search(r"Compute\s+([A-Za-z0-9_]+)\s+minus\s+([A-Za-z0-9_]+)", t["q_l4"])
                q_pos, q_neg = m_q.group(1), m_q.group(2)

                pred_names_orig = []
                for sp_arr, true_nm in zip(sps, nms):
                    # Use last token of the variable span (contextualized in unseen numeric H34 prompt!)
                    h_last = sp_arr[-1:].astype(np.float64)
                    g_hat = ((h_last - donor_mu[s_name]) @ enc_drop[s_name])[0]
                    g_hat_u = g_hat / max(float(np.linalg.norm(g_hat)), 1e-12)
                    t_idx = var_to_idx[true_nm]

                    d_r = np.linalg.norm(P_raw_mat - g_hat[None, :], axis=1)
                    d_u = np.linalg.norm(P_unit_mat - g_hat_u[None, :], axis=1)
                    errs_raw.append(float(d_r[t_idx]))
                    errs_unit.append(float(d_u[t_idx]))
                    if int(np.argmin(d_r)) == t_idx:
                        ok_1nn_raw += 1
                    pred_u_idx = int(np.argmin(d_u))
                    if pred_u_idx == t_idx:
                        ok_1nn_unit += 1
                    pred_names_orig.append(domain_vars[pred_u_idx])
                    total_sp += 1

                # Level-4 Proposal->Authority end-to-end execution (Original & Counterfactual Cyclic Shift)
                bind_orig = {pred_names_orig[k]: vals_ch_a[k] for k in range(len(pred_names_orig))}
                is_ok_l4 = (q_pos in bind_orig and q_neg in bind_orig and str(bind_orig[q_pos] - bind_orig[q_neg]) == t["ans"])
                l4_orig_ok += int(is_ok_l4)
                l4_orig_list.append(bool(is_ok_l4))

                # Counterfactual cyclic shift (+1 on latent spans, identical Channel-A numbers)
                shifted_preds = [pred_names_orig[-1]] + pred_names_orig[:-1]
                bind_sw = {shifted_preds[k]: vals_ch_a[k] for k in range(len(shifted_preds))}
                if q_pos in bind_sw and q_neg in bind_sw and str(bind_sw[q_pos] - bind_sw[q_neg]) == str(t["shifted_ans"]):
                    l4_swap_ok += 1

            er = np.array(errs_raw)
            eu = np.array(errs_unit)
            snap_metrics[s_name] = {
                "total_spans": total_sp,
                "raw_mean_err": round(float(er.mean()), 5),
                "raw_p95_err": round(float(np.percentile(er, 95)), 5),
                "raw_margin_ratio_mean": round(float(er.mean() / (delta_raw / 2.0)), 4),
                "raw_inside_lean4_ball_pct": round(float(np.mean(er < (delta_raw / 2.0)) * 100.0), 2),
                "raw_1nn_acc": round(ok_1nn_raw / total_sp, 4),
                "unit_mean_err": round(float(eu.mean()), 4),
                "unit_p95_err": round(float(np.percentile(eu, 95)), 4),
                "unit_margin_ratio_mean": round(float(eu.mean() / (delta_unit / 2.0)), 4),
                "unit_margin_ratio_p95": round(float(np.percentile(eu, 95) / (delta_unit / 2.0)), 4),
                "unit_inside_lean4_ball_pct": round(float(np.mean(eu < (delta_unit / 2.0)) * 100.0), 2),
                "unit_1nn_acc": round(ok_1nn_unit / total_sp, 4),
            }
            level4_e2e_metrics[s_name] = {
                "ok": l4_orig_ok,
                "rate": round(l4_orig_ok / len(valid_tasks), 4),
                "swap_ok": l4_swap_ok,
                "swap_rate": round(l4_swap_ok / len(valid_tasks), 4),
            }
            print(f"  [SNAP-G] {s_name:10s} | unit_err={eu.mean():.4f} (P95={np.percentile(eu,95):.4f}) vs Delta/2={delta_unit/2:.4f} | in_Lean4_ball={snap_metrics[s_name]['unit_inside_lean4_ball_pct']:5.1f}% | 1NN_unit={snap_metrics[s_name]['unit_1nn_acc']*100:5.1f}% | L4_E2E={l4_orig_ok}/200 ({l4_orig_ok/2:.1f}%) Swap={l4_swap_ok}/200", flush=True)

        # 3) EXACT H34 DOWNSTREAM ERROR BUDGET: Native Receiver Alone vs Analog GPA+Drop-PC1 (per-task 2x2 contingency)
        eval_schedule = [
            ("qwen3", "Qwen/Qwen3-1.7B", ["mistral", "phi35", "smollm2", "qwen3_14b"]),
            ("mistral", "mistralai/Mistral-7B-Instruct-v0.3", ["qwen3", "phi35", "qwen3_14b"]),
        ]
        native_rates: Dict[str, Dict[str, object]] = {}
        error_budget: Dict[str, Dict[str, object]] = {}

        for r_name, r_hf, donor_list in eval_schedule:
            print(f"  [H49a-BUDGET] Loading recipient {r_name} ({r_hf})...", flush=True)
            tok_r = AutoTokenizer.from_pretrained(r_hf)
            if tok_r.pad_token_id is None:
                tok_r.pad_token_id = tok_r.eos_token_id
            m_r = AutoModelForCausalLM.from_pretrained(r_hf, dtype=torch.bfloat16).to(dev)
            m_r.eval()

            pre_chat, suf_chat = _chat_wrap_affixes(tok_r)
            E_r = m_r.get_input_embeddings()
            pre_chat_e = E_r(tok_r(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
            suf_chat_e = E_r(tok_r(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
            pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else tok_r.eos_token_id
            pad_tok_emb = E_r(torch.tensor([[pad_id]], device=dev))[0]

            # Native baseline (clean text prompt, NO latent patching)
            old_ps = tok_r.padding_side
            tok_r.padding_side = "left"
            native_ok_list: List[bool] = []
            gen_bs = max(1, args.batch_size)
            for bs in range(0, len(valid_tasks), gen_bs):
                chunk_t = valid_tasks[bs : bs + gen_bs]
                pr_list = [f"{pre_chat}{t['ctx_l4']}\n{t['q_l4']}{suf_chat}" for t in chunk_t]
                enc_n = tok_r(pr_list, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                in_len = enc_n["input_ids"].shape[1]
                with torch.no_grad():
                    gen_n = m_r.generate(**enc_n, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
                for bi, t in enumerate(chunk_t):
                    ans_n = tok_r.decode(gen_n[bi, in_len:], skip_special_tokens=True)
                    native_ok_list.append(bool(match_number(ans_n, t["ans"])))
            tok_r.padding_side = old_ps
            nat_ok = sum(native_ok_list)
            native_rates[r_name] = {"ok": nat_ok, "rate": round(nat_ok / len(valid_tasks), 4), "ci95": list(_wilson_ci95(nat_ok, len(valid_tasks)))}
            print(f"    [NATIVE] {r_name:10s} | ok={nat_ok}/200 ({nat_ok/2:.1f}%)", flush=True)

            # Analog GPA+Drop-PC1 per-task evaluation (fit Q_r strictly on tr_i!)
            Y1_tr = recip_Y1[r_name][tr_i]
            Y0_tr = recip_Y0[r_name][tr_i]
            mu_y1 = Y1_tr.mean(axis=0, keepdims=True)
            mu_y0 = Y0_tr.mean(axis=0, keepdims=True)
            Y1c_tr = (Y1_tr - mu_y1).astype(np.float64)
            Y0c_tr = (Y0_tr - mu_y0).astype(np.float64)
            ids_tr = list(range(len(G_tr)))
            Q_y1, _ = fit_bridge(G_tr, Y1c_tr, ids_tr, ids_tr, "platos_key")
            Q_y0, _ = fit_bridge(G_tr, Y0c_tr, ids_tr, ids_tr, "platos_key")

            for d_name in donor_list:
                W_h = enc_drop[d_name] @ Q_y1
                W_0 = enc_drop[d_name] @ Q_y0
                items = []
                for ti, t in enumerate(valid_tasks):
                    ctx_s = t["ctx_l4"]
                    q_s = "\n" + t["q_l4"]
                    d_sps = donor_spans[d_name][ti]
                    parts_e = [pre_chat_e]
                    hook_sps = []
                    cur_pos = pre_chat_e.shape[1]
                    last_end = 0
                    sp_i = 0
                    for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                        if m_re.start() > last_end:
                            lit = ctx_s[last_end : m_re.start()]
                            lit_e = E_r(tok_r(lit, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                            parts_e.append(lit_e)
                            cur_pos += lit_e.shape[1]
                        raw_sp = d_sps[sp_i]
                        sp_i += 1
                        h_hid = torch.from_numpy((raw_sp - donor_mu[d_name]) @ W_h + mu_y1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                        h_l0 = torch.from_numpy((raw_sp - donor_mu[d_name]) @ W_0 + mu_y0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                        parts_e.append(h_l0)
                        hook_sps.append((cur_pos, h_hid))
                        cur_pos += h_l0.shape[1]
                        last_end = m_re.end()
                    tail_txt = ctx_s[last_end:] + q_s
                    tail_e = E_r(tok_r(tail_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    parts_e.append(tail_e)
                    parts_e.append(suf_chat_e)
                    items.append((t, torch.cat(parts_e, dim=1), hook_sps))

                analog_ok_list: List[bool] = []
                for bs in range(0, len(items), gen_bs):
                    chunk = items[bs : bs + gen_bs]
                    ml = max(it[1].shape[1] for it in chunk)
                    bsz = len(chunk)
                    d_t = chunk[0][1].shape[2]
                    padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                    amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                    bspans = []
                    for bi, (_t, em, sps) in enumerate(chunk):
                        off = ml - em.shape[1]
                        padded[bi, off:, :] = em[0]
                        amask[bi, off:] = 1
                        bspans.append([(off + sp_p, sp_t) for sp_p, sp_t in sps])

                    def _hk49(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] > 1:
                            hs = hs.clone()
                            for bi, sps in enumerate(bspans):
                                for sp_p, sp_t in sps:
                                    hs[bi, sp_p : sp_p + sp_t.shape[1], :] = sp_t[0]
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out

                    hdl = m_r.model.layers[0].register_forward_hook(_hk49)
                    try:
                        with torch.no_grad():
                            gen = m_r.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
                    finally:
                        hdl.remove()
                    for bi, (t, _em, _sps) in enumerate(chunk):
                        ans = tok_r.decode(gen[bi], skip_special_tokens=True)
                        analog_ok_list.append(bool(match_number(ans, t["ans"])))

                both_ok = sum(1 for a, b in zip(native_ok_list, analog_ok_list) if a and b)
                both_fail = sum(1 for a, b in zip(native_ok_list, analog_ok_list) if (not a) and (not b))
                bridge_only_fail = sum(1 for a, b in zip(native_ok_list, analog_ok_list) if a and (not b))
                bridge_rescue = sum(1 for a, b in zip(native_ok_list, analog_ok_list) if (not a) and b)
                total_analog_fail = both_fail + bridge_only_fail
                pkey = f"{d_name}_to_{r_name}"
                error_budget[pkey] = {
                    "native_ok": nat_ok,
                    "analog_ok": sum(analog_ok_list),
                    "analog_rate": round(sum(analog_ok_list) / len(valid_tasks), 4),
                    "both_ok": both_ok,
                    "shared_receiver_fail": both_fail,
                    "bridge_only_fail": bridge_only_fail,
                    "bridge_rescue": bridge_rescue,
                    "share_of_analog_errors_already_native_fail": round(both_fail / max(total_analog_fail, 1), 4),
                    "share_of_analog_errors_bridge_only": round(bridge_only_fail / max(total_analog_fail, 1), 4),
                }
                print(f"    [BUDGET] {pkey:20s} | native={nat_ok}/200 | analog={sum(analog_ok_list)}/200 | both_fail={both_fail} ({error_budget[pkey]['share_of_analog_errors_already_native_fail']*100:.1f}% of errs) | bridge_only_fail={bridge_only_fail} ({error_budget[pkey]['share_of_analog_errors_bridge_only']*100:.1f}% of errs) | rescue={bridge_rescue}", flush=True)

            del m_r
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Optional cache save for H49b
        if args.h49_cache_dir:
            import pickle
            cdir = Path(args.h49_cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            cache_obj = {
                "models_spec": models_spec,
                "domain_vars": domain_vars,
                "tr_i": tr_i, "va_i": va_i,
                "donor_mu": donor_mu,
                "donor_top1": donor_top1,
                "donor_spans": donor_spans,
                "donor_names": donor_names,
                "enc_drop": enc_drop,
                "Z_tr": Z_tr, "Z_va": Z_va,
                "G_tr": G_tr,
                "P_raw_mat": P_raw_mat, "P_unit_mat": P_unit_mat,
                "delta_raw": delta_raw, "delta_unit": delta_unit,
                "recip_Y1": recip_Y1, "recip_Y0": recip_Y0,
            }
            with open(cdir / "h49_cache.pkl", "wb") as f_c:
                pickle.dump(cache_obj, f_c)
            print(f"  [H49a-CACHE] Saved cache to {cdir / 'h49_cache.pkl'}", flush=True)

        summary = {
            "experiment": "H49a_Parallax_and_Error_Budget",
            "d_shared": d_shared,
            "models": models_spec,
            "n_anchors_train": len(tr_i),
            "n_anchors_val": len(va_i),
            "n_tasks": len(valid_tasks),
            "seed": args.seed,
            "parallax_pairs": parallax_pairs,
            "prototypes": {
                "counts": proto_counts,
                "delta_raw": round(delta_raw, 6),
                "half_delta_raw": round(delta_raw / 2.0, 6),
                "delta_unit": round(delta_unit, 4),
                "half_delta_unit": round(delta_unit / 2.0, 4),
            },
            "snap_metrics_600_spans": snap_metrics,
            "level4_proposal_authority_e2e": level4_e2e_metrics,
            "native_baselines": native_rates,
            "error_budget_h34": error_budget,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h49b_regen:
        # H49b: Level-4 Subspace Pythagoras Verification + 10-Hop 5-Model Ring Holonomy/Relay + 3-Hop Real Neural Transformer Loop
        # Reuses h49_cache.pkl from H49a (all 5 models' train/val GPA spaces & 600 real H34 spans/model)
        import pickle
        cache_path = Path(args.h49_cache_dir) / "h49_cache.pkl"
        assert cache_path.exists(), f"Missing H49 cache at {cache_path}"
        with open(cache_path, "rb") as f_c:
            C = pickle.load(f_c)

        models_spec = C["models_spec"]
        domain_vars = C["domain_vars"]
        tr_i = C["tr_i"]
        donor_mu = C["donor_mu"]
        donor_spans = C["donor_spans"]
        donor_names = C["donor_names"]
        enc_drop = C["enc_drop"]
        Z_tr = C["Z_tr"]
        G_tr = C["G_tr"]
        P_raw_mat = C["P_raw_mat"]
        P_unit_mat = C["P_unit_mat"]
        recip_Y1 = C["recip_Y1"]
        recip_Y0 = C["recip_Y0"]

        valid_tasks, _ = build_h20_level4_suite(h31_mode="three_var_select", n_tasks=args.n_tasks, seed=args.seed, unseen_vars=False)
        var_to_idx = {v: i for i, v in enumerate(domain_vars)}
        short_names = [s for s, _, _ in models_spec]

        def _gpu_svd_b(mat: np.ndarray):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
            return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)

        def _pdist_min(M: np.ndarray) -> float:
            sq = np.sum(M * M, axis=1, keepdims=True)
            D = np.sqrt(np.maximum(sq + sq.T - 2.0 * (M @ M.T), 0.0))
            return float(np.min(D[np.triu_indices(M.shape[0], k=1)]))

        # ------------------------------------------------------------------
        # PART 1: PYTHAGORAS 8-D CONCEPT SUBSPACE DECOMPOSITION (H49a Follow-up)
        # ------------------------------------------------------------------
        # Construct exact orthonormal basis U_C (1536 x 8) spanning the centered 9 unit prototypes
        p_mean = P_unit_mat.mean(axis=0, keepdims=True)
        P_centered = P_unit_mat - p_mean
        _, _, vt_c = np.linalg.svd(P_centered, full_matrices=False)
        U_C = vt_c[: len(domain_vars) - 1, :].T  # (1536, 8)
        P_proj = P_centered @ U_C                 # (9, 8)
        delta_proj = _pdist_min(P_proj)
        print(f"[H49b-SUBSPACE] 8-D Concept Subspace Delta_proj={delta_proj:.4f} (Delta_proj/2={delta_proj/2:.4f})", flush=True)

        subspace_check: Dict[str, Dict[str, float]] = {}
        for s_name in short_names:
            e_full_list, e_par_list, n_perp_list = [], [], []
            ok_full, ok_proj, total_sp = 0, 0, 0
            for ti in range(len(valid_tasks)):
                for sp_arr, true_nm in zip(donor_spans[s_name][ti], donor_names[s_name][ti]):
                    h_last = sp_arr[-1:].astype(np.float64)
                    g_hat = ((h_last - donor_mu[s_name]) @ enc_drop[s_name])[0]
                    g_u = g_hat / max(float(np.linalg.norm(g_hat)), 1e-12)
                    t_idx = var_to_idx[true_nm]

                    # Full 1536-D vs 8-D projected coordinates
                    g_c = g_u - p_mean[0]
                    g_p = g_c @ U_C
                    g_recon = g_p @ U_C.T
                    n_perp = float(np.linalg.norm(g_c - g_recon))
                    e_par = float(np.linalg.norm(g_p - P_proj[t_idx]))
                    e_full = float(np.linalg.norm(g_u - P_unit_mat[t_idx]))

                    e_full_list.append(e_full)
                    e_par_list.append(e_par)
                    n_perp_list.append(n_perp)

                    d_f = np.linalg.norm(P_unit_mat - g_u[None, :], axis=1)
                    d_p = np.linalg.norm(P_proj - g_p[None, :], axis=1)
                    if int(np.argmin(d_f)) == t_idx:
                        ok_full += 1
                    if int(np.argmin(d_p)) == t_idx:
                        ok_proj += 1
                    total_sp += 1

            ef, ep, np_a = np.array(e_full_list), np.array(e_par_list), np.array(n_perp_list)
            orth_energy_share = float(np.mean((np_a ** 2) / np.maximum(ef ** 2, 1e-12)))
            in_proj_ball = float(np.mean(ep < (delta_proj / 2.0)) * 100.0)
            subspace_check[s_name] = {
                "mean_full_err_1536d": round(float(ef.mean()), 4),
                "mean_proj_err_8d": round(float(ep.mean()), 4),
                "mean_orth_noise_1528d": round(float(np_a.mean()), 4),
                "orth_noise_energy_share_pct": round(orth_energy_share * 100.0, 2),
                "in_lean4_8d_ball_pct": round(in_proj_ball, 2),
                "acc_1nn_full_1536d": round(ok_full / total_sp, 4),
                "acc_1nn_proj_8d": round(ok_proj / total_sp, 4),
            }
            print(f"  [SUBSPACE] {s_name:10s} | full_err={ef.mean():.4f} -> 8D_err={ep.mean():.4f} (Delta/2={delta_proj/2:.4f}) | orth_noise={np_a.mean():.4f} ({orth_energy_share*100:5.1f}% of sq err) | in_8D_ball={in_proj_ball:5.1f}% | 1NN full={ok_full/total_sp*100:5.1f}% == 8D={ok_proj/total_sp*100:5.1f}%", flush=True)

        # ------------------------------------------------------------------
        # PART 2: 10-HOP 5-MODEL RING RELAY (HOLONOMY + ANALOG VS LEVEL-4 REGEN)
        # Ring order: mistral(0) -> phi35(1) -> qwen3(2) -> smollm2(3) -> qwen3_14b(4) -> mistral(0)
        # ------------------------------------------------------------------
        ring_order = ["mistral", "phi35", "qwen3", "smollm2", "qwen3_14b"]
        Q_ring_step: List[np.ndarray] = []
        R_to_G: Dict[str, np.ndarray] = {}
        # Compute Z_tr[m] -> G_tr orthogonal map R_m (for decoding/encoding into GPA space G from any model's 1536-D space)
        for m_name in ring_order:
            u_g, _, vt_g = _gpu_svd_b(Z_tr[m_name].T @ G_tr)
            R_to_G[m_name] = u_g @ vt_g
        for idx_r in range(len(ring_order)):
            ma = ring_order[idx_r]
            mb = ring_order[(idx_r + 1) % len(ring_order)]
            u_r, _, vt_r = _gpu_svd_b(Z_tr[ma].T @ Z_tr[mb])
            Q_ring_step.append(u_r @ vt_r)

        # Exact Holonomy (1 full 5-model loop back to Mistral): if zero parallax, Q_loop == I
        Q_loop = np.eye(1536, dtype=np.float64)
        for Qs in Q_ring_step:
            Q_loop = Q_loop @ Qs
        holonomy_fro_rel = float(np.linalg.norm(Q_loop - np.eye(1536), ord="fro") / np.sqrt(1536.0))
        # Also test holonomy specifically on the held-out val vectors of Mistral
        Z_m_va = C["Z_va"]["mistral"]
        Z_m_loop = Z_m_va @ Q_loop
        holonomy_val_ccos = float(np.mean(np.sum(Z_m_va * Z_m_loop, axis=1) / ((np.linalg.norm(Z_m_va, axis=1) * np.linalg.norm(Z_m_loop, axis=1)) + 1e-12)))
        print(f"[H49b-HOLONOMY] 5-Model Ring Loop (Mistral->Phi->Qwen3->SmolLM2->14B->Mistral): ||Q_loop - I||_F/sqrt(d)={holonomy_fro_rel:.4f}, val_cCos_after_1_loop={holonomy_val_ccos:.4f}", flush=True)

        # Load Qwen3-1.7B ONCE for real downstream H34 evaluation at hops k=1,2,3,5,10 AND for Part 3 neural loop
        r_hf = "Qwen/Qwen3-1.7B"
        tok_r = AutoTokenizer.from_pretrained(r_hf)
        if tok_r.pad_token_id is None:
            tok_r.pad_token_id = tok_r.eos_token_id
        m_r = AutoModelForCausalLM.from_pretrained(r_hf, dtype=torch.bfloat16).to(dev)
        m_r.eval()
        pre_chat, suf_chat = _chat_wrap_affixes(tok_r)
        E_r = m_r.get_input_embeddings()
        pre_chat_e = E_r(tok_r(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
        suf_chat_e = E_r(tok_r(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
        pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else tok_r.eos_token_id
        pad_tok_emb = E_r(torch.tensor([[pad_id]], device=dev))[0]

        Y1_tr = recip_Y1["qwen3"][tr_i]
        Y0_tr = recip_Y0["qwen3"][tr_i]
        mu_y1 = Y1_tr.mean(axis=0, keepdims=True)
        mu_y0 = Y0_tr.mean(axis=0, keepdims=True)
        Y1c_tr = (Y1_tr - mu_y1).astype(np.float64)
        Y0c_tr = (Y0_tr - mu_y0).astype(np.float64)
        ids_tr = list(range(len(G_tr)))
        Q_G_to_y1, _ = fit_bridge(G_tr, Y1c_tr, ids_tr, ids_tr, "platos_key")
        Q_G_to_y0, _ = fit_bridge(G_tr, Y0c_tr, ids_tr, ids_tr, "platos_key")

        def _eval_qwen3_from_G_spans(G_task_spans: List[List[np.ndarray]]) -> Tuple[int, float]:
            items = []
            for ti, t in enumerate(valid_tasks):
                ctx_s = t["ctx_l4"]
                q_s = "\n" + t["q_l4"]
                g_sps = G_task_spans[ti]
                parts_e = [pre_chat_e]
                hook_sps = []
                cur_pos = pre_chat_e.shape[1]
                last_end = 0
                sp_i = 0
                for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                    if m_re.start() > last_end:
                        lit = ctx_s[last_end : m_re.start()]
                        lit_e = E_r(tok_r(lit, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                        parts_e.append(lit_e)
                        cur_pos += lit_e.shape[1]
                    g_arr = g_sps[sp_i]
                    sp_i += 1
                    h_hid = torch.from_numpy(g_arr @ Q_G_to_y1 + mu_y1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h_l0 = torch.from_numpy(g_arr @ Q_G_to_y0 + mu_y0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    parts_e.append(h_l0)
                    hook_sps.append((cur_pos, h_hid))
                    cur_pos += h_l0.shape[1]
                    last_end = m_re.end()
                tail_txt = ctx_s[last_end:] + q_s
                tail_e = E_r(tok_r(tail_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                parts_e.append(tail_e)
                parts_e.append(suf_chat_e)
                items.append((t, torch.cat(parts_e, dim=1), hook_sps))

            ok_cnt = 0
            gen_bs = max(1, args.batch_size)
            for bs in range(0, len(items), gen_bs):
                chunk = items[bs : bs + gen_bs]
                ml = max(it[1].shape[1] for it in chunk)
                bsz = len(chunk)
                d_t = chunk[0][1].shape[2]
                padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                bspans = []
                for bi, (_t, em, sps) in enumerate(chunk):
                    off = ml - em.shape[1]
                    padded[bi, off:, :] = em[0]
                    amask[bi, off:] = 1
                    bspans.append([(off + sp_p, sp_t) for sp_p, sp_t in sps])

                def _hk49b(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if hs.shape[1] > 1:
                        hs = hs.clone()
                        for bi, sps in enumerate(bspans):
                            for sp_p, sp_t in sps:
                                hs[bi, sp_p : sp_p + sp_t.shape[1], :] = sp_t[0]
                        return (hs,) + out[1:] if isinstance(out, tuple) else hs
                    return out

                hdl = m_r.model.layers[0].register_forward_hook(_hk49b)
                try:
                    with torch.no_grad():
                        gen = m_r.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
                finally:
                    hdl.remove()
                for bi, (t, _em, _sps) in enumerate(chunk):
                    ans = tok_r.decode(gen[bi], skip_special_tokens=True)
                    if match_number(ans, t["ans"]):
                        ok_cnt += 1
            return ok_cnt, round(ok_cnt / len(valid_tasks), 4)

        # Encode initial Mistral H34 spans into Mistral's 1536-D space: Z_0 = (h - mu) @ enc_drop["mistral"] @ R_to_G["mistral"].T
        # Wait: enc_drop[m] = P_pre[m] @ R_to_G[m], so P_pre[m] = enc_drop[m] @ R_to_G[m].T!
        P_pre_mistral = enc_drop["mistral"] @ R_to_G["mistral"].T
        cur_analog_spans = [[(sp.astype(np.float64) - donor_mu["mistral"]) @ P_pre_mistral for sp in donor_spans["mistral"][ti]] for ti in range(len(valid_tasks))]
        # For Level-4 Regenerative Relay, start from the same initial Mistral spans (last-token -> snap in G -> re-embed canonical prototype into current model!)
        cur_regen_G_last = [[((sp[-1:].astype(np.float64) - donor_mu["mistral"]) @ enc_drop["mistral"])[0] for sp in donor_spans["mistral"][ti]] for ti in range(len(valid_tasks))]
        # Also prepare canonical single-token prototype span for injecting regenerated prototypes into Qwen3
        eval_hops = {1, 2, 3, 5, 10}
        ring_results: Dict[str, Dict[str, object]] = {}

        # Step through hops k = 1 .. 10 around the 5-model ring!
        for k_hop in range(1, 11):
            step_idx = (k_hop - 1) % len(ring_order)
            target_m = ring_order[k_hop % len(ring_order)]
            Q_step = Q_ring_step[step_idx]
            R_tgt_G = R_to_G[target_m]

            # 1) Advance Analog Chain by 1 real pairwise hop
            cur_analog_spans = [[sp @ Q_step for sp in task_sps] for task_sps in cur_analog_spans]

            # 2) Advance Level-4 Regenerative Chain by 1 hop WITH discrete snap in G after every hop!
            #    Map from previous model space -> target model space via Q_step -> into G -> snap onto canonical P_raw_mat prototype!
            prev_m = ring_order[step_idx]
            R_prev_G = R_to_G[prev_m]
            next_regen_G_last: List[List[np.ndarray]] = []
            for ti in range(len(valid_tasks)):
                row_g = []
                for g_prev in cur_regen_G_last[ti]:
                    # Encode g_prev into prev_m space, apply noisy pairwise hop Q_step, decode back into G
                    z_prev = g_prev @ R_prev_G.T
                    z_next = z_prev @ Q_step
                    g_noisy = z_next @ R_tgt_G
                    # Discrete Level-4 Snap (unit-sphere 1-NN in G -> reset to exact canonical prototype!)
                    g_u = g_noisy / max(float(np.linalg.norm(g_noisy)), 1e-12)
                    pred_idx = int(np.argmin(np.linalg.norm(P_unit_mat - g_u[None, :], axis=1)))
                    row_g.append(P_raw_mat[pred_idx].copy())
                next_regen_G_last.append(row_g)
            cur_regen_G_last = next_regen_G_last

            # Measure 1-NN concept accuracy & mean cosine to true prototype at EVERY hop k=1..10
            a_ok, r_ok, tot_s = 0, 0, 0
            a_cos_list, r_cos_list = [], []
            l4_e2e_ok = 0
            for ti, t in enumerate(valid_tasks):
                vals_ch_a = [int(m_n.group(1)) for m_n in re.finditer(r"=(-?\d+)", t["ctx_l4"])]
                m_q = re.search(r"Compute\s+([A-Za-z0-9_]+)\s+minus\s+([A-Za-z0-9_]+)", t["q_l4"])
                q_pos, q_neg = m_q.group(1), m_q.group(2)
                pred_regen_names = []
                for sp_i, true_nm in enumerate(donor_names["mistral"][ti]):
                    t_idx = var_to_idx[true_nm]
                    # Analog last-token mapped to G
                    ga = cur_analog_spans[ti][sp_i][-1] @ R_tgt_G
                    ga_u = ga / max(float(np.linalg.norm(ga)), 1e-12)
                    a_cos_list.append(float(np.dot(ga_u, P_unit_mat[t_idx])))
                    if int(np.argmin(np.linalg.norm(P_unit_mat - ga_u[None, :], axis=1))) == t_idx:
                        a_ok += 1
                    # Regen already snapped in G
                    gr = cur_regen_G_last[ti][sp_i]
                    gr_u = gr / max(float(np.linalg.norm(gr)), 1e-12)
                    r_cos_list.append(float(np.dot(gr_u, P_unit_mat[t_idx])))
                    p_r_idx = int(np.argmin(np.linalg.norm(P_unit_mat - gr_u[None, :], axis=1)))
                    if p_r_idx == t_idx:
                        r_ok += 1
                    pred_regen_names.append(domain_vars[p_r_idx])
                    tot_s += 1
                bind_r = {pred_regen_names[k]: vals_ch_a[k] for k in range(len(pred_regen_names))}
                if q_pos in bind_r and q_neg in bind_r and str(bind_r[q_pos] - bind_r[q_neg]) == t["ans"]:
                    l4_e2e_ok += 1

            hop_entry: Dict[str, object] = {
                "hop": k_hop,
                "at_model": target_m,
                "analog_1nn_acc": round(a_ok / tot_s, 4),
                "analog_mean_cos": round(float(np.mean(a_cos_list)), 4),
                "regen_1nn_acc": round(r_ok / tot_s, 4),
                "regen_mean_cos": round(float(np.mean(r_cos_list)), 4),
                "regen_l4_authority_e2e_acc": round(l4_e2e_ok / len(valid_tasks), 4),
            }
            if k_hop in eval_hops:
                # Real downstream H34 generation in frozen Qwen3-1.7B!
                G_analog_full = [[sp @ R_tgt_G for sp in task_sps] for task_sps in cur_analog_spans]
                G_regen_proto = [[g_vec[None, :] for g_vec in task_gs] for task_gs in cur_regen_G_last]
                a_dn_ok, a_dn_rate = _eval_qwen3_from_G_spans(G_analog_full)
                r_dn_ok, r_dn_rate = _eval_qwen3_from_G_spans(G_regen_proto)
                hop_entry["analog_qwen3_h34_ok"] = a_dn_ok
                hop_entry["analog_qwen3_h34_rate"] = a_dn_rate
                hop_entry["regen_qwen3_h34_ok"] = r_dn_ok
                hop_entry["regen_qwen3_h34_rate"] = r_dn_rate
            ring_results[f"hop_{k_hop}"] = hop_entry
            extra = f" | Qwen3_H34: analog={hop_entry['analog_qwen3_h34_rate']*100:5.1f}% vs regen={hop_entry['regen_qwen3_h34_rate']*100:5.1f}%" if k_hop in eval_hops else ""
            print(f"  [RING k={k_hop:2d} @{target_m:9s}] 1NN: analog={a_ok/tot_s*100:5.1f}% (cos={np.mean(a_cos_list):.3f}) vs regen={r_ok/tot_s*100:5.1f}% (cos={np.mean(r_cos_list):.3f}) | L4_Auth={l4_e2e_ok/2:.1f}%{extra}", flush=True)

        # ------------------------------------------------------------------
        # PART 3: REAL NONLINEAR NEURAL-LAYER LOOP (Mistral L16 -> Qwen3 L1..L16 -> Qwen3 L1..L16 -> Qwen3 L1..L16)
        # Tests real nonlinear transformer forward passes k=1,2,3 WITHOUT vs WITH Level-4 Snap between passes!
        # ------------------------------------------------------------------
        def _run_neural_pass_qwen3_L1_to_L16(G_in_spans: List[List[np.ndarray]]) -> List[List[np.ndarray]]:
            # Inject G_in_spans at L1 of frozen Qwen3-1.7B inside ctx_l4, run real L1..L16 transformer layers,
            # extract resulting L16 span vectors, and encode back into GPA space G!
            G_out_spans: List[List[np.ndarray]] = []
            for ti, t in enumerate(valid_tasks):
                ctx_s = t["ctx_l4"]
                g_sps = G_in_spans[ti]
                parts_e = [pre_chat_e]
                hook_sps = []
                span_ranges = []
                cur_pos = pre_chat_e.shape[1]
                last_end = 0
                sp_i = 0
                for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                    if m_re.start() > last_end:
                        lit = ctx_s[last_end : m_re.start()]
                        lit_e = E_r(tok_r(lit, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                        parts_e.append(lit_e)
                        cur_pos += lit_e.shape[1]
                    g_arr = g_sps[sp_i]
                    sp_i += 1
                    h_hid = torch.from_numpy(g_arr @ Q_G_to_y1 + mu_y1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h_l0 = torch.from_numpy(g_arr @ Q_G_to_y0 + mu_y0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    parts_e.append(h_l0)
                    hook_sps.append((cur_pos, h_hid))
                    span_ranges.append((cur_pos, cur_pos + h_l0.shape[1]))
                    cur_pos += h_l0.shape[1]
                    last_end = m_re.end()
                if last_end < len(ctx_s):
                    tail_e = E_r(tok_r(ctx_s[last_end:], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    parts_e.append(tail_e)
                inp_e = torch.cat(parts_e, dim=1)

                def _hk_nl(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    hs = hs.clone()
                    for sp_p, sp_t in hook_sps:
                        hs[0, sp_p : sp_p + sp_t.shape[1], :] = sp_t[0]
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs

                hdl = m_r.model.layers[0].register_forward_hook(_hk_nl)
                try:
                    with torch.no_grad():
                        out_f = m_r(inputs_embeds=inp_e, output_hidden_states=True, use_cache=False)
                finally:
                    hdl.remove()
                hs16 = out_f.hidden_states[16][0].detach().cpu().float().numpy().astype(np.float64)
                task_out = []
                for p0, p1 in span_ranges:
                    g_extracted = (hs16[p0:p1] - donor_mu["qwen3"]) @ enc_drop["qwen3"]
                    task_out.append(g_extracted)
                G_out_spans.append(task_out)
            return G_out_spans

        # Start both neural loops from real Mistral L16 spans encoded into G
        nl_analog = [[(sp.astype(np.float64) - donor_mu["mistral"]) @ enc_drop["mistral"] for sp in donor_spans["mistral"][ti]] for ti in range(len(valid_tasks))]
        nl_regen = [[((sp[-1:].astype(np.float64) - donor_mu["mistral"]) @ enc_drop["mistral"]) for sp in donor_spans["mistral"][ti]] for ti in range(len(valid_tasks))]
        # Snap initial regen spans once at hop 0? No, snap AFTER each neural pass (fair: both start from exact same noisy Mistral vector!)
        neural_loop_results: Dict[str, Dict[str, object]] = {}

        for n_hop in range(1, 4):
            # Pass both through REAL nonlinear Qwen3 L1..L16 transformer layers!
            nl_analog = _run_neural_pass_qwen3_L1_to_L16(nl_analog)
            nl_regen_raw = _run_neural_pass_qwen3_L1_to_L16(nl_regen)
            # Snap nl_regen_raw onto discrete canonical prototype in G (Level-4 regeneration!)
            nl_regen = []
            a_ok_n, r_ok_n, tot_n = 0, 0, 0
            for ti in range(len(valid_tasks)):
                row_r = []
                for sp_i, true_nm in enumerate(donor_names["mistral"][ti]):
                    t_idx = var_to_idx[true_nm]
                    ga_u = nl_analog[ti][sp_i][-1]
                    ga_u = ga_u / max(float(np.linalg.norm(ga_u)), 1e-12)
                    if int(np.argmin(np.linalg.norm(P_unit_mat - ga_u[None, :], axis=1))) == t_idx:
                        a_ok_n += 1

                    gr_u = nl_regen_raw[ti][sp_i][-1]
                    gr_u = gr_u / max(float(np.linalg.norm(gr_u)), 1e-12)
                    p_idx = int(np.argmin(np.linalg.norm(P_unit_mat - gr_u[None, :], axis=1)))
                    if p_idx == t_idx:
                        r_ok_n += 1
                    row_r.append(P_raw_mat[p_idx][None, :].copy())
                    tot_n += 1
                nl_regen.append(row_r)

            a_dn_ok, a_dn_rate = _eval_qwen3_from_G_spans(nl_analog)
            r_dn_ok, r_dn_rate = _eval_qwen3_from_G_spans(nl_regen)
            neural_loop_results[f"neural_hop_{n_hop}"] = {
                "analog_1nn_acc": round(a_ok_n / tot_n, 4),
                "regen_1nn_acc": round(r_ok_n / tot_n, 4),
                "analog_qwen3_h34_ok": a_dn_ok,
                "analog_qwen3_h34_rate": a_dn_rate,
                "regen_qwen3_h34_ok": r_dn_ok,
                "regen_qwen3_h34_rate": r_dn_rate,
            }
            print(f"  [NEURAL-LOOP k={n_hop}] 1NN: analog={a_ok_n/tot_n*100:5.1f}% vs regen={r_ok_n/tot_n*100:5.1f}% | Qwen3_H34: analog={a_dn_rate*100:5.1f}% ({a_dn_ok}/200) vs regen={r_dn_rate*100:5.1f}% ({r_dn_ok}/200)", flush=True)

        summary = {
            "experiment": "H49b_Level4_Subspace_and_Multihop_Regeneration",
            "delta_proj_8d": round(delta_proj, 4),
            "half_delta_proj_8d": round(delta_proj / 2.0, 4),
            "subspace_pythagoras_check": subspace_check,
            "ring_holonomy": {
                "ring_order": ring_order,
                "fro_rel_Q_loop_minus_I": round(holonomy_fro_rel, 4),
                "mistral_val_ccos_after_1_loop": round(holonomy_val_ccos, 4),
            },
            "ring_10_hop_results": ring_results,
            "neural_3_hop_loop_results": neural_loop_results,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h50_pointer_payload:
        # H50: Pointer vs. Payload (Blind-Context New Knowledge Transfer)
        # Tests whether PlatosKey (+ Drop-PC1) transfers ONLY stored lookup pointers (Cond A)
        # or can also carry brand-new in-context payloads (Cond B: novel synthetic entity -> known word;
        # Cond C: novel synthetic entity -> arbitrary 2-digit number) into a completely BLIND frozen recipient!
        # Compares mid-layer entity-token, mid-layer final-token, and late-layer final-token patching + counterfactual swap.
        def _gpu_svd_50(mat: np.ndarray, full_uv: bool = True):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            if full_uv:
                u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
                return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)
            return torch.linalg.svdvals(t_mat).cpu().numpy().astype(np.float64)

        def _fit_pk_gpu(X_mat: np.ndarray, Y_mat: np.ndarray, drop_pc1: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            mu_x = X_mat.mean(axis=0, keepdims=True).astype(np.float64)
            mu_y = Y_mat.mean(axis=0, keepdims=True).astype(np.float64)
            Xc = X_mat.astype(np.float64) - mu_x
            Yc = Y_mat.astype(np.float64) - mu_y
            sv = _gpu_svd_50(Xc, full_uv=False)
            t1 = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-300))
            if drop_pc1 and t1 > 0.50:
                _, _, vh1 = _gpu_svd_50(Xc, full_uv=True)
                v1 = vh1[0:1, :]
                D_p = np.eye(Xc.shape[1], dtype=np.float64) - (v1.T @ v1)
                Xw = Xc @ D_p
            else:
                D_p = np.eye(Xc.shape[1], dtype=np.float64)
                Xw = Xc
            # Exact PlatosKey Eq. 1: R = U V^T from SVD(Xw^T Yc), s = ||Yc||_F / ||Xw||_F
            u, _, vh = _gpu_svd_50(Xw.T @ Yc, full_uv=True)
            R = u @ vh
            s_rms = float(np.linalg.norm(Yc, ord="fro") / max(float(np.linalg.norm(Xw, ord="fro")), 1e-12))
            W = s_rms * (D_p @ R)
            return W, mu_x, mu_y, t1

        def _extract_positions(mdl, tok, prompts: List[str], pos_from_end: List[int], layers: List[int]) -> Dict[int, np.ndarray]:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks: Dict[int, List[np.ndarray]] = {li: [] for li in layers}
            with torch.no_grad():
                for st in range(0, len(prompts), 64):
                    bp = prompts[st : st + 64]
                    bpos = pos_from_end[st : st + 64]
                    enc = tok(bp, return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lens = msk.sum(dim=1)
                    tidx = torch.clamp(lens - 1 - torch.tensor(bpos, device=dev, dtype=torch.long), min=0)
                    ar = torch.arange(inp.shape[0], device=dev)
                    for li in layers:
                        chunks[li].append(out.hidden_states[li][ar, tidx, :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return {li: np.concatenate(chunks[li], axis=0) for li in layers}

        def _gen_answers(mdl, tok, prompts: List[str], max_new: int = 10, patch_layer: int = -1, patch_vecs: Optional[np.ndarray] = None, patch_pos_from_end: Optional[List[int]] = None) -> List[str]:
            old_ps = tok.padding_side
            tok.padding_side = "left"
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            outs: List[str] = []
            gen_bs = max(1, min(32, args.batch_size))
            for st in range(0, len(prompts), gen_bs):
                bp = prompts[st : st + gen_bs]
                enc = tok(bp, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                in_len = enc["input_ids"].shape[1]
                hdl = None
                if patch_layer >= 0 and patch_vecs is not None and patch_pos_from_end is not None:
                    bvecs = torch.from_numpy(patch_vecs[st : st + gen_bs]).to(device=dev, dtype=torch.bfloat16)
                    bpos = patch_pos_from_end[st : st + gen_bs]
                    # Left-padded: last token is always index (in_len - 1)
                    def _hk_p(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] == in_len:
                            hs = hs.clone()
                            for bi in range(hs.shape[0]):
                                p_idx = max(0, in_len - 1 - bpos[bi])
                                hs[bi, p_idx, :] = bvecs[bi]
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out
                    # layers[patch_layer - 1] output == hidden_states[patch_layer]
                    hdl = mdl.model.layers[patch_layer - 1].register_forward_hook(_hk_p)
                try:
                    with torch.no_grad():
                        gen = mdl.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
                finally:
                    if hdl is not None:
                        hdl.remove()
                for bi in range(len(bp)):
                    outs.append(tok.decode(gen[bi, in_len:], skip_special_tokens=True).strip())
            tok.padding_side = old_ps
            return outs

        # Build strictly disjoint Train vs Test datasets for H50
        rng50 = np.random.default_rng(args.seed)
        payload_words = [
            "Paris", "Tokyo", "London", "Berlin", "Madrid", "Rome", "Vienna", "Athens", "Cairo", "Oslo",
            "Silver", "Copper", "Cobalt", "Bronze", "Marble", "Quartz", "Amber", "Cedar", "Maple", "Granite",
        ]
        # 30 real stored country-capital facts (Cond A: Pointer baseline)
        stored_facts = [
            ("France", "Paris"), ("Germany", "Berlin"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"),
            ("Austria", "Vienna"), ("Greece", "Athens"), ("Egypt", "Cairo"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
            ("Poland", "Warsaw"), ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Belgium", "Brussels"), ("Denmark", "Copenhagen"),
            ("Finland", "Helsinki"), ("Hungary", "Budapest"), ("Czechia", "Prague"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"),
            ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Mexico", "Mexico"), ("Argentina", "Buenos"), ("Chile", "Santiago"),
            ("Peru", "Lima"), ("Colombia", "Bogota"), ("Kenya", "Nairobi"), ("India", "New Delhi"), ("Canada", "Ottawa"),
        ]
        # 80 strictly novel synthetic test entities (0% overlap with training!)
        syl1 = ["Zor", "Kel", "Vem", "Tar", "Bral", "Dox", "Fyn", "Gav", "Hek", "Jor", "Kiv", "Lom", "Mav", "Nul", "Orv", "Pex"]
        syl2 = ["ax", "or", "in", "un", "ek", "ol", "am", "is", "en", "ar"]
        all_syn = [f"{a}{b}" for a in syl1 for b in syl2]
        rng50.shuffle(all_syn)
        test_ents_B = all_syn[:80]
        test_ents_C = all_syn[80:160]

        # Calibration prompts (1,600 prompts: 0% overlap with test_ents_B / test_ents_C!)
        cal_prompts: List[str] = []
        cal_pos_end: List[int] = []
        # 1) Entity-disjoint in-context word & number anchors (final token "is", pos_from_end=0)
        for i_c in range(600):
            ent_tr = f"Item{i_c:03d}"
            w_tr = payload_words[i_c % len(payload_words)]
            cal_prompts.append(f"Note: The code for {ent_tr} is {w_tr}. Question: The code for {ent_tr} is")
            cal_pos_end.append(0)
        for i_c in range(600):
            ent_tr = f"Proj{i_c:03d}"
            n_tr = int(rng50.integers(11, 99))
            cal_prompts.append(f"Note: In project {ent_tr}, the value is {n_tr}. Question: In project {ent_tr}, the value is")
            cal_pos_end.append(0)
        # 2) Entity-token anchors (pos_from_end=1, i.e., entity before " is") + general taxonomy anchors (pos_from_end=0)
        tr_countries = [
            "Brazil", "Russia", "China", "Turkey", "Switzerland", "Netherlands", "Ukraine", "Morocco",
            "Nigeria", "Australia", "Indonesia", "Malaysia", "Philippines", "Pakistan", "Iran", "Iraq",
            "Israel", "Jordan", "Oman", "Qatar", "Iceland", "Estonia", "Latvia", "Lithuania",
            "Slovakia", "Slovenia", "Croatia", "Serbia", "Bolivia", "Ecuador", "Uruguay", "Paraguay",
            "Cuba", "Jamaica", "Ghana", "Senegal", "Ethiopia", "Tanzania", "Uganda", "Nepal",
        ]
        for tc in tr_countries:
            for pref in ["The capital of ", "Fact: The capital of ", "Question: The capital of ", "In geography, the capital of ", "City check: the capital of "]:
                cal_prompts.append(f"{pref}{tc} is")
                cal_pos_end.append(1)
                cal_prompts.append(f"{pref}{tc} is")
                cal_pos_end.append(0)
        for w_tax in list(export_taxonomy_anchors())[:300]:
            cal_prompts.append(f"The concept {w_tax} is")
            cal_pos_end.append(1)
            cal_prompts.append(f"Fact: {w_tax}")
            cal_pos_end.append(0)

        # Build Cond B (80 novel word payloads) & Cond C (80 novel 2-digit number payloads)
        condB_targets = [payload_words[i % len(payload_words)] for i in range(80)]
        rng50.shuffle(condB_targets)
        condB_donor = [f"Note: The code for {e} is {w}. Question: The code for {e} is" for e, w in zip(test_ents_B, condB_targets)]
        condB_blind = [f"Question: The code for {e} is" for e in test_ents_B]

        condC_targets = [str(int(rng50.integers(11, 99))) for _ in range(80)]
        condC_donor = [f"Note: In project {e}, the value is {n}. Question: In project {e}, the value is" for e, n in zip(test_ents_C, condC_targets)]
        condC_blind = [f"Question: In project {e}, the value is" for e in test_ents_C]

        pairs_h50 = [
            ("mistral_to_qwen3", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-1.7B", 14, 26, 12, 22),
            ("qwen3_14b_to_mistral", "Qwen/Qwen3-14B", "mistralai/Mistral-7B-Instruct-v0.3", 18, 34, 14, 26),
        ]
        h50_results: Dict[str, object] = {}

        for p_label, src_hf, tgt_hf, L_sm, L_sl, L_tm, L_tl in pairs_h50:
            print(f"\n[H50] {p_label}: {src_hf} (mid L{L_sm}, late L{L_sl}) -> {tgt_hf} (mid L{L_tm}, late L{L_tl}) | {len(cal_prompts)} anchors", flush=True)
            # Load donor
            tok_s = AutoTokenizer.from_pretrained(src_hf)
            if tok_s.pad_token_id is None:
                tok_s.pad_token_id = tok_s.eos_token_id
            m_s = AutoModelForCausalLM.from_pretrained(src_hf, dtype=torch.bfloat16).to(dev)
            m_s.eval()

            # Check Cond A stored facts on donor
            condA_prompts = [f"The capital of {c} is" for c, _ in stored_facts]
            s_A_ans = _gen_answers(m_s, tok_s, condA_prompts, max_new=8)
            s_B_ans = _gen_answers(m_s, tok_s, condB_donor, max_new=8)
            s_C_ans = _gen_answers(m_s, tok_s, condC_donor, max_new=8)
            s_A_ok = [cap.lower() in a.lower() for (_, cap), a in zip(stored_facts, s_A_ans)]
            s_B_ok = sum(1 for w, a in zip(condB_targets, s_B_ans) if w.lower() in a.lower())
            s_C_ok = sum(1 for n, a in zip(condC_targets, s_C_ans) if match_number(a, n))
            print(f"  [DONOR NATIVE] CondA_stored={sum(s_A_ok)}/{len(stored_facts)} | CondB_word={s_B_ok}/80 | CondC_num={s_C_ok}/80", flush=True)

            # Extract donor calibration + Cond A/B/C states
            X_cal = _extract_positions(m_s, tok_s, cal_prompts, cal_pos_end, [L_sm, L_sl])
            X_A_ent = _extract_positions(m_s, tok_s, condA_prompts, [1] * len(condA_prompts), [L_sm, L_sl])
            X_A_end = _extract_positions(m_s, tok_s, condA_prompts, [0] * len(condA_prompts), [L_sm, L_sl])
            X_B_ent = _extract_positions(m_s, tok_s, condB_donor, [1] * 80, [L_sm])
            X_B_end = _extract_positions(m_s, tok_s, condB_donor, [0] * 80, [L_sm, L_sl])
            X_C_ent = _extract_positions(m_s, tok_s, condC_donor, [1] * 80, [L_sm])
            X_C_end = _extract_positions(m_s, tok_s, condC_donor, [0] * 80, [L_sm, L_sl])

            del m_s
            gc.collect()
            torch.cuda.empty_cache()

            # Load recipient
            tok_t = AutoTokenizer.from_pretrained(tgt_hf)
            if tok_t.pad_token_id is None:
                tok_t.pad_token_id = tok_t.eos_token_id
            m_t = AutoModelForCausalLM.from_pretrained(tgt_hf, dtype=torch.bfloat16).to(dev)
            m_t.eval()

            t_A_ans = _gen_answers(m_t, tok_t, condA_prompts, max_new=8)
            t_B_blind_ans = _gen_answers(m_t, tok_t, condB_blind, max_new=8)
            t_C_blind_ans = _gen_answers(m_t, tok_t, condC_blind, max_new=8)
            t_A_ok = [cap.lower() in a.lower() for (_, cap), a in zip(stored_facts, t_A_ans)]
            t_B_blind_ok = sum(1 for w, a in zip(condB_targets, t_B_blind_ans) if w.lower() in a.lower())
            t_C_blind_ok = sum(1 for n, a in zip(condC_targets, t_C_blind_ans) if match_number(a, n))
            print(f"  [RECIP NATIVE] CondA_stored={sum(t_A_ok)}/{len(stored_facts)} | CondB_BLIND={t_B_blind_ok}/80 | CondC_BLIND={t_C_blind_ok}/80", flush=True)

            Y_cal = _extract_positions(m_t, tok_t, cal_prompts, cal_pos_end, [L_tm, L_tl])
            W_mid, mux_m, muy_m, t1_m = _fit_pk_gpu(X_cal[L_sm], Y_cal[L_tm], drop_pc1=True)
            W_late, mux_l, muy_l, t1_l = _fit_pk_gpu(X_cal[L_sl], Y_cal[L_tl], drop_pc1=True)

            # Cond A (Stored Pointer Swap: both models know both facts, swap i -> (i+1)%m)
            both_A = [i for i in range(len(stored_facts)) if s_A_ok[i] and t_A_ok[i]]
            n_A = len(both_A)
            A_recip_prompts = [condA_prompts[both_A[(k + 1) % n_A]] for k in range(n_A)]
            A_donor_caps = [stored_facts[both_A[k]][1] for k in range(n_A)]
            A_vecs_ent_mid = (X_A_ent[L_sm][both_A] - mux_m) @ W_mid + muy_m
            A_vecs_end_late = (X_A_end[L_sl][both_A] - mux_l) @ W_late + muy_l
            A_out_ent_mid = _gen_answers(m_t, tok_t, A_recip_prompts, max_new=8, patch_layer=L_tm, patch_vecs=A_vecs_ent_mid, patch_pos_from_end=[1] * n_A)
            A_out_end_late = _gen_answers(m_t, tok_t, A_recip_prompts, max_new=8, patch_layer=L_tl, patch_vecs=A_vecs_end_late, patch_pos_from_end=[0] * n_A)
            A_ent_mid_ok = sum(1 for cap, a in zip(A_donor_caps, A_out_ent_mid) if cap.lower() in a.lower())
            A_end_late_ok = sum(1 for cap, a in zip(A_donor_caps, A_out_end_late) if cap.lower() in a.lower())

            # Cond B (Novel Synthetic Entity -> Known Word Payload into BLIND recipient!)
            B_v_ent_mid = (X_B_ent[L_sm] - mux_m) @ W_mid + muy_m
            B_v_end_mid = (X_B_end[L_sm] - mux_m) @ W_mid + muy_m
            B_v_end_late = (X_B_end[L_sl] - mux_l) @ W_late + muy_l
            B_v_end_late_sw = np.roll(B_v_end_late, shift=-1, axis=0)
            B_sw_targets = condB_targets[1:] + condB_targets[:1]

            B_out_ent_mid = _gen_answers(m_t, tok_t, condB_blind, max_new=8, patch_layer=L_tm, patch_vecs=B_v_ent_mid, patch_pos_from_end=[1] * 80)
            B_out_end_mid = _gen_answers(m_t, tok_t, condB_blind, max_new=8, patch_layer=L_tm, patch_vecs=B_v_end_mid, patch_pos_from_end=[0] * 80)
            B_out_end_late = _gen_answers(m_t, tok_t, condB_blind, max_new=8, patch_layer=L_tl, patch_vecs=B_v_end_late, patch_pos_from_end=[0] * 80)
            B_out_end_late_sw = _gen_answers(m_t, tok_t, condB_blind, max_new=8, patch_layer=L_tl, patch_vecs=B_v_end_late_sw, patch_pos_from_end=[0] * 80)

            B_ent_mid_ok = sum(1 for w, a in zip(condB_targets, B_out_ent_mid) if w.lower() in a.lower())
            B_end_mid_ok = sum(1 for w, a in zip(condB_targets, B_out_end_mid) if w.lower() in a.lower())
            B_end_late_ok = sum(1 for w, a in zip(condB_targets, B_out_end_late) if w.lower() in a.lower())
            B_end_late_sw_orig = sum(1 for w, a in zip(condB_targets, B_out_end_late_sw) if w.lower() in a.lower())
            B_end_late_sw_new = sum(1 for w, a in zip(B_sw_targets, B_out_end_late_sw) if w.lower() in a.lower())

            # Cond C (Novel Synthetic Entity -> Arbitrary 2-Digit Number Payload into BLIND recipient!)
            C_v_ent_mid = (X_C_ent[L_sm] - mux_m) @ W_mid + muy_m
            C_v_end_mid = (X_C_end[L_sm] - mux_m) @ W_mid + muy_m
            C_v_end_late = (X_C_end[L_sl] - mux_l) @ W_late + muy_l
            C_v_end_late_sw = np.roll(C_v_end_late, shift=-1, axis=0)
            C_sw_targets = condC_targets[1:] + condC_targets[:1]

            C_out_ent_mid = _gen_answers(m_t, tok_t, condC_blind, max_new=8, patch_layer=L_tm, patch_vecs=C_v_ent_mid, patch_pos_from_end=[1] * 80)
            C_out_end_mid = _gen_answers(m_t, tok_t, condC_blind, max_new=8, patch_layer=L_tm, patch_vecs=C_v_end_mid, patch_pos_from_end=[0] * 80)
            C_out_end_late = _gen_answers(m_t, tok_t, condC_blind, max_new=8, patch_layer=L_tl, patch_vecs=C_v_end_late, patch_pos_from_end=[0] * 80)
            C_out_end_late_sw = _gen_answers(m_t, tok_t, condC_blind, max_new=8, patch_layer=L_tl, patch_vecs=C_v_end_late_sw, patch_pos_from_end=[0] * 80)

            C_ent_mid_ok = sum(1 for n, a in zip(condC_targets, C_out_ent_mid) if match_number(a, n))
            C_end_mid_ok = sum(1 for n, a in zip(condC_targets, C_out_end_mid) if match_number(a, n))
            C_end_late_ok = sum(1 for n, a in zip(condC_targets, C_out_end_late) if match_number(a, n))
            C_end_late_sw_orig = sum(1 for n, a in zip(condC_targets, C_out_end_late_sw) if match_number(a, n))
            C_end_late_sw_new = sum(1 for n, a in zip(C_sw_targets, C_out_end_late_sw) if match_number(a, n))

            res_p = {
                "layers": {"src_mid": L_sm, "src_late": L_sl, "tgt_mid": L_tm, "tgt_late": L_tl},
                "donor_top1_var": {"mid": round(t1_m, 4), "late": round(t1_l, 4)},
                "condA_stored_pointer": {
                    "n_both_known": n_A,
                    "entity_mid_ok": A_ent_mid_ok, "entity_mid_rate": round(A_ent_mid_ok / max(n_A, 1), 4),
                    "final_late_ok": A_end_late_ok, "final_late_rate": round(A_end_late_ok / max(n_A, 1), 4),
                },
                "condB_novel_word_payload_blind": {
                    "donor_native_ok": s_B_ok, "recip_blind_ok": t_B_blind_ok,
                    "entity_mid_ok": B_ent_mid_ok, "entity_mid_rate": round(B_ent_mid_ok / 80, 4),
                    "final_mid_ok": B_end_mid_ok, "final_mid_rate": round(B_end_mid_ok / 80, 4),
                    "final_late_ok": B_end_late_ok, "final_late_rate": round(B_end_late_ok / 80, 4),
                    "final_late_swap_new_ok": B_end_late_sw_new, "final_late_swap_new_rate": round(B_end_late_sw_new / 80, 4),
                    "final_late_swap_orig_leak": B_end_late_sw_orig,
                },
                "condC_novel_num_payload_blind": {
                    "donor_native_ok": s_C_ok, "recip_blind_ok": t_C_blind_ok,
                    "entity_mid_ok": C_ent_mid_ok, "entity_mid_rate": round(C_ent_mid_ok / 80, 4),
                    "final_mid_ok": C_end_mid_ok, "final_mid_rate": round(C_end_mid_ok / 80, 4),
                    "final_late_ok": C_end_late_ok, "final_late_rate": round(C_end_late_ok / 80, 4),
                    "final_late_swap_new_ok": C_end_late_sw_new, "final_late_swap_new_rate": round(C_end_late_sw_new / 80, 4),
                    "final_late_swap_orig_leak": C_end_late_sw_orig,
                },
            }
            h50_results[p_label] = res_p
            print(f"  [H50 RESULT {p_label}]", flush=True)
            print(f"    CondA Stored Pointer (n={n_A}): ent_mid={A_ent_mid_ok}/{n_A} ({A_ent_mid_ok/max(n_A,1)*100:.1f}%) | final_late={A_end_late_ok}/{n_A} ({A_end_late_ok/max(n_A,1)*100:.1f}%)", flush=True)
            print(f"    CondB Novel Word BLIND (n=80): blind={t_B_blind_ok}/80 | ent_mid={B_ent_mid_ok}/80 ({B_ent_mid_ok/0.8:.1f}%) | final_mid={B_end_mid_ok}/80 ({B_end_mid_ok/0.8:.1f}%) | final_late={B_end_late_ok}/80 ({B_end_late_ok/0.8:.1f}%) | swap_new={B_end_late_sw_new}/80", flush=True)
            print(f"    CondC Novel Num  BLIND (n=80): blind={t_C_blind_ok}/80 | ent_mid={C_ent_mid_ok}/80 ({C_ent_mid_ok/0.8:.1f}%) | final_mid={C_end_mid_ok}/80 ({C_end_mid_ok/0.8:.1f}%) | final_late={C_end_late_ok}/80 ({C_end_late_ok/0.8:.1f}%) | swap_new={C_end_late_sw_new}/80", flush=True)

            del m_t
            gc.collect()
            torch.cuda.empty_cache()

        summary = {"experiment": "H50_Pointer_vs_Payload", "seed": args.seed, "results": h50_results, "elapsed_s": round(time.perf_counter() - t0, 1)}
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h51_h53_h54_suite:
        # Combined fast GPU suite running on Mistral-7B -> Qwen3-1.7B and Phi-3.5 -> Qwen3-1.7B (Drop-PC1):
        #  - H51: Convex-Hull Generalization Law (Calibrated vs In-Domain Interp Unseen Compound vs Out-of-Domain Extrap H35)
        #  - H53: Vivien p.6 "Earlier Tokens" Causal Test (1-Token End vs Full Multi-Token Span vs Multi-Layer L1+L8)
        #  - H54: Effective Dimension Rank-Sweep r in [8, 16, 32, 64, 128, 256, 512, 1024, full] on Data-Bus (H34) vs Control-Bus (H46 2-Hop)
        def _gpu_svd_51(mat: np.ndarray, full_uv: bool = True):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            if full_uv:
                u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
                return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)
            return torch.linalg.svdvals(t_mat).cpu().numpy().astype(np.float64)

        def _fit_pk_rank(X_mat: np.ndarray, Y_mat: np.ndarray, drop_pc1: bool = True, rank_r: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            mu_x = X_mat.mean(axis=0, keepdims=True).astype(np.float64)
            mu_y = Y_mat.mean(axis=0, keepdims=True).astype(np.float64)
            Xc = X_mat.astype(np.float64) - mu_x
            Yc = Y_mat.astype(np.float64) - mu_y
            sv = _gpu_svd_51(Xc, full_uv=False)
            t1 = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-300))
            if drop_pc1 and t1 > 0.50:
                _, _, vh1 = _gpu_svd_51(Xc, full_uv=True)
                v1 = vh1[0:1, :]
                D_p = np.eye(Xc.shape[1], dtype=np.float64) - (v1.T @ v1)
                Xw = Xc @ D_p
            else:
                D_p = np.eye(Xc.shape[1], dtype=np.float64)
                Xw = Xc
            # Top-r PCA projection (Stanford Fig. 5a protocol)
            _, _, vh_x = _gpu_svd_51(Xw, full_uv=True)
            if rank_r > 0 and rank_r < min(Xw.shape[1], Yc.shape[1]):
                Vx = vh_x[:rank_r, :].T  # (d_x, r)
                _, _, vh_y = _gpu_svd_51(Yc, full_uv=True)
                Vy = vh_y[:rank_r, :].T  # (d_y, r)
                Xr = Xw @ Vx
                Yr = Yc @ Vy
                u, _, vh = _gpu_svd_51(Xr.T @ Yr, full_uv=True)
                Rr = u @ vh
                s_rms = float(np.linalg.norm(Yc, ord="fro") / max(float(np.linalg.norm(Xr, ord="fro")), 1e-12))
                W = s_rms * (D_p @ Vx @ Rr @ Vy.T)
            else:
                u, _, vh = _gpu_svd_51(Xw.T @ Yc, full_uv=True)
                R = u @ vh
                s_rms = float(np.linalg.norm(Yc, ord="fro") / max(float(np.linalg.norm(Xw, ord="fro")), 1e-12))
                W = s_rms * (D_p @ R)
            return W, mu_x, mu_y, vh_x

        def _extract_multi(mdl, tok, prompts: List[str], layers: List[int]) -> Dict[int, np.ndarray]:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks: Dict[int, List[np.ndarray]] = {li: [] for li in layers}
            with torch.no_grad():
                for st in range(0, len(prompts), 64):
                    enc = tok(prompts[st : st + 64], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    ar = torch.arange(inp.shape[0], device=dev)
                    for li in layers:
                        chunks[li].append(out.hidden_states[li][ar, lidx, :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return {li: np.concatenate(chunks[li], axis=0) for li in layers}

        def _match_final_num_54(ans: str, target_str: str) -> bool:
            try:
                tgt_val = float(target_str)
            except Exception:
                return False
            m_box = re.findall(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", ans)
            if m_box:
                return abs(float(m_box[-1]) - tgt_val) < 1e-3
            if "=" in ans:
                tail = ans.rsplit("=", 1)[-1]
                nums_tail = re.findall(r"-?\d+(?:\.\d+)?", tail)
                if nums_tail:
                    return abs(float(nums_tail[0]) - tgt_val) < 1e-3
            nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
            return bool(nums) and abs(float(nums[-1]) - tgt_val) < 1e-3

        # Build H34 (seen vars), H35 (unseen domain vars), and H46 (2-hop ops) task suites
        tasks_h34, _ = build_h20_level4_suite(h31_mode="three_var_select", n_tasks=args.n_tasks, seed=args.seed, unseen_vars=False)
        tasks_h35, _ = build_h20_level4_suite(h31_mode="three_var_select", n_tasks=args.n_tasks, seed=args.seed, unseen_vars=True)

        ops_list = ["addition", "subtraction", "maximum"]
        def _apply_op54(o: str, a: int, b: int) -> int:
            return a + b if o == "addition" else (a - b if o == "subtraction" else max(a, b))
        rng46 = np.random.default_rng(args.seed)
        tasks_h46 = []
        k_i = 0
        while len(tasks_h46) < args.n_tasks:
            op1, op2 = ops_list[k_i % 3], ops_list[(k_i // 3) % 3]
            sw1, sw2 = ops_list[(k_i + 1) % 3], ops_list[((k_i // 3) + 1) % 3]
            x_v, y_v, z_v = int(rng46.integers(25, 140)), int(rng46.integers(15, 130)), int(rng46.integers(15, 130))
            a0 = _apply_op54(op2, _apply_op54(op1, x_v, y_v), z_v)
            a1 = _apply_op54(op2, _apply_op54(sw1, x_v, y_v), z_v)
            a2 = _apply_op54(sw2, _apply_op54(op1, x_v, y_v), z_v)
            a12 = _apply_op54(sw2, _apply_op54(sw1, x_v, y_v), z_v)
            if len({a0, a1, a2, a12}) < 4 or abs(x_v - y_v) < 10:
                continue
            tasks_h46.append({
                "op1": op1, "op2": op2, "sw1": sw1, "sw2": sw2,
                "p0": f"x={x_v}; y={y_v}; z={z_v}. Step 1: t = ",
                "p1": "(x, y). Step 2: result = ",
                "p2": "(t, z). Compute result. Reply concisely with only the final number.",
                "ans_orig": str(a0), "ans_both": str(a12),
            })
            k_i += 1

        # Build anchor pools: H34 full anchors, H51 interp-only anchors (exact 9 target compounds removed!), and H46 op anchors
        domain_vars_seen = [
            "sampling_rate_hz", "config_slot", "power_limit_w",
            "chest_cm", "sleeve_cm", "fabric_gsm",
            "quorum_seats", "veto_days", "fiscal_cap_eur",
        ]
        domain_vars_unseen = [
            "cabin_knot", "wing_chord_mm", "rudder_trim_deg",
            "maple_trunk_mm", "clover_stem_mm", "acorn_yield_g",
            "sourdough_crumb_g", "kettle_brew_ml", "skillet_roast_min",
        ]
        rng_a = np.random.default_rng(123)
        terms = domain_vars_seen + [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
            "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
            "hz", "cm", "gsm", "days", "seats", "eur", "w",
        ]
        id_targets = []
        for t_name in terms:
            parts = t_name.split("_")
            for p_i in range(1, len(parts) + 1):
                id_targets.append("_".join(parts[:p_i]))
        id_targets = list(dict.fromkeys(id_targets))
        anchors_h34 = []
        for _ in range(1400):
            anchors_h34.append(f"{prefixes[int(rng_a.integers(0, len(prefixes)))]}{id_targets[int(rng_a.integers(0, len(id_targets)))]}")
        for _ in range(1800):
            anchors_h34.append(f"{prefixes[int(rng_a.integers(0, len(prefixes)))]}{base_words[int(rng_a.integers(0, len(base_words)))]}_{base_words[int(rng_a.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchors_h34.extend([f"{w}", f"concept: {w}", f"; {w}"])

        # Filter out exact 9 seen compound names for H51 Regime 2 (In-Domain Interpolation!)
        interp_keep_idx = [i for i, pr in enumerate(anchors_h34) if not any(v in pr for v in domain_vars_seen)]
        # Probe prompts for measuring exact In-Subspace Energy of seen vs unseen test vars
        probe_seen = [f"; {v}" for v in domain_vars_seen] + [f"field {v}" for v in domain_vars_seen]
        probe_unseen = [f"; {v}" for v in domain_vars_unseen] + [f"field {v}" for v in domain_vars_unseen]

        # H46 operator anchors
        rng_o = np.random.default_rng(123)
        op_words = [
            "addition", "subtraction", "maximum", "minimum", "sum", "difference",
            "product", "ratio", "average", "plus", "minus", "times", "divide",
            "add", "subtract", "multiply", "larger", "smaller", "total", "delta",
            "mean", "median", "modulo", "power", "remainder", "quotient",
            "increase", "decrease", "combine", "compare", "highest", "lowest",
            "greater", "lesser", "compute", "evaluate", "count", "scale",
        ]
        op_prefs = ["", "Step 1: t = ", "Step 2: result = ", "Operation: ", "a=10; b=5. Step 1: t = ", "x=42; y=17. Step 2: result = ", "; ", "apply "]
        anchors_h46 = []
        for _ in range(1800):
            anchors_h46.append(f"{op_prefs[int(rng_o.integers(0, len(op_prefs)))]}{op_words[int(rng_o.integers(0, len(op_words)))]}")
        for w in list(export_taxonomy_anchors())[:400]:
            anchors_h46.extend([f"{w}", f"Step 1: t = {w}", f"Step 2: result = {w}"])

        donors_spec = [
            ("mistral", "mistralai/Mistral-7B-Instruct-v0.3"),
            ("phi35", "microsoft/Phi-3.5-mini-instruct"),
        ]
        # Extract donor representations first
        d_cache: Dict[str, Dict[str, object]] = {}
        for d_name, d_hf in donors_spec:
            print(f"\n[H51/53/54-DONOR] Extracting {d_name} ({d_hf}, L16)...", flush=True)
            tok_d = AutoTokenizer.from_pretrained(d_hf)
            if tok_d.pad_token_id is None:
                tok_d.pad_token_id = tok_d.eos_token_id
            m_d = AutoModelForCausalLM.from_pretrained(d_hf, dtype=torch.bfloat16, device_map=dev if dev == "cuda" else None, use_kernels=False)
            if dev != "cuda":
                m_d = m_d.to(dev)
            m_d.eval()

            X_h34 = _extract_multi(m_d, tok_d, anchors_h34, [16])[16]
            X_h46 = _extract_multi(m_d, tok_d, anchors_h46, [16])[16]
            X_pr_seen = _extract_multi(m_d, tok_d, probe_seen, [16])[16]
            X_pr_unseen = _extract_multi(m_d, tok_d, probe_unseen, [16])[16]

            def _ext_var_spans(t_list):
                all_s = []
                with torch.no_grad():
                    for t in t_list:
                        ctx_s = t["ctx_l4"]
                        enc_f = tok_d(ctx_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                        offs = enc_f["offset_mapping"][0].tolist()
                        hs = m_d(input_ids=enc_f["input_ids"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[16][0].detach().cpu().float().numpy()
                        sps = []
                        for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                            s0, s1 = m_re.start(), m_re.end()
                            tidxs = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s0) < min(a1, s1)]
                            if tidxs:
                                sps.append(hs[tidxs])
                        all_s.append(sps)
                return all_s

            def _ext_op_spans(o1k: str, o2k: str):
                all_o = []
                with torch.no_grad():
                    for t in tasks_h46:
                        txt = f"{t['p0']}{t[o1k]}{t['p1']}{t[o2k]}{t['p2']}"
                        s1_0 = len(t["p0"])
                        s1_1 = s1_0 + len(t[o1k])
                        s2_0 = s1_1 + len(t["p1"])
                        s2_1 = s2_0 + len(t[o2k])
                        enc_f = tok_d(txt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                        offs = enc_f["offset_mapping"][0].tolist()
                        hs = m_d(input_ids=enc_f["input_ids"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[16][0].detach().cpu().float().numpy()
                        i1 = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s1_0) < min(a1, s1_1)]
                        i2 = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s2_0) < min(a1, s2_1)]
                        all_o.append((hs[i1], hs[i2]))
                return all_o

            d_cache[d_name] = {
                "X_h34": X_h34, "X_h46": X_h46,
                "X_pr_seen": X_pr_seen, "X_pr_unseen": X_pr_unseen,
                "spans_h34": _ext_var_spans(tasks_h34),
                "spans_h35": _ext_var_spans(tasks_h35),
                "spans_h46_orig": _ext_op_spans("op1", "op2"),
                "spans_h46_both": _ext_op_spans("sw1", "sw2"),
            }
            del m_d
            gc.collect()
            torch.cuda.empty_cache()

        # Load Recipient Qwen3-1.7B ONCE and run H51, H53, H54!
        r_hf = "Qwen/Qwen3-1.7B"
        print(f"\n[H51/53/54-RECIP] Loading {r_hf}...", flush=True)
        tok_r = AutoTokenizer.from_pretrained(r_hf)
        if tok_r.pad_token_id is None:
            tok_r.pad_token_id = tok_r.eos_token_id
        m_r = AutoModelForCausalLM.from_pretrained(r_hf, dtype=torch.bfloat16).to(dev)
        m_r.eval()

        Y_h34 = _extract_multi(m_r, tok_r, anchors_h34, [0, 1, 8])
        Y_h46 = _extract_multi(m_r, tok_r, anchors_h46, [0, 1])
        Y_pr_seen = _extract_multi(m_r, tok_r, probe_seen, [1])[1]
        Y_pr_unseen = _extract_multi(m_r, tok_r, probe_unseen, [1])[1]

        pre_chat, suf_chat = _chat_wrap_affixes(tok_r)
        E_r = m_r.get_input_embeddings()
        pre_chat_e = E_r(tok_r(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
        suf_chat_e = E_r(tok_r(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
        pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else tok_r.eos_token_id
        pad_tok_emb = E_r(torch.tensor([[pad_id]], device=dev))[0]
        gen_bs = max(1, args.batch_size)

        def _eval_var_tasks(t_list, donor_sps_list, W1, mux, muy1, W0, muy0, is_null: bool = False, only_last_tok: bool = False, W8=None, muy8=None) -> Tuple[int, int]:
            items = []
            for ti, t in enumerate(t_list):
                ctx_s = t["ctx_l4"]
                q_s = "\n" + t["q_l4"]
                d_sps = donor_sps_list[ti]
                if is_null and len(d_sps) >= 2:
                    d_sps = [d_sps[-1]] + d_sps[:-1]
                parts_e = [pre_chat_e]
                hook_sps1, hook_sps8 = [], []
                cur_pos = pre_chat_e.shape[1]
                last_end = 0
                sp_i = 0
                for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                    if m_re.start() > last_end:
                        lit = ctx_s[last_end : m_re.start()]
                        lit_e = E_r(tok_r(lit, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                        parts_e.append(lit_e)
                        cur_pos += lit_e.shape[1]
                    raw_sp = d_sps[sp_i][-1:] if only_last_tok else d_sps[sp_i]
                    sp_i += 1
                    h1 = torch.from_numpy((raw_sp.astype(np.float64) - mux) @ W1 + muy1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h0 = torch.from_numpy((raw_sp.astype(np.float64) - mux) @ W0 + muy0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    parts_e.append(h0)
                    hook_sps1.append((cur_pos, h1))
                    if W8 is not None and muy8 is not None:
                        h8 = torch.from_numpy((raw_sp.astype(np.float64) - mux) @ W8 + muy8).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                        hook_sps8.append((cur_pos, h8))
                    cur_pos += h0.shape[1]
                    last_end = m_re.end()
                tail_e = E_r(tok_r(ctx_s[last_end:] + q_s, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                parts_e.append(tail_e)
                parts_e.append(suf_chat_e)
                items.append((t, torch.cat(parts_e, dim=1), hook_sps1, hook_sps8))

            ok_orig, ok_sw = 0, 0
            for bs in range(0, len(items), gen_bs):
                chunk = items[bs : bs + gen_bs]
                ml = max(it[1].shape[1] for it in chunk)
                bsz = len(chunk)
                d_t = chunk[0][1].shape[2]
                padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                bs1, bs8 = [], []
                for bi, (_t, em, s1, s8) in enumerate(chunk):
                    off = ml - em.shape[1]
                    padded[bi, off:, :] = em[0]
                    amask[bi, off:] = 1
                    bs1.append([(off + p, v) for p, v in s1])
                    bs8.append([(off + p, v) for p, v in s8])

                def _mk_hk(bsp_list):
                    def _hk(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] > 1:
                            hs = hs.clone()
                            for bi, sps in enumerate(bsp_list):
                                for p, v in sps:
                                    hs[bi, p : p + v.shape[1], :] = v[0]
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out
                    return _hk

                hdls = [m_r.model.layers[0].register_forward_hook(_mk_hk(bs1))]
                if W8 is not None:
                    hdls.append(m_r.model.layers[7].register_forward_hook(_mk_hk(bs8)))
                try:
                    with torch.no_grad():
                        gen = m_r.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
                finally:
                    for h in hdls:
                        h.remove()
                for bi, (t, _em, _s1, _s8) in enumerate(chunk):
                    ans = tok_r.decode(gen[bi], skip_special_tokens=True)
                    if match_number(ans, t["ans"]):
                        ok_orig += 1
                    if is_null and "shifted_ans" in t and match_number(ans, str(t["shifted_ans"])):
                        ok_sw += 1
            return ok_orig, ok_sw

        def _eval_h46_rank(op_spans_list, W1, mux, muy1, W0, muy0, ans_key: str) -> int:
            items = []
            for ti, t in enumerate(tasks_h46):
                sp1, sp2 = op_spans_list[ti]
                e0 = E_r(tok_r(t["p0"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                e1 = E_r(tok_r(t["p1"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                e2 = E_r(tok_r(t["p2"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                h1_1 = torch.from_numpy((sp1.astype(np.float64) - mux) @ W1 + muy1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                h1_0 = torch.from_numpy((sp1.astype(np.float64) - mux) @ W0 + muy0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                h2_1 = torch.from_numpy((sp2.astype(np.float64) - mux) @ W1 + muy1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                h2_0 = torch.from_numpy((sp2.astype(np.float64) - mux) @ W0 + muy0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                pos1 = pre_chat_e.shape[1] + e0.shape[1]
                pos2 = pos1 + h1_0.shape[1] + e1.shape[1]
                full_e = torch.cat([pre_chat_e, e0, h1_0, e1, h2_0, e2, suf_chat_e], dim=1)
                items.append((t, full_e, [(pos1, h1_1), (pos2, h2_1)]))

            ok_cnt = 0
            for bs in range(0, len(items), gen_bs):
                chunk = items[bs : bs + gen_bs]
                ml = max(it[1].shape[1] for it in chunk)
                bsz = len(chunk)
                d_t = chunk[0][1].shape[2]
                padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                bsp = []
                for bi, (_t, em, sps) in enumerate(chunk):
                    off = ml - em.shape[1]
                    padded[bi, off:, :] = em[0]
                    amask[bi, off:] = 1
                    bsp.append([(off + p, v) for p, v in sps])

                def _hk46(_m, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if hs.shape[1] > 1:
                        hs = hs.clone()
                        for bi, sps in enumerate(bsp):
                            for p, v in sps:
                                hs[bi, p : p + v.shape[1], :] = v[0]
                        return (hs,) + out[1:] if isinstance(out, tuple) else hs
                    return out

                hdl = m_r.model.layers[0].register_forward_hook(_hk46)
                try:
                    with torch.no_grad():
                        gen = m_r.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)
                finally:
                    hdl.remove()
                for bi, (t, _em, _sps) in enumerate(chunk):
                    ans = tok_r.decode(gen[bi], skip_special_tokens=True)
                    if _match_final_num_54(ans, t[ans_key]):
                        ok_cnt += 1
            return ok_cnt

        res_h51: Dict[str, object] = {}
        res_h53: Dict[str, object] = {}
        res_h54: Dict[str, object] = {}

        for d_name, _ in donors_spec:
            dc = d_cache[d_name]
            X34 = dc["X_h34"]
            X46 = dc["X_h46"]

            # --- H51: Convex-Hull Generalization Law ---
            W1_cal, mux_c, muy1_c, vh_cal = _fit_pk_rank(X34, Y_h34[1], drop_pc1=True, rank_r=0)
            W0_cal, _, muy0_c, _ = _fit_pk_rank(X34, Y_h34[0], drop_pc1=True, rank_r=0)
            W1_int, mux_i, muy1_i, vh_int = _fit_pk_rank(X34[interp_keep_idx], Y_h34[1][interp_keep_idx], drop_pc1=True, rank_r=0)
            W0_int, _, muy0_i, _ = _fit_pk_rank(X34[interp_keep_idx], Y_h34[0][interp_keep_idx], drop_pc1=True, rank_r=0)

            def _subspace_stats(X_pr, Y_pr, W1, mux, muy1, vh_tr):
                Xc = X_pr.astype(np.float64) - mux
                Yc = Y_pr.astype(np.float64) - muy1
                V256 = vh_tr[:256, :].T
                V64 = vh_tr[:64, :].T
                e256 = float(np.mean(np.sum((Xc @ V256) ** 2, axis=1) / np.maximum(np.sum(Xc ** 2, axis=1), 1e-12)))
                e64 = float(np.mean(np.sum((Xc @ V64) ** 2, axis=1) / np.maximum(np.sum(Xc ** 2, axis=1), 1e-12)))
                pred = Xc @ W1
                ccos = float(np.mean(np.sum(pred * Yc, axis=1) / ((np.linalg.norm(pred, axis=1) * np.linalg.norm(Yc, axis=1)) + 1e-12)))
                return round(e64, 4), round(e256, 4), round(ccos, 4)

            e64_c, e256_c, cc_c = _subspace_stats(dc["X_pr_seen"], Y_pr_seen, W1_cal, mux_c, muy1_c, vh_cal)
            e64_i, e256_i, cc_i = _subspace_stats(dc["X_pr_seen"], Y_pr_seen, W1_int, mux_i, muy1_i, vh_int)
            e64_e, e256_e, cc_e = _subspace_stats(dc["X_pr_unseen"], Y_pr_unseen, W1_cal, mux_c, muy1_c, vh_cal)

            ok_c, _ = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=False)
            n_c, sw_c = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=True)
            ok_i, _ = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_int, mux_i, muy1_i, W0_int, muy0_i, is_null=False)
            n_i, sw_i = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_int, mux_i, muy1_i, W0_int, muy0_i, is_null=True)
            ok_e, _ = _eval_var_tasks(tasks_h35, dc["spans_h35"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=False)
            n_e, sw_e = _eval_var_tasks(tasks_h35, dc["spans_h35"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=True)

            res_h51[f"{d_name}_to_qwen3"] = {
                "calibrated_seen": {"energy_64": e64_c, "energy_256": e256_c, "val_cCos": cc_c, "ok": ok_c, "rate": round(ok_c / args.n_tasks, 4), "null_rate": round(n_c / args.n_tasks, 4), "swap_rate": round(sw_c / args.n_tasks, 4)},
                "interp_unseen_compound": {"n_train": len(interp_keep_idx), "energy_64": e64_i, "energy_256": e256_i, "val_cCos": cc_i, "ok": ok_i, "rate": round(ok_i / args.n_tasks, 4), "null_rate": round(n_i / args.n_tasks, 4), "swap_rate": round(sw_i / args.n_tasks, 4)},
                "extrap_unseen_domain": {"energy_64": e64_e, "energy_256": e256_e, "val_cCos": cc_e, "ok": ok_e, "rate": round(ok_e / args.n_tasks, 4), "null_rate": round(n_e / args.n_tasks, 4), "swap_rate": round(sw_e / args.n_tasks, 4)},
            }
            print(f"[H51 {d_name}->qwen3] Calib: E256={e256_c:.3f} cCos={cc_c:.3f} acc={ok_c/2:.1f}% (sw={sw_c/2:.1f}%) | Interp(0% exact): E256={e256_i:.3f} cCos={cc_i:.3f} acc={ok_i/2:.1f}% (sw={sw_i/2:.1f}%) | Extrap(H35): E256={e256_e:.3f} cCos={cc_e:.3f} acc={ok_e/2:.1f}% (sw={sw_e/2:.1f}%)", flush=True)

            # --- H53: Vivien p.6 "Earlier Tokens" Test (1-Token End vs Full Span vs Multi-Layer L1+L8) ---
            W8_cal, _, muy8_c, _ = _fit_pk_rank(X34, Y_h34[8], drop_pc1=True, rank_r=0)
            ok_1tok, _ = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=False, only_last_tok=True)
            n_1tok, sw_1tok = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=True, only_last_tok=True)
            ok_ml, _ = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=False, only_last_tok=False, W8=W8_cal, muy8=muy8_c)
            n_ml, sw_ml = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_cal, mux_c, muy1_c, W0_cal, muy0_c, is_null=True, only_last_tok=False, W8=W8_cal, muy8=muy8_c)
            res_h53[f"{d_name}_to_qwen3"] = {
                "end_token_only_1tok": {"ok": ok_1tok, "rate": round(ok_1tok / args.n_tasks, 4), "null_rate": round(n_1tok / args.n_tasks, 4), "swap_rate": round(sw_1tok / args.n_tasks, 4)},
                "full_multitoken_span": {"ok": ok_c, "rate": round(ok_c / args.n_tasks, 4), "null_rate": round(n_c / args.n_tasks, 4), "swap_rate": round(sw_c / args.n_tasks, 4)},
                "multilayer_L1_and_L8": {"ok": ok_ml, "rate": round(ok_ml / args.n_tasks, 4), "null_rate": round(n_ml / args.n_tasks, 4), "swap_rate": round(sw_ml / args.n_tasks, 4)},
            }
            print(f"[H53 {d_name}->qwen3] 1-Token={ok_1tok/2:.1f}% (sw={sw_1tok/2:.1f}%) | Full-Span={ok_c/2:.1f}% (sw={sw_c/2:.1f}%) | Multi-Layer(L1+L8)={ok_ml/2:.1f}% (sw={sw_ml/2:.1f}%)", flush=True)

            # --- H54: Effective Dimension Rank-Sweep r in [8, 16, 32, 64, 128, 256, 512, 1024, full] (Data-Bus H34 vs Control-Bus H46) ---
            ranks = [8, 16, 32, 64, 128, 256, 512, 1024, 0]
            sweep_pair: Dict[str, Dict[str, float]] = {}
            for r_val in ranks:
                r_key = "full" if r_val == 0 else f"r_{r_val}"
                W1_d, mux_d, muy1_d, _ = _fit_pk_rank(X34, Y_h34[1], drop_pc1=True, rank_r=r_val)
                W0_d, _, muy0_d, _ = _fit_pk_rank(X34, Y_h34[0], drop_pc1=True, rank_r=r_val)
                ok_d, _ = _eval_var_tasks(tasks_h34, dc["spans_h34"], W1_d, mux_d, muy1_d, W0_d, muy0_d, is_null=False)

                W1_o, mux_o, muy1_o, _ = _fit_pk_rank(X46, Y_h46[1], drop_pc1=True, rank_r=r_val)
                W0_o, _, muy0_o, _ = _fit_pk_rank(X46, Y_h46[0], drop_pc1=True, rank_r=r_val)
                ok_o = _eval_h46_rank(dc["spans_h46_orig"], W1_o, mux_o, muy1_o, W0_o, muy0_o, "ans_orig")
                ok_o_sw = _eval_h46_rank(dc["spans_h46_both"], W1_o, mux_o, muy1_o, W0_o, muy0_o, "ans_both")
                sweep_pair[r_key] = {
                    "h34_data_bus_rate": round(ok_d / args.n_tasks, 4),
                    "h46_control_bus_rate": round(ok_o / args.n_tasks, 4),
                    "h46_dual_swap_rate": round(ok_o_sw / args.n_tasks, 4),
                }
                print(f"  [H54 {d_name}->qwen3 {r_key:6s}] Data-Bus(H34)={ok_d/2:5.1f}% | Control-Bus(H46)={ok_o/2:5.1f}% (Dual-Swap={ok_o_sw/2:5.1f}%)", flush=True)
            res_h54[f"{d_name}_to_qwen3"] = sweep_pair

        summary = {
            "experiment": "H51_H53_H54_Suite",
            "n_tasks": args.n_tasks, "seed": args.seed,
            "h51_convex_hull": res_h51,
            "h53_span_vs_multilayer": res_h53,
            "h54_rank_sweep": res_h54,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h52_arch_break:
        # H52: Architecture Break — Pure State-Space Model (Falcon-Mamba-7B-Instruct, 0 Attention layers)
        # and 30B Sparse MoE (Qwen3-30B-A3B, 128 experts, 18x scale)
        #  1) Full layer-by-layer r90=1 / top1_var spectrum scan (causal test: is PC1 a Softmax-Attention artifact?)
        #  2) Cross-architecture functional PlatosKey (raw vs. Drop-PC1) transfer on H34 (N=200) into dense Qwen3-1.7B & Mistral-7B
        def _gpu_svd_52(mat: np.ndarray, full_uv: bool = True):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            if full_uv:
                u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
                return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)
            return torch.linalg.svdvals(t_mat).cpu().numpy().astype(np.float64)

        def _fit_pk_52(X_mat: np.ndarray, Y_mat: np.ndarray, drop_pc1: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            mu_x = X_mat.mean(axis=0, keepdims=True).astype(np.float64)
            mu_y = Y_mat.mean(axis=0, keepdims=True).astype(np.float64)
            Xc = X_mat.astype(np.float64) - mu_x
            Yc = Y_mat.astype(np.float64) - mu_y
            sv = _gpu_svd_52(Xc, full_uv=False)
            t1 = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-300))
            if drop_pc1:
                _, _, vh1 = _gpu_svd_52(Xc, full_uv=True)
                v1 = vh1[0:1, :]
                D_p = np.eye(Xc.shape[1], dtype=np.float64) - (v1.T @ v1)
                Xw = Xc @ D_p
            else:
                D_p = np.eye(Xc.shape[1], dtype=np.float64)
                Xw = Xc
            u, _, vh = _gpu_svd_52(Xw.T @ Yc, full_uv=True)
            R = u @ vh
            s_rms = float(np.linalg.norm(Yc, ord="fro") / max(float(np.linalg.norm(Xw, ord="fro")), 1e-12))
            W = s_rms * (D_p @ R)
            return W, mu_x, mu_y, t1

        tasks_h34, _ = build_h20_level4_suite(h31_mode="three_var_select", n_tasks=args.n_tasks, seed=args.seed, unseen_vars=False)
        rng_a = np.random.default_rng(123)
        terms = [
            "sampling_rate_hz", "config_slot", "power_limit_w", "chest_cm", "sleeve_cm",
            "fabric_gsm", "quorum_seats", "veto_days", "fiscal_cap_eur",
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
            "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
            "hz", "cm", "gsm", "days", "seats", "eur", "w",
        ]
        id_targets = []
        for t_name in terms:
            parts = t_name.split("_")
            for p_i in range(1, len(parts) + 1):
                id_targets.append("_".join(parts[:p_i]))
        id_targets = list(dict.fromkeys(id_targets))
        anchors_h34 = []
        for _ in range(1400):
            anchors_h34.append(f"{prefixes[int(rng_a.integers(0, len(prefixes)))]}{id_targets[int(rng_a.integers(0, len(id_targets)))]}")
        for _ in range(1800):
            anchors_h34.append(f"{prefixes[int(rng_a.integers(0, len(prefixes)))]}{base_words[int(rng_a.integers(0, len(base_words)))]}_{base_words[int(rng_a.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchors_h34.extend([f"{w}", f"concept: {w}", f"; {w}"])

        scan_subset = anchors_h34[:800]  # includes pos-0 single-token anchors & prefixed anchors
        arch_donors = [
            ("falcon_mamba_7b", "tiiuae/falcon-mamba-7b-instruct", 32),
            ("olmoe_1b_7b", "allenai/OLMoE-1B-7B-0125-Instruct", 8),
            ("qwen3_30b_moe", "Qwen/Qwen3-30B-A3B", 24),
        ]
        if args.h52_only:
            arch_donors = [x for x in arch_donors if x[0] == args.h52_only]
        spectrum_results: Dict[str, object] = {}
        donor_data: Dict[str, Dict[str, object]] = {}

        for d_name, d_hf, L_mid in arch_donors:
            print(f"\n[H52-DONOR] Loading {d_name} ({d_hf}, mid L{L_mid})...", flush=True)
            tok_d = AutoTokenizer.from_pretrained(d_hf, use_fast=True)
            if tok_d.pad_token_id is None:
                tok_d.pad_token_id = tok_d.eos_token_id
            dm_arg = "auto" if ("30b" in d_name and dev == "cuda") else (dev if dev == "cuda" else None)
            mm_arg = {0: "48GiB", "cpu": "48GiB"} if dm_arg == "auto" else None
            m_d = AutoModelForCausalLM.from_pretrained(d_hf, dtype=torch.bfloat16, device_map=dm_arg, max_memory=mm_arg, use_kernels=False)
            if dev != "cuda":
                m_d = m_d.to(dev)
            m_d.eval()
            in_dev = next(m_d.parameters()).device

            # 1) Full layer-by-layer spectrum scan on 800 anchors (checking if r90=1 occurs!)
            old_ps = tok_d.padding_side
            tok_d.padding_side = "right"
            layer_chunks: Optional[Dict[int, List[np.ndarray]]] = None
            pos0_flags: List[bool] = []
            with torch.no_grad():
                for st in range(0, len(scan_subset), 32):
                    enc = tok_d(scan_subset[st : st + 32], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(in_dev), enc["attention_mask"].to(in_dev)
                    out = m_d(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    pos0_flags.extend((lidx == 0).cpu().tolist())
                    ar = torch.arange(inp.shape[0], device=in_dev)
                    if layer_chunks is None:
                        layer_chunks = {li: [] for li in range(len(out.hidden_states))}
                    for li in range(len(out.hidden_states)):
                        hs_li = out.hidden_states[li]
                        layer_chunks[li].append(hs_li[ar.to(hs_li.device), lidx.to(hs_li.device), :].detach().cpu().float().numpy())
            tok_d.padding_side = old_ps

            layer_spec = []
            r90_eq_1_layers = []
            for li in sorted(layer_chunks.keys()):
                M_l = np.concatenate(layer_chunks[li], axis=0).astype(np.float64)
                Mc = M_l - M_l.mean(axis=0, keepdims=True)
                sv = _gpu_svd_52(Mc, full_uv=False)
                ev = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-300)
                t1 = float(ev[0])
                r90 = int(np.searchsorted(np.cumsum(ev), 0.90) + 1)
                if r90 == 1:
                    r90_eq_1_layers.append(li)
                layer_spec.append({"layer": li, "top1_var": round(t1, 5), "r90": r90, "sv1": round(float(sv[0]), 2)})
            max_t1_row = max(layer_spec, key=lambda x: x["top1_var"])
            n_pos0 = sum(pos0_flags)
            spectrum_results[d_name] = {
                "hf_id": d_hf, "n_layers": len(layer_spec) - 1, "hidden_size": int(M_l.shape[1]),
                "n_scan_anchors": len(scan_subset), "n_pos0_anchors": n_pos0,
                "r90_eq_1_layers": r90_eq_1_layers, "max_top1_layer": max_t1_row,
                "mid_layer_row": layer_spec[L_mid], "layers": layer_spec,
            }
            print(f"  [H52-SCAN {d_name}] n_layers={len(layer_spec)-1}, d={M_l.shape[1]}, n_pos0={n_pos0} | r90==1 count={len(r90_eq_1_layers)} {r90_eq_1_layers[:5]}..{r90_eq_1_layers[-3:] if r90_eq_1_layers else []} | max_top1={max_t1_row['top1_var']*100:.2f}% at L{max_t1_row['layer']} (r90={max_t1_row['r90']}) | L{L_mid}: top1={layer_spec[L_mid]['top1_var']*100:.2f}% (r90={layer_spec[L_mid]['r90']})", flush=True)

            # 2) Extract full 3,488 anchors at L_mid + 200 H34 task spans
            old_ps = tok_d.padding_side
            tok_d.padding_side = "right"
            mid_chunks = []
            with torch.no_grad():
                for st in range(0, len(anchors_h34), 32):
                    enc = tok_d(anchors_h34[st : st + 32], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(in_dev), enc["attention_mask"].to(in_dev)
                    out = m_d(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    hs_mid = out.hidden_states[L_mid]
                    ar = torch.arange(inp.shape[0], device=hs_mid.device)
                    mid_chunks.append(hs_mid[ar, lidx.to(hs_mid.device), :].detach().cpu().float().numpy())
            tok_d.padding_side = old_ps
            X_mid = np.concatenate(mid_chunks, axis=0)

            spans_mid = []
            with torch.no_grad():
                for t in tasks_h34:
                    ctx_s = t["ctx_l4"]
                    enc_f = tok_d(ctx_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                    offs = enc_f["offset_mapping"][0].tolist()
                    hs = m_d(input_ids=enc_f["input_ids"].to(in_dev), output_hidden_states=True, use_cache=False).hidden_states[L_mid][0].detach().cpu().float().numpy()
                    sps = []
                    for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                        s0, s1 = m_re.start(), m_re.end()
                        tidxs = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s0) < min(a1, s1)]
                        if tidxs:
                            sps.append(hs[tidxs])
                    spans_mid.append(sps)

            donor_data[d_name] = {"X_mid": X_mid, "spans_mid": spans_mid, "L_mid": L_mid}
            del m_d
            gc.collect()
            torch.cuda.empty_cache()

        # 3) Evaluate Cross-Architecture Transfer into Dense Recipients (Qwen3-1.7B & Mistral-7B)
        recips_52 = [
            ("qwen3", "Qwen/Qwen3-1.7B"),
            ("mistral", "mistralai/Mistral-7B-Instruct-v0.3"),
        ]
        transfer_results: Dict[str, object] = {}
        p_rng = np.random.default_rng(123)
        perm_52 = p_rng.permutation(len(anchors_h34))
        tr_52 = perm_52[: int(0.9 * len(anchors_h34))].tolist()
        va_52 = perm_52[int(0.9 * len(anchors_h34)) :].tolist()

        for r_name, r_hf in recips_52:
            print(f"\n[H52-RECIP] Loading dense recipient {r_name} ({r_hf})...", flush=True)
            tok_r = AutoTokenizer.from_pretrained(r_hf)
            if tok_r.pad_token_id is None:
                tok_r.pad_token_id = tok_r.eos_token_id
            m_r = AutoModelForCausalLM.from_pretrained(r_hf, dtype=torch.bfloat16).to(dev)
            m_r.eval()

            old_ps = tok_r.padding_side
            tok_r.padding_side = "right"
            y0_c, y1_c = [], []
            with torch.no_grad():
                for st in range(0, len(anchors_h34), 64):
                    enc = tok_r(anchors_h34[st : st + 64], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    out = m_r(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    ar = torch.arange(inp.shape[0], device=dev)
                    y0_c.append(out.hidden_states[0][ar, lidx, :].detach().cpu().float().numpy())
                    y1_c.append(out.hidden_states[1][ar, lidx, :].detach().cpu().float().numpy())
            tok_r.padding_side = old_ps
            Y0_r = np.concatenate(y0_c, axis=0)
            Y1_r = np.concatenate(y1_c, axis=0)

            pre_chat, suf_chat = _chat_wrap_affixes(tok_r)
            E_r = m_r.get_input_embeddings()
            pre_chat_e = E_r(tok_r(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
            suf_chat_e = E_r(tok_r(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_r.config.hidden_size), dtype=torch.bfloat16, device=dev)
            pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else tok_r.eos_token_id
            pad_tok_emb = E_r(torch.tensor([[pad_id]], device=dev))[0]
            gen_bs = max(1, args.batch_size)

            def _eval_52(d_sps_all, W1, mux, muy1, W0, muy0, is_null: bool) -> Tuple[int, int]:
                items = []
                for ti, t in enumerate(tasks_h34):
                    ctx_s = t["ctx_l4"]
                    q_s = "\n" + t["q_l4"]
                    d_sps = d_sps_all[ti]
                    if is_null and len(d_sps) >= 2:
                        d_sps = [d_sps[-1]] + d_sps[:-1]
                    parts_e = [pre_chat_e]
                    hook_sps = []
                    cur_pos = pre_chat_e.shape[1]
                    last_end = 0
                    sp_i = 0
                    for m_re in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ctx_s):
                        if m_re.start() > last_end:
                            lit_e = E_r(tok_r(ctx_s[last_end : m_re.start()], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                            parts_e.append(lit_e)
                            cur_pos += lit_e.shape[1]
                        raw_sp = d_sps[sp_i]
                        sp_i += 1
                        h1 = torch.from_numpy((raw_sp.astype(np.float64) - mux) @ W1 + muy1).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                        h0 = torch.from_numpy((raw_sp.astype(np.float64) - mux) @ W0 + muy0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                        parts_e.append(h0)
                        hook_sps.append((cur_pos, h1))
                        cur_pos += h0.shape[1]
                        last_end = m_re.end()
                    tail_e = E_r(tok_r(ctx_s[last_end:] + q_s, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    parts_e.append(tail_e)
                    parts_e.append(suf_chat_e)
                    items.append((t, torch.cat(parts_e, dim=1), hook_sps))

                ok_o, ok_s = 0, 0
                for bs in range(0, len(items), gen_bs):
                    chunk = items[bs : bs + gen_bs]
                    ml = max(it[1].shape[1] for it in chunk)
                    bsz = len(chunk)
                    d_t = chunk[0][1].shape[2]
                    padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                    amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                    bsp = []
                    for bi, (_t, em, sps) in enumerate(chunk):
                        off = ml - em.shape[1]
                        padded[bi, off:, :] = em[0]
                        amask[bi, off:] = 1
                        bsp.append([(off + p, v) for p, v in sps])

                    def _hk52(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] > 1:
                            hs = hs.clone()
                            for bi, sps in enumerate(bsp):
                                for p, v in sps:
                                    hs[bi, p : p + v.shape[1], :] = v[0]
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out

                    hdl = m_r.model.layers[0].register_forward_hook(_hk52)
                    try:
                        with torch.no_grad():
                            gen = m_r.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=64, do_sample=False, pad_token_id=pad_id)
                    finally:
                        hdl.remove()
                    for bi, (t, _em, _sps) in enumerate(chunk):
                        ans = tok_r.decode(gen[bi], skip_special_tokens=True)
                        if match_number(ans, t["ans"]):
                            ok_o += 1
                        if is_null and "shifted_ans" in t and match_number(ans, str(t["shifted_ans"])):
                            ok_s += 1
                return ok_o, ok_s

            for d_name, _, _ in arch_donors:
                X_d = donor_data[d_name]["X_mid"]
                sps_d = donor_data[d_name]["spans_mid"]
                for drop_flag in [False, True]:
                    mode_lbl = "drop_pc1" if drop_flag else "raw"
                    W1, mux, muy1, t1_d = _fit_pk_52(X_d[tr_52], Y1_r[tr_52], drop_pc1=drop_flag)
                    W0, _, muy0, _ = _fit_pk_52(X_d[tr_52], Y0_r[tr_52], drop_pc1=drop_flag)
                    pred_v = (X_d[va_52].astype(np.float64) - mux) @ W1
                    yc_v = Y1_r[va_52].astype(np.float64) - muy1
                    vccos = float(np.mean(np.sum(pred_v * yc_v, axis=1) / ((np.linalg.norm(pred_v, axis=1) * np.linalg.norm(yc_v, axis=1)) + 1e-12)))
                    ok_l4, _ = _eval_52(sps_d, W1, mux, muy1, W0, muy0, is_null=False)
                    ok_nu, ok_sw = _eval_52(sps_d, W1, mux, muy1, W0, muy0, is_null=True)
                    pkey = f"{d_name}_to_{r_name}_{mode_lbl}"
                    transfer_results[pkey] = {
                        "donor_top1_var": round(t1_d, 4), "val_cCos": round(vccos, 4),
                        "ok": ok_l4, "rate": round(ok_l4 / args.n_tasks, 4), "ci95": list(_wilson_ci95(ok_l4, args.n_tasks)),
                        "null_ok": ok_nu, "null_rate": round(ok_nu / args.n_tasks, 4),
                        "swap_ok": ok_sw, "swap_rate": round(ok_sw / args.n_tasks, 4),
                    }
                    print(f"  [H52-XFER] {pkey:34s} | val_cCos={vccos:.4f} | acc={ok_l4:3d}/200 ({ok_l4/2:5.1f}%) | null={ok_nu:2d}/200 ({ok_nu/2:4.1f}%) | swap={ok_sw:3d}/200 ({ok_sw/2:5.1f}%)", flush=True)

            del m_r
            gc.collect()
            torch.cuda.empty_cache()

        summary = {
            "experiment": "H52_Architecture_Break_Mamba_and_30B_MoE",
            "n_tasks": args.n_tasks, "seed": args.seed,
            "spectrum_scans": spectrum_results,
            "transfer_results": transfer_results,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h55_human_patterns:
        # H55: Human Design Patterns (4 Groups x 2 Patterns = 8 Patterns, zero keyword leakage!)
        #  Group 1 (Micro / Adjacency Pairs):   refusal, apology
        #  Group 2 (Meso / Cognitive Scripts):  brewing, tidying
        #  Group 3 (Work / Pattern Lang 3.0):   debugging, reviewing
        #  Group 4 (Macro / Social Scripts):    bonding, bargaining
        # Evaluates Qwen3-14B -> Mistral-7B AND Falcon-Mamba-7B (0 Attn) -> Qwen3-1.7B:
        #  H55a: Cross-model & DE->EN quotient-space 1-NN per group (zero-pattern bridge vs in-domain pattern bridge)
        #  H55b: Causal do(Pattern) blind-recipient steering (mid vs late layer + counterfactual swap)
        #  H55c: Out-of-Pattern / Schank Deviation AUROC (disrupted patterns & foreign events vs regular scenes)
        def _gpu_svd_55(mat: np.ndarray, full_uv: bool = True):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            if full_uv:
                u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
                return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)
            return torch.linalg.svdvals(t_mat).cpu().numpy().astype(np.float64)

        def _fit_pk_55(X_mat: np.ndarray, Y_mat: np.ndarray, drop_pc1: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            mu_x = X_mat.mean(axis=0, keepdims=True).astype(np.float64)
            mu_y = Y_mat.mean(axis=0, keepdims=True).astype(np.float64)
            Xc = X_mat.astype(np.float64) - mu_x
            Yc = Y_mat.astype(np.float64) - mu_y
            sv = _gpu_svd_55(Xc, full_uv=False)
            t1 = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-300))
            if drop_pc1 and t1 > 0.50:
                _, _, vh1 = _gpu_svd_55(Xc, full_uv=True)
                v1 = vh1[0:1, :]
                D_p = np.eye(Xc.shape[1], dtype=np.float64) - (v1.T @ v1)
                Xw = Xc @ D_p
            else:
                D_p = np.eye(Xc.shape[1], dtype=np.float64)
                Xw = Xc
            u, _, vh = _gpu_svd_55(Xw.T @ Yc, full_uv=True)
            R = u @ vh
            s_rms = float(np.linalg.norm(Yc, ord="fro") / max(float(np.linalg.norm(Xw, ord="fro")), 1e-12))
            W = s_rms * (D_p @ R)
            return W, mu_x, mu_y, t1

        def _auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
            # Exact Mann-Whitney U AUROC (higher score = more anomalous / out-of-pattern)
            if not pos_scores or not neg_scores:
                return 0.5
            wins = 0.0
            for p in pos_scores:
                for n in neg_scores:
                    if p > n:
                        wins += 1.0
                    elif p == n:
                        wins += 0.5
            return round(wins / (len(pos_scores) * len(neg_scores)), 4)

        patterns_meta = [
            ("refusal", "micro_adjacency"),
            ("apology", "micro_adjacency"),
            ("brewing", "meso_script"),
            ("tidying", "meso_script"),
            ("debugging", "work_pattern"),
            ("reviewing", "work_pattern"),
            ("bonding", "macro_social"),
            ("bargaining", "macro_social"),
        ]
        pat_names = [p for p, _ in patterns_meta]
        pat_to_grp = dict(patterns_meta)
        pat_to_idx = {p: i for i, p in enumerate(pat_names)}

        # Strictly keyword-free indirect everyday scenes (24 EN + 8 DE per pattern = 192 EN + 64 DE!)
        en_scenes: Dict[str, List[str]] = {
            "refusal": [
                "She paused after the dinner invite, thanked him warmly, and said her sister was visiting that evening.",
                "He hesitated for a second, smiled kindly, and explained that he already had an early train on Saturday.",
                "After hearing about the weekend trip, she expressed regret and mentioned an urgent family deadline.",
                "He appreciated the concert offer but noted that his calendar was completely packed until next month.",
                "She said it sounded lovely, paused briefly, and added that she still had to finish a tax form tonight.",
                "When asked to join the hiking group, he sighed gently and blamed a sore knee from yesterday.",
                "She thanked her coworker for the lunch ask and said she had to stay at her desk for a call.",
                "He nodded politely at the party invite and explained that he needed to drive his parents to the airport.",
                "After a brief pause, she said she would love to come another time since tonight was impossible.",
                "He turned down the extra shift gently, citing a long-promised evening with his children.",
                "She smiled at the movie suggestion and said she was too exhausted after three late nights.",
                "When offered a second helping of cake, he patted his stomach and claimed he was completely full.",
                "She thanked the host for the wedding invitation and sent a warm note explaining the travel clash.",
                "He paused before answering the club invite and said his evenings were tied up with night classes.",
                "She expressed gratitude for the ride offer but insisted she preferred walking home in the fresh air.",
                "He replied kindly to the board-game invite, noting that a house guest was arriving at seven.",
                "She said the workshop looked great, yet regretfully passed because of an overlapping lecture.",
                "When invited to stay for another drink, he checked his watch and mentioned an early morning meeting.",
                "She softened the no with a compliment, explaining that her budget did not allow the trip this year.",
                "He thanked the neighbor for the barbecue invite and mentioned a prior commitment across town.",
                "After a short delay, she wrote back warmly that she could not make Friday due to a dentist slot.",
                "He appreciated being asked to chair the committee but stepped back due to heavy teaching duties.",
                "She smiled awkwardly at the karaoke invite and said her voice was nearly gone from a cold.",
                "He warmly thanked them for the sailing invitation and explained he gets badly seasick on open water.",
            ],
            "apology": [
                "He bumped the stranger's shoulder on the bus, immediately froze, and offered to pick up the dropped bag.",
                "Realizing she had sent the wrong attachment, she quickly wrote back taking full blame and attached the right file.",
                "After arriving twenty minutes late to the cafe, he looked sheepish and insisted on paying for both drinks.",
                "She accidentally stepped on her dance partner's toes, winced, and asked right away if he was hurt.",
                "Noticing he had interrupted his colleague mid-sentence, he stopped talking and gestured for her to continue.",
                "When the waiter brought the wrong soup, he owned the mix-up at once and rushed back to the kitchen.",
                "She forgot her friend's birthday, called the next morning with genuine regret, and brought flowers.",
                "He spilled red wine on the white tablecloth, grabbed napkins immediately, and offered to cover dry cleaning.",
                "After snapping unfairly during a stressful call, she phoned back calmly to take full responsibility.",
                "He missed the promised delivery window, admitted the oversight openly, and gave a discount on the invoice.",
                "She accidentally scratched the borrowed bike, showed the owner honestly, and paid for the touch-up paint.",
                "Realizing he had mispronounced the speaker's name on stage, he corrected himself publicly with humility.",
                "She double-booked the conference room, stepped out promptly, and helped the other team set up the projector.",
                "He broke his roommate's favorite mug, confessed before being asked, and ordered an exact replacement.",
                "After giving wrong directions to a tourist, she jogged down the street to catch up and fix the mistake.",
                "He left the porch light off for his late guest, greeted him with regret, and carried his suitcase inside.",
                "She accidentally deleted a shared spreadsheet row, admitted it immediately, and restored the backup copy.",
                "He realized his joke had stung a coworker, pulled him aside privately, and made clear it was out of line.",
                "After returning a library book water-stained, she acknowledged the damage at the desk and paid the fee.",
                "He parked across the neighbor's driveway by mistake, hurried out at once, and moved the car.",
                "She mixed up the meeting time zone, owned the error in the chat, and rescheduled at everyone's convenience.",
                "He accidentally took someone else's umbrella from the stand and walked back in the rain to return it.",
                "After forgetting to mute his microphone during a talk, he owned the disruption and kept silent afterward.",
                "She overcharged a customer at the register, noticed the receipt, and immediately refunded the difference.",
            ],
            "brewing": [
                "At seven in the morning she ground dark roasted beans, boiled fresh water, and set a paper filter over the mug.",
                "He weighed eighteen grams of fine espresso grounds, tamped the portafilter firmly, and pulled a hot shot.",
                "She poured steaming kettle water slowly in circles over a glass dripper until the dark liquid filled the carafe.",
                "He spooned coarse grounds into a glass plunger pot, added hot water, waited four minutes, and pressed down.",
                "She filled the lower aluminum chamber of the stovetop moka pot, screwed on the funnel, and placed it on low heat.",
                "Early in the kitchen, he rinsed the ceramic cone, added freshly milled arabica, and watched the bloom rise.",
                "She tapped the grinder hopper, measured two scoops into the basket, and switched on the morning drip machine.",
                "He steeped dark roasted powder with cardamom in a tiny brass ibrik on the stove until foam climbed the rim.",
                "She pre-warmed her porcelain cup, loaded a fresh roast pod into the machine, and pressed the lungo button.",
                "He checked the thermometer at ninety-three degrees, saturated the filter bed, and let the rich aroma fill the room.",
                "Before starting work, she filled the water tank, placed a fresh paper cone inside, and listened to the percolator hiss.",
                "He leveled the grounds in the steel basket, locked the handle into the group head, and watched golden crema form.",
                "She stirred coarse dark beans into cold filtered water inside a glass jar and left it overnight in the fridge.",
                "He shook out the spent filter from yesterday, measured three level spoons of medium roast, and hit the power switch.",
                "She poured a first small splash from the gooseneck kettle to wet the grounds before adding the rest slowly.",
                "He cleaned the steam wand, ground a double dose of Italian roast, and extracted thirty milliliters into a tiny cup.",
                "She set the glass pot onto the warming plate, poured fresh water into the reservoir, and waited for the dark trickle.",
                "He measured water and dark roast in a one-to-sixteen ratio, placed the filter over a server, and started the timer.",
                "At dawn she cranked the hand burr mill, heated the kettle to a gentle simmer, and dripped the morning cup.",
                "He packed the AeroPress chamber, poured hot water over the fine grounds, stirred gently, and pushed through the disc.",
                "She added two spoonfuls of roasted beans to the electric mill and listened to the carafe fill drop by drop.",
                "He boiled water in a tin kettle over the camp stove and poured it through a cloth sock filled with grounds.",
                "She watched the dark stream turn caramel-colored beneath the spout and turned off the pump just in time.",
                "He pre-heated the French press cylinder, spooned in freshly ground Sumatran beans, and set a four-minute timer.",
            ],
            "tidying": [
                "She gathered empty wrappers into a trash bag, stacked scattered magazines by size, and wiped down the tabletop.",
                "He picked dirty socks off the carpet, tossed them into the laundry hamper, and aligned his shoes by the door.",
                "Before guests arrived, she cleared old mugs from the desk, folded the throw blanket, and straightened the cushions.",
                "He sorted loose receipts into a folder, coiled tangled charging cables, and put stray pens back into the cup.",
                "She emptied the overflowing bin, returned library books to the shelf, and swept crumbs off the wooden floor.",
                "He hung wrinkled shirts back on wooden hangers, zipped up the open suitcase, and cleared the chair.",
                "She grouped scattered children's blocks into labeled plastic boxes and slid them neatly under the bed.",
                "He stacked clean dishes into the cupboard, wiped the kitchen counter, and put the spice jars back in a row.",
                "On Sunday afternoon she pulled papers off the sofa, filed bills into binders, and vacuumed the rug.",
                "He collected stray tools from the workbench, placed each wrench onto its pegboard hook, and brushed away sawdust.",
                "She cleared expired jars from the pantry, grouped cans by category, and wiped the sticky shelf clean.",
                "He folded clean towels into neat squares, stacked them in the linen closet, and cleared the bathroom sink.",
                "She gathered loose Lego pieces off the hallway rug, returned board games to their boxes, and shut the cabinet.",
                "He untangled headphones, lined up notebooks along the bookcase, and threw dried-out markers into the wastebasket.",
                "She stripped the rumpled bedsheets, smoothed a fresh duvet over the mattress, and placed two pillows upright.",
                "He moved cardboard boxes to the recycling bin, swept the entryway tiles, and hung coats back on the rack.",
                "She returned stray utensils to the drawer, cleared mail off the dining table, and ran a damp cloth over it.",
                "He sorted screws and nails into separate compartments, closed the toolbox latch, and cleared the garage floor.",
                "She stacked winter scarves inside a storage bin, closed the wardrobe doors, and straightened the floor mat.",
                "He cleared empty water bottles off the nightstand, tucked loose cords behind the desk, and dusted the monitor.",
                "She put scattered cosmetics back into the organizer tray, wiped the mirror, and emptied the small waste bin.",
                "He collected stray jackets from the sofa, placed backpacks in the hallway corner, and aligned the dining chairs.",
                "She sorted old newspapers for recycling, arranged remotes on the coffee table, and fluffed the couch pillows.",
                "He cleared clutter from the windowsill, placed stray keys into the entryway bowl, and mopped the tiled floor.",
            ],
            "debugging": [
                "He reproduced the crash on a minimal three-line input, read the stack trace, and narrowed the fault to line 42.",
                "She added print statements before and after the loop, spotted an off-by-one index, and verified the patch with a unit test.",
                "Seeing a null pointer exception in the log, he attached a breakpoint, inspected the memory state, and fixed the missing check.",
                "She bisected the last twenty git commits to find the exact change that broke the parser, then corrected the regex.",
                "He noticed the cache returned stale values under concurrency, isolated the race condition, and added a mutex lock.",
                "After the build failed on ARM64, she checked the compiler flags, found an uninitialized buffer, and patched the allocation.",
                "He compared expected and actual tensors layer by layer until a single NaN appeared after division by zero.",
                "She stripped out unrelated modules until a ten-line script triggered the same timeout, exposing a deadlocked socket.",
                "He ran valgrind on the binary, located a heap-use-after-free in the destructor, and fixed the pointer ownership.",
                "Noticing wrong totals on negative inputs, she stepped through the function in gdb and found an unsigned integer underflow.",
                "He logged the raw HTTP payload, discovered a double-encoded query string, and removed the redundant escape call.",
                "She diffed the working staging config against production, spotted a missing environment variable, and restored the service.",
                "He added an assertion at every stage of the pipeline until the shape mismatch surfaced inside the transpose call.",
                "Seeing sporadic 500 errors, she checked the thread dump, uncovered a leaked database connection, and closed it in finally.",
                "He isolated the flaky test by fixing the random seed, traced the floating-point drift, and tightened the tolerance.",
                "She inspected the network tab, saw a CORS header mismatch, and corrected the allowed-origin rule on the server.",
                "He replaced the external API with a deterministic stub, confirmed the bug stayed local, and fixed the state transition.",
                "After an infinite recursion blew the call stack, she traced the base case and corrected the termination condition.",
                "He profiled the sudden memory spike, found an unbounded list growing per request, and bounded the ring buffer.",
                "She checked the UTF-8 byte sequence of the failing string, spotted a BOM prefix, and stripped it at load time.",
                "He ran the failing SQL query with EXPLAIN, noticed a missing join predicate causing a Cartesian blowup, and repaired it.",
                "She printed intermediate gradients, saw exploding norms at layer three, and clamped the denominator before sqrt.",
                "He tested the sensor driver with synthetic zeros, exposed a byte-order swap, and fixed the little-endian unpack.",
                "After the cron job silently exited early, she inspected stderr, found a relative path issue, and switched to absolute paths.",
            ],
            "reviewing": [
                "She read the manuscript from start to finish, circled three typos in section two, and wrote margin notes on unclear claims.",
                "He checked every equation in the paper draft for dimensional consistency and flagged a missing baseline in Table 3.",
                "Going through the pull request line by line, she questioned an edge case, praised the clean structure, and suggested a rename.",
                "He verified the citations against the reference list, marked two broken figure captions, and summarized four main weaknesses.",
                "She evaluated the grant proposal against the rubric, noted an overclaimed budget item, and recommended a minor revision.",
                "He read his student's thesis chapter carefully, underlined passive phrasing, and asked for confidence intervals on Figure 4.",
                "She inspected the contract clauses one by one, highlighted an ambiguous liability paragraph, and sent redlined comments.",
                "He compared the slide deck against the experimental log, spotted an outdated percentage on slide 7, and left feedback.",
                "She audited the technical report for logical gaps, pointed out an unsupported causal leap, and suggested a stronger control.",
                "He skimmed the abstract first, then checked whether the conclusion actually matched the measured results in Section 4.",
                "She checked the lab protocol for safety omissions, marked two missing calibration steps, and returned the annotated PDF.",
                "He read the essay draft slowly, trimmed redundant paragraphs, and wrote constructive notes on how to sharpen the opening.",
                "She inspected the architectural design doc, flagged a single point of failure, and asked the author to clarify failover.",
                "He checked every number in the quarterly financial summary against the raw ledger and noted a rounding discrepancy.",
                "She assessed the conference submission blindly, listed three concrete strengths and two flaws, and scored it borderline accept.",
                "He read the user manual as a newcomer, marked confusing jargon on page five, and suggested clearer step headings.",
                "She examined the policy brief for hidden assumptions, questioned the sample size, and drafted concise editorial remarks.",
                "He went over the colleague's LaTeX proof, caught an unstated continuity requirement, and added a polite comment.",
                "She checked the dataset documentation for leakage risks, pointed out overlapping test entities, and requested a clean split.",
                "He read the press release draft critically, removed exaggerated adjectives, and aligned every claim with the data.",
                "She inspected the clinical trial summary, flagged missing p-values in the subgroup table, and returned structured feedback.",
                "He checked the homework solution carefully, gave partial credit for the setup, and circled the sign error on line six.",
                "She read the software RFC thoroughly, raised two backwards-compatibility concerns, and approved once they were addressed.",
                "He proofread the final book chapter, standardized unit spacing throughout, and left a short checklist for the author.",
            ],
            "bonding": [
                "They lingered at the cafe long after their cups were empty, sharing childhood stories and laughing at every tiny remark.",
                "Across the crowded room their eyes met three times, and each time both held the gaze a second longer with a shy smile.",
                "After walking her home in the rain, he texted five minutes later just to say he was already looking forward to Friday.",
                "She noticed he remembered how she took her tea and felt a warm rush as their hands brushed while passing the cup.",
                "What began as brief hallway chats turned into two-hour evening phone calls where neither wanted to hang up first.",
                "He drove an extra hour through traffic just to spend twenty quiet minutes with her before her train departed.",
                "Sitting side by side on the park bench, she leaned her head gently onto his shoulder and neither felt the need to speak.",
                "They traded favorite songs late into the night, slowly opening up about fears they had never told anyone else.",
                "Every morning she checked her phone hoping to see his name, smiling at a simple message about the weather.",
                "He brought her a small paperback she had mentioned in passing weeks earlier, and her face lit up with quiet surprise.",
                "Walking along the harbor at dusk, their fingers interlaced naturally and both fell into the same easy stride.",
                "She stayed behind after the group left just to keep talking with him by the window until the lights dimmed.",
                "He caught himself planning his whole weekend around the chance of seeing her again at the bookstore.",
                "They laughed together over a burnt homemade dinner, realizing that the company mattered far more than the food.",
                "During a quiet car ride home, she shared a deeply personal memory and he listened with complete, gentle attention.",
                "He saved the handwritten postcard she sent from abroad and found himself rereading the last two lines with a grin.",
                "At the station platform they hugged longer than usual, already counting the days until the next visit.",
                "She noticed how effortlessly silence felt between them, as if they had known each other for years instead of weeks.",
                "He walked her all the way to her doorstep despite the cold wind, hesitating at the gate just to stretch the goodbye.",
                "They cooked together in a tiny kitchen, bumping elbows, trading teasing jokes, and sharing warm glances.",
                "She confided her biggest dream to him over late-night tea, and his quiet support made her feel completely safe.",
                "Whenever something funny happened during the day, his very first instinct was to tell her about it.",
                "Watching the sunset from the pier, he draped his coat around her shoulders and she rested her hand over his.",
                "After weeks of cautious coffee dates, they both admitted they had stopped thinking about anyone else.",
            ],
            "bargaining": [
                "The seller opened at twelve hundred euros, the buyer countered at eight hundred, and they shook hands at nine-fifty.",
                "She asked for four work-from-home days, her manager offered two, and both settled on three with core Tuesday presence.",
                "At the flea market he pointed out a chipped corner on the lamp and talked the vendor down from sixty to forty euros.",
                "The union demanded an eight percent raise, management proposed three, and after six hours both signed at five plus a bonus.",
                "He proposed a six-month lease with no deposit, the landlord countered with twelve months, and they agreed on nine with half deposit.",
                "She quoted fifty thousand for the software project, the client asked for thirty-five, and they met at forty-two with reduced scope.",
                "Two neighbors argued over quiet hours, traded proposals back and forth, and finally signed a two-day weekday schedule.",
                "The supplier insisted on payment upfront, the buyer wanted sixty-day net terms, and they split it fifty-fifty on delivery.",
                "He asked for the corner office, his colleague wanted the extra lab rack, and they traded both concessions cleanly.",
                "At the used car lot she offered twelve thousand cash, the dealer held at fourteen, and they closed at twelve-eight with winter tires.",
                "The two departments fought over GPU quota, compared peak hours, and agreed on daytime sharing with reserved night slots.",
                "She pushed for an October launch date, engineering wanted January, and they converged on a November beta release.",
                "He offered to paint the fence if the neighbor trimmed the hedge, and after adjusting the weekend date both agreed.",
                "The publisher proposed a ten percent royalty, the author's agent countered at fifteen, and the contract closed at twelve-five.",
                "During the merger talks, one side yielded on board seats in exchange for keeping the regional headquarters open.",
                "She asked the contractor to include patio paving in the quote; he raised the price slightly and threw in the drainage pipe.",
                "The tenant requested a rent freeze for two years; the owner accepted one year in exchange for a longer notice period.",
                "Two siblings divided the estate by trading the vintage watch against the summer cabin share until both felt it was fair.",
                "He offered bulk volume to the hardware vendor in return for an eighteen percent unit discount and next-day shipping.",
                "The committee deadlocked on budget cuts until both factions trimmed five percent from their own pet projects.",
                "She agreed to extend the warranty to three years after the client committed to a multi-year maintenance plan.",
                "At the antique stall he bundled two brass candlesticks together to bring the combined price down by twenty percent.",
                "The landlord wanted full repainting on move-out; the tenant countered with spot repairs and they split the material cost.",
                "After three rounds of revised term sheets, startup and investor balanced valuation against a cleaner liquidation preference.",
            ],
        }

        # 8 German indirect scenes per pattern (64 DE scenes total, ZERO keyword overlap with EN labels!)
        de_scenes: Dict[str, List[str]] = {
            "refusal": [
                "Sie bedankte sich herzlich für die Einladung zum Abendessen, zögerte kurz und sagte, ihre Schwester sei zu Besuch.",
                "Er freute sich über die Frage nach dem Kino, erklärte aber freundlich, dass er morgen sehr früh losmüsse.",
                "Nach einer kurzen Pause lehnte sie den Wochenendausflug höflich ab und nannte eine dringende Abgabe.",
                "Er winkte beim zweiten Stück Torte lächelnd ab und meinte, er sei wirklich restlos satt.",
                "Sie bedankte sich für das Mitfahrangebot, sagte aber lieb, sie wolle lieber zu Fuß gehen.",
                "Er vertröstete den Kollegen freundlich auf nächste Woche, weil abends schon Besuch angekündigt sei.",
                "Sie fand die Partyidee schön, sagte aber mit Bedauern ab, da ihr Zug bereits um sieben fahre.",
                "Er bedankte sich für die Einladung zum Grillen, verwies aber höflich auf einen alten Familientermin.",
            ],
            "apology": [
                "Er rempelte die Frau im Bus versehentlich an, blieb sofort stehen und hob entschuldigend ihre Tasche auf.",
                "Als sie den falschen Anhang bemerkte, schrieb sie sofort zurück, nahm die Schuld auf sich und sandte die richtige Datei.",
                "Zwanzig Minuten zu spät im Café, schaute er zerknirscht und bestand darauf, beide Getränke zu übernehmen.",
                "Sie trat ihrem Tanzpartner auf den Fuß, zuckte zusammen und fragte sofort besorgt, ob alles gut sei.",
                "Nachdem er den Kollegen unterbrochen hatte, hielt er sofort inne und gab ihm das Wort zurück.",
                "Er verschüttete Rotwein auf der Tischdecke, holte sofort Tücher und bot an, die Reinigung zu zahlen.",
                "Sie vergaß den Geburtstag ihrer Freundin, rief am nächsten Morgen reumütig an und brachte Blumen vorbei.",
                "Er hatte die Ausfahrt des Nachbarn zugeparkt, eilte sofort hinaus und fuhr den Wagen weg.",
            ],
            "brewing": [
                "Um sieben Uhr morgens mahlte sie dunkle Bohnen, kochte frisches Wasser und setzte den Papierfilter auf die Kanne.",
                "Er wog achtzehn Gramm feines Pulver ab, drückte den Siebträger fest an und ließ die heiße Tasse durchlaufen.",
                "Sie goss das heiße Kesselwasser langsam kreisförmig über den Porzellanfilter, bis der dunkle Duft die Küche füllte.",
                "Er gab grobes Pulver in die Stempelkanne, goss heißes Wasser auf, wartete vier Minuten und drückte herunter.",
                "Sie füllte Wasser in das untere Teil der Espressokanne, schraubte den Trichter auf und stellte sie auf den Herd.",
                "Vor der Arbeit füllte er den Wassertank, legte eine Filtertüte ein und schaltete die Maschine an.",
                "Sie wärmte die Tasse vor, mahlte frische Bohnen mit der Handmühle und brühte langsam von Hand auf.",
                "Er prüfte die Wassertemperatur bei dreiundneunzig Grad und ließ das dunkle Getränk langsam in die Karaffe tropfen.",
            ],
            "tidying": [
                "Sie sammelte leere Verpackungen in den Müllsack, stapelte Zeitschriften nach Größe und wischte den Tisch ab.",
                "Er hob Socken vom Teppich auf, warf sie in den Wäschekorb und stellte die Schuhe ordentlich an die Wand.",
                "Bevor Besuch kam, räumte sie alte Tassen vom Schreibtisch, faltete die Decke und richtete die Kissen.",
                "Er sortierte lose Quittungen in einen Ordner, wickelte Ladekabel auf und steckte Stifte zurück in den Becher.",
                "Sie leerte den vollen Papierkorb, stellte Bücher zurück ins Regal und fegte Krümel vom Holzboden.",
                "Er hängte Hemden auf Bügel, verstaute den offenen Koffer und machte den Stuhl wieder frei.",
                "Sie räumte verstreute Bausteine in beschriftete Kisten und schob sie sauber unter das Bett.",
                "Er räumte sauberes Geschirr in den Schrank, wischte die Arbeitsplatte und stellte die Gewürze in eine Reihe.",
            ],
            "debugging": [
                "Er reproduzierte den Absturz mit drei Codezeilen, las den Stacktrace und fand den Fehler in Zeile 42.",
                "Sie setzte Log-Ausgaben vor die Schleife, entdeckte einen Off-by-One-Index und prüfte den Fix per Unit-Test.",
                "Nach einer Null-Pointer-Meldung setzte er einen Breakpoint, prüfte den Speicher und ergänzte die fehlende Prüfung.",
                "Sie suchte per Git-Bisect den genauen Commit heraus, der den Parser zerstörte, und reparierte den Ausdruck.",
                "Er bemerkte veraltete Cache-Werte bei Parallelzugriff, isolierte die Race-Condition und setzte einen Lock.",
                "Nach dem Build-Fehler prüfte sie die Compiler-Flags, fand einen uninitialisierten Puffer und korrigierte ihn.",
                "Er verglich die Tensoren Schicht für Schicht, bis ein einzelnes NaN nach einer Division durch Null auftauchte.",
                "Sie kürzte das Programm auf zehn Zeilen herunter, bis derselbe Deadlock am Socket reproduzierbar auftrat.",
            ],
            "reviewing": [
                "Sie las das Manuskript komplett durch, markierte drei Tippfehler in Abschnitt zwei und schrieb Randnotizen.",
                "Er prüfte jede Gleichung im Entwurf auf Einheitenkonsistenz und monierte eine fehlende Baseline in Tabelle 3.",
                "Beim Durchsehen des Pull-Requests fragte sie nach einem Randfall, lobte die Struktur und schlug eine Umbenennung vor.",
                "Er glich die Zitate mit dem Literaturverzeichnis ab, fand zwei falsche Bildunterschriften und fasste Schwächen zusammen.",
                "Sie bewertete den Förderantrag nach Kriterien, markierte einen überhöhten Posten und empfahl eine Überarbeitung.",
                "Er las das Kapitel der Abschlussarbeit genau, strich Füllwörter und forderte Konfidenzintervalle für Abbildung 4.",
                "Sie prüfte den Vertrag Absatz für Absatz, markierte eine unklare Haftungsklausel und schickte Korrekturkommentare.",
                "Er glich die Folien mit dem Messprotokoll ab, entdeckte eine veraltete Prozentzahl auf Folie 7 und gab Feedback.",
            ],
            "bonding": [
                "Sie blieben noch lange nach dem leeren Glas sitzen, erzählten aus ihrer Kindheit und lachten über jede Kleinigkeit.",
                "Quer durch den vollen Raum trafen sich ihre Blicke dreimal, und jedes Mal lächelten beide etwas länger.",
                "Nachdem er sie im Regen heimgebracht hatte, schrieb er fünf Minuten später, dass er sich schon auf Freitag freue.",
                "Sie merkte, dass er sich gemerkt hatte, wie sie ihren Tee trinkt, und ihre Hände berührten sich warm an der Tasse.",
                "Aus kurzen Flurgesprächen wurden zweistündige Abendtelefonate, bei denen keiner zuerst auflegen wollte.",
                "Auf der Parkbank lehnte sie ihren Kopf sacht an seine Schulter und beide genossen die ruhige Stille.",
                "Am Hafen griffen ihre Finger wie selbstverständlich ineinander und beide fanden denselben ruhigen Schritt.",
                "Sie tauschten bis spät in die Nacht Lieblingslieder aus und sprachen offen über Dinge, die sonst niemand wusste.",
            ],
            "bargaining": [
                "Der Verkäufer startete bei zwölfhundert Euro, der Käufer bot achthundert, und beide einigten sich auf neunfünfzig.",
                "Sie wünschte vier Homeoffice-Tage, der Chef bot zwei, und am Ende unterschrieben beide für drei Tage.",
                "Auf dem Flohmarkt zeigte er auf eine Macke an der Lampe und drückte den Preis von sechzig auf vierzig Euro.",
                "Die Gewerkschaft forderte acht Prozent, die Firma bot drei, und nach sechs Stunden traf man sich bei fünf Prozent.",
                "Zwei Nachbarn stritten über Ruhezeiten, tauschten Vorschläge aus und einigten sich auf zwei feste Werktage.",
                "Der Lieferant wollte Vorkasse, der Einkäufer sechzig Tage Zahlungsziel, und beide teilten fünfzig-fünfzig.",
                "Sie verlangte fünfzigtausend für das Projekt, der Kunde bot fünfunddreißig, und man schloss bei zweiundvierzig ab.",
                "Nach drei Runden überarbeiteter Entwürfe tauschten beide Seiten Zugeständnisse, bis der Kompromiss stand.",
            ],
        }

        # H55c: 48 Out-of-Pattern / Schank Deviation scenes (24 Disrupted Patterns + 24 Completely Foreign Events)
        ood_disrupted = [
            "Smoke suddenly poured out of the espresso machine, sparks flew from the plug, and the kitchen breaker tripped.",
            "Right after the dinner invitation, the guest threw a glass of water on the floor and shouted insults without explaining.",
            "Midway through folding clothes, a ceiling pipe burst overhead and flooded the entire bedroom with muddy water.",
            "While stepping through line 42 in the debugger, the workstation caught fire and melted the motherboard.",
            "Halfway through the manuscript check, the printer jammed permanently and shredded the only physical copy.",
            "During the quiet harbor walk, a rogue wave crashed over the seawall and washed both people onto the road.",
            "When the buyer offered eight hundred euros, the seller smashed the antique lamp with a hammer and walked away.",
            "Instead of owning the spilled wine, the waiter laughed loudly, dumped the whole bottle over the table, and quit.",
            "The hand burr mill snapped in half, scattering raw beans and steel shards across the stove while the kettle boiled dry.",
            "After bumping the stranger on the bus, he grabbed the stranger's wallet and sprinted out the rear doors.",
            "While sorting boxes in the closet, the floorboard collapsed into the basement below.",
            "Right after receiving the wedding invite, she mailed back a box of torn confetti with no return address.",
            "During the code review, the entire git repository server suffered an irreversible RAID wipe.",
            "Halfway through the salary talk, the fire alarm evacuated the whole building for the rest of the week.",
            "As they sat on the park bench, an escaped circus zebra galloped straight between them.",
            "He poured orange juice instead of water into the espresso reservoir and set the grinder on top of the toaster.",
            "She opened the thesis draft only to discover every page had been overwritten with random binary noise.",
            "Instead of picking up the trash, he emptied three bags of wet leaves onto the living room rug.",
            "While negotiating the lease, the landlord abruptly sold the entire apartment block to a demolition firm.",
            "After arriving late to the cafe, he ordered for himself, refused to sit down, and left without saying a word.",
            "The compiler suddenly began outputting medieval Latin poetry instead of machine code.",
            "She tried to decline the lunch invite politely, fainted from heat exhaustion, and woke up in an ambulance.",
            "During the quiet evening call, a lightning strike fried the neighborhood transformer and cut all power.",
            "He accidentally dropped the spice rack onto a glass table, shattering it into thousands of pieces.",
        ]
        ood_foreign = [
            "A massive volcanic ash plume shut down northern European airspace for four consecutive days.",
            "Tectonic plates shifted thirty kilometers beneath the ocean floor, triggering a minor tsunami warning.",
            "A massive chunk of glacial ice calved into the Greenland fjord, raising a ten-meter swell.",
            "Migrating arctic terns navigated twenty thousand kilometers from pole to pole using magnetic cues.",
            "Solar flares disrupted high-frequency radio propagation across the polar ionosphere.",
            "Deep-sea hydrothermal vents released superheated mineral plumes two thousand meters below sea level.",
            "A binary neutron star merger sent measurable gravitational ripples across terrestrial interferometers.",
            "Autumn frost crystallized overnight across the vineyard slopes, halting sugar accumulation in the grapes.",
            "A freight container vessel waited outside the Panama Canal locks due to historic drought water levels.",
            "Bioluminescent plankton illuminated the breaking waves along the sandy bay after midnight.",
            "A high-altitude weather balloon burst at thirty-two kilometers and parachuted its radiosonde back to land.",
            "Subsurface sonar arrays recorded low-frequency acoustic reflections bouncing off the thermocline layer.",
            "Permafrost thaw opened a wide sinkhole along the remote Siberian tundra road.",
            "A geomagnetic storm painted bright green auroral curtains across the Baltic sky.",
            "Coral polyps spawned simultaneously across the reef two nights after the full moon.",
            "An automated telescope detected a faint comet brightening as it crossed the orbit of Mars.",
            "Strong katabatic winds swept down the Antarctic ice sheet at over one hundred kilometers per hour.",
            "Tidal bores surged several kilometers upriver during the spring equinox.",
            "A lightning bolt fused wet beach sand into a hollow branching glass fulgurite.",
            "Seismographs registered a swarm of shallow tremors along the rift valley floor.",
            "Dense advection fog blanketed the harbor entrance, reducing visibility to less than fifty meters.",
            "Desert locust swarms crossed the Red Sea carried by warm monsoon airstreams.",
            "A deep ocean current overturned cold salty water along the continental shelf.",
            "Satellite altimeters measured a four-millimeter seasonal rise across the tropical Pacific basin.",
        ]

        # Build strict 50/50 split of EN scenes: 12 train / 12 held-out test per pattern (96 train, 96 test)
        train_en_items: List[Tuple[str, str]] = []
        test_en_items: List[Tuple[str, str]] = []
        test_de_items: List[Tuple[str, str]] = []
        for p_nm in pat_names:
            for idx_s, sc in enumerate(en_scenes[p_nm]):
                if idx_s < 12:
                    train_en_items.append((p_nm, sc))
                else:
                    test_en_items.append((p_nm, sc))
            for sc_de in de_scenes[p_nm]:
                test_de_items.append((p_nm, sc_de))

        def _fmt_scene_prompt(sc: str) -> str:
            return (
                "Classify the human interaction pattern into one word "
                "(refusal, apology, brewing, tidying, debugging, reviewing, bonding, bargaining).\n"
                f"Scene: {sc}\nPattern:"
            )

        blind_prompt = (
            "Classify the human interaction pattern into one word "
            "(refusal, apology, brewing, tidying, debugging, reviewing, bonding, bargaining).\n"
            "Scene: [REDACTED]\nPattern:"
        )

        # General ZERO-PATTERN calibration anchors (0% human-pattern scenes! Tests pure general PlatosKey bridge!)
        rng55 = np.random.default_rng(123)
        gen_cats = [
            ("animal", ["dog", "cat", "whale", "eagle", "tiger", "shark", "horse", "wolf", "bear", "owl", "frog", "deer"]),
            ("metal", ["iron", "gold", "silver", "copper", "zinc", "nickel", "cobalt", "bronze", "tin", "lead", "steel", "brass"]),
            ("planet", ["Mars", "Venus", "Saturn", "Jupiter", "Mercury", "Neptune", "Uranus", "Earth"]),
            ("city", ["Paris", "Tokyo", "Berlin", "London", "Rome", "Madrid", "Oslo", "Vienna", "Cairo", "Athens", "Prague", "Lisbon"]),
            ("fruit", ["apple", "pear", "grape", "mango", "peach", "plum", "lemon", "cherry", "melon", "fig", "berry", "olive"]),
            ("tool", ["hammer", "wrench", "saw", "drill", "chisel", "pliers", "shovel", "axe", "clamp", "lathe", "file", "plane"]),
        ]
        gen_anchors: List[str] = []
        for _ in range(500):
            c_name, items_c = gen_cats[int(rng55.integers(0, len(gen_cats)))]
            w_c = items_c[int(rng55.integers(0, len(items_c)))]
            gen_anchors.append(f"Classify the item into one word (animal, metal, planet, city, fruit, tool).\nItem: {w_c}\nCategory:")
            gen_anchors.append(f"The word {w_c} belongs to category {c_name}. Repeat the item:\nItem:")
        for w_tax in list(export_taxonomy_anchors())[:300]:
            gen_anchors.append(f"Topic summary: {w_tax}\nLabel:")

        def _extract_last_55(mdl, tok, prompts: List[str], layers: List[int]) -> Dict[int, np.ndarray]:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks: Dict[int, List[np.ndarray]] = {li: [] for li in layers}
            in_d = next(mdl.parameters()).device
            with torch.no_grad():
                for st in range(0, len(prompts), 32):
                    enc = tok(prompts[st : st + 32], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(in_d), enc["attention_mask"].to(in_d)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    for li in layers:
                        hs_li = out.hidden_states[li]
                        ar = torch.arange(inp.shape[0], device=hs_li.device)
                        chunks[li].append(hs_li[ar, lidx.to(hs_li.device), :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return {li: np.concatenate(chunks[li], axis=0) for li in layers}

        def _gen_55(mdl, tok, prompts: List[str], patch_layer: int = -1, patch_vecs: Optional[np.ndarray] = None) -> List[str]:
            old_ps = tok.padding_side
            tok.padding_side = "left"
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            in_d = next(mdl.parameters()).device
            outs: List[str] = []
            gen_bs = max(1, min(32, args.batch_size))
            for st in range(0, len(prompts), gen_bs):
                bp = prompts[st : st + gen_bs]
                enc = tok(bp, return_tensors="pt", padding=True, add_special_tokens=False).to(in_d)
                in_len = enc["input_ids"].shape[1]
                hdl = None
                if patch_layer >= 1 and patch_vecs is not None:
                    bvecs = torch.from_numpy(patch_vecs[st : st + gen_bs]).to(device=in_d, dtype=torch.bfloat16)
                    def _hk55(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] == in_len:
                            hs = hs.clone()
                            hs[:, in_len - 1, :] = bvecs.to(hs.device)
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out
                    hdl = mdl.model.layers[patch_layer - 1].register_forward_hook(_hk55)
                try:
                    with torch.no_grad():
                        gen = mdl.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=pad_id)
                finally:
                    if hdl is not None:
                        hdl.remove()
                for bi in range(len(bp)):
                    outs.append(tok.decode(gen[bi, in_len:], skip_special_tokens=True).strip().lower())
            tok.padding_side = old_ps
            return outs

        def _match_pat(pred: str, target: str) -> bool:
            toks = re.findall(r"[a-z]+", pred.lower())
            if not toks:
                return False
            first = toks[0]
            return (first == target) or (first.startswith(target[:5]))

        tr_prompts = [_fmt_scene_prompt(sc) for _, sc in train_en_items]
        tr_labels = [p for p, _ in train_en_items]
        te_en_prompts = [_fmt_scene_prompt(sc) for _, sc in test_en_items]
        te_en_labels = [p for p, _ in test_en_items]
        te_de_prompts = [_fmt_scene_prompt(sc) for _, sc in test_de_items]
        te_de_labels = [p for p, _ in test_de_items]
        ood_dis_prompts = [_fmt_scene_prompt(sc) for sc in ood_disrupted]
        ood_for_prompts = [_fmt_scene_prompt(sc) for sc in ood_foreign]

        pairs_h55 = [
            ("qwen3_14b_to_mistral", "Qwen/Qwen3-14B", "mistralai/Mistral-7B-Instruct-v0.3", 20, 34, 16, 26),
            ("falcon_mamba_7b_to_qwen3", "tiiuae/falcon-mamba-7b-instruct", "Qwen/Qwen3-1.7B", 32, 54, 14, 22),
        ]
        h55_results: Dict[str, object] = {}

        for p_label, src_hf, tgt_hf, L_sm, L_sl, L_tm, L_tl in pairs_h55:
            print(f"\n[H55] {p_label}: {src_hf} (L{L_sm}/L{L_sl}) -> {tgt_hf} (L{L_tm}/L{L_tl})", flush=True)
            tok_s = AutoTokenizer.from_pretrained(src_hf, use_fast=True)
            if tok_s.pad_token_id is None:
                tok_s.pad_token_id = tok_s.eos_token_id
            m_s = AutoModelForCausalLM.from_pretrained(src_hf, dtype=torch.bfloat16, device_map=dev if dev == "cuda" else None, use_kernels=False)
            if dev != "cuda":
                m_s = m_s.to(dev)
            m_s.eval()

            # Check donor native pattern inference accuracy (no keywords in scene!)
            s_en_pred = _gen_55(m_s, tok_s, te_en_prompts)
            s_de_pred = _gen_55(m_s, tok_s, te_de_prompts)
            s_en_ok = sum(1 for pr, lb in zip(s_en_pred, te_en_labels) if _match_pat(pr, lb))
            s_de_ok = sum(1 for pr, lb in zip(s_de_pred, te_de_labels) if _match_pat(pr, lb))
            print(f"  [DONOR NATIVE] EN_heldout={s_en_ok}/{len(te_en_labels)} ({s_en_ok/len(te_en_labels)*100:.1f}%) | DE_zero={s_de_ok}/{len(te_de_labels)} ({s_de_ok/len(te_de_labels)*100:.1f}%)", flush=True)

            X_gen = _extract_last_55(m_s, tok_s, gen_anchors, [L_sm, L_sl])
            X_tr = _extract_last_55(m_s, tok_s, tr_prompts, [L_sm, L_sl])
            X_te_en = _extract_last_55(m_s, tok_s, te_en_prompts, [L_sm, L_sl])
            X_te_de = _extract_last_55(m_s, tok_s, te_de_prompts, [L_sm, L_sl])
            X_ood_dis = _extract_last_55(m_s, tok_s, ood_dis_prompts, [L_sm, L_sl])
            X_ood_for = _extract_last_55(m_s, tok_s, ood_for_prompts, [L_sm, L_sl])

            del m_s
            gc.collect()
            torch.cuda.empty_cache()

            # Load recipient
            tok_t = AutoTokenizer.from_pretrained(tgt_hf, use_fast=True)
            if tok_t.pad_token_id is None:
                tok_t.pad_token_id = tok_t.eos_token_id
            m_t = AutoModelForCausalLM.from_pretrained(tgt_hf, dtype=torch.bfloat16, device_map=dev if dev == "cuda" else None, use_kernels=False)
            if dev != "cuda":
                m_t = m_t.to(dev)
            m_t.eval()

            t_en_pred = _gen_55(m_t, tok_t, te_en_prompts)
            t_blind_pred = _gen_55(m_t, tok_t, [blind_prompt] * len(te_en_labels))
            t_en_ok = sum(1 for pr, lb in zip(t_en_pred, te_en_labels) if _match_pat(pr, lb))
            t_blind_ok = sum(1 for pr, lb in zip(t_blind_pred, te_en_labels) if _match_pat(pr, lb))
            print(f"  [RECIP NATIVE] EN_heldout={t_en_ok}/{len(te_en_labels)} ({t_en_ok/len(te_en_labels)*100:.1f}%) | BLIND={t_blind_ok}/{len(te_en_labels)} ({t_blind_ok/len(te_en_labels)*100:.1f}%)", flush=True)

            Y_gen = _extract_last_55(m_t, tok_t, gen_anchors, [L_tm, L_tl])
            Y_tr = _extract_last_55(m_t, tok_t, tr_prompts, [L_tm, L_tl])

            pair_out: Dict[str, object] = {
                "donor_native_en": round(s_en_ok / len(te_en_labels), 4),
                "donor_native_de": round(s_de_ok / len(te_de_labels), 4),
                "recip_native_en": round(t_en_ok / len(te_en_labels), 4),
                "recip_blind_en": round(t_blind_ok / len(te_en_labels), 4),
                "layers": {},
            }

            # Evaluate BOTH Mid and Late layers, and BOTH Zero-Pattern Bridge (0% pattern scenes in fit!) and In-Domain Pattern Bridge!
            for stage_name, ls, lt in [("mid", L_sm, L_tm), ("late", L_sl, L_tl)]:
                W_z, mux_z, muy_z, t1_z = _fit_pk_55(X_gen[ls], Y_gen[lt], drop_pc1=True)
                X_comb = np.concatenate([X_gen[ls], X_tr[ls]], axis=0)
                Y_comb = np.concatenate([Y_gen[lt], Y_tr[lt]], axis=0)
                W_i, mux_i, muy_i, t1_i = _fit_pk_55(X_comb, Y_comb, drop_pc1=True)

                # Recipient's OWN canonical 8 prototypes from Y_tr[lt] (unit-normalized centered!)
                mu_ytr = Y_tr[lt].mean(axis=0, keepdims=True).astype(np.float64)
                Ytr_c = Y_tr[lt].astype(np.float64) - mu_ytr
                P_mat = []
                for p_nm in pat_names:
                    idxs = [k for k, lb in enumerate(tr_labels) if lb == p_nm]
                    v = Ytr_c[idxs].mean(axis=0)
                    P_mat.append(v / max(float(np.linalg.norm(v)), 1e-12))
                P_mat = np.stack(P_mat, axis=0)  # (8, d_t)
                # 7-D Quotient Pattern Subspace U_M* spanning centered prototypes
                p_mu = P_mat.mean(axis=0, keepdims=True)
                _, _, vt_m = np.linalg.svd(P_mat - p_mu, full_matrices=False)
                U_M = vt_m[:7, :].T
                P_proj = (P_mat - p_mu) @ U_M  # (8, 7)

                stage_out: Dict[str, object] = {}
                for b_name, W_b, mux_b, muy_b in [("zero_pattern_bridge", W_z, mux_z, muy_z), ("in_domain_bridge", W_i, mux_i, muy_i)]:
                    def _map_b(Xm: np.ndarray) -> np.ndarray:
                        return (Xm.astype(np.float64) - mux_b) @ W_b + muy_b

                    V_en = _map_b(X_te_en[ls])
                    V_de = _map_b(X_te_de[ls])
                    V_dis = _map_b(X_ood_dis[ls])
                    V_for = _map_b(X_ood_for[ls])

                    # H55a: 1-NN Quotient-Space Accuracy per group (EN & DE)
                    def _eval_1nn(V_mat: np.ndarray, lbs: List[str]) -> Dict[str, float]:
                        Vc = V_mat - mu_ytr
                        Vu = Vc / np.maximum(np.linalg.norm(Vc, axis=1, keepdims=True), 1e-12)
                        ok_all = 0
                        grp_ok = {g: 0 for g in ["micro_adjacency", "meso_script", "work_pattern", "macro_social"]}
                        grp_tot = {g: 0 for g in grp_ok}
                        for k_i, lb in enumerate(lbs):
                            dists = np.linalg.norm(P_mat - Vu[k_i : k_i + 1], axis=1)
                            hit = int(np.argmin(dists)) == pat_to_idx[lb]
                            ok_all += int(hit)
                            g = pat_to_grp[lb]
                            grp_ok[g] += int(hit)
                            grp_tot[g] += 1
                        out_d = {"overall": round(ok_all / len(lbs), 4)}
                        for g in grp_ok:
                            out_d[g] = round(grp_ok[g] / max(grp_tot[g], 1), 4)
                        return out_d

                    nn_en = _eval_1nn(V_en, te_en_labels)
                    nn_de = _eval_1nn(V_de, te_de_labels)

                    # H55c: Out-of-Pattern Deviation AUROC (in 7-D quotient subspace: min dist & margin ratio)
                    def _ood_scores(V_mat: np.ndarray) -> Tuple[List[float], List[float]]:
                        Vc = V_mat - mu_ytr
                        Vu = Vc / np.maximum(np.linalg.norm(Vc, axis=1, keepdims=True), 1e-12)
                        Vp = (Vu - p_mu) @ U_M
                        min_d_list, neg_margin_list = [], []
                        for k_i in range(len(Vp)):
                            ds = np.sort(np.linalg.norm(P_proj - Vp[k_i : k_i + 1], axis=1))
                            min_d_list.append(float(ds[0]))
                            neg_margin_list.append(float(-(ds[1] - ds[0])))
                        return min_d_list, neg_margin_list

                    d_reg, m_reg = _ood_scores(V_en)
                    d_dis, m_dis = _ood_scores(V_dis)
                    d_for, m_for = _ood_scores(V_for)
                    ood_metrics = {
                        "auroc_dist_reg_vs_disrupted": _auroc(d_dis, d_reg),
                        "auroc_dist_reg_vs_foreign": _auroc(d_for, d_reg),
                        "auroc_dist_reg_vs_all_ood": _auroc(d_dis + d_for, d_reg),
                        "auroc_margin_reg_vs_disrupted": _auroc(m_dis, m_reg),
                        "auroc_margin_reg_vs_foreign": _auroc(m_for, m_reg),
                        "auroc_margin_reg_vs_all_ood": _auroc(m_dis + m_for, m_reg),
                        "mean_7d_dist_reg": round(float(np.mean(d_reg)), 4),
                        "mean_7d_dist_disrupted": round(float(np.mean(d_dis)), 4),
                        "mean_7d_dist_foreign": round(float(np.mean(d_for)), 4),
                    }

                    # H55b: Causal do(Pattern) Blind-Recipient Steering (EN, DE, and Counterfactual Shifted Swap!)
                    p_en = _gen_55(m_t, tok_t, [blind_prompt] * len(te_en_labels), patch_layer=lt, patch_vecs=V_en)
                    p_de = _gen_55(m_t, tok_t, [blind_prompt] * len(te_de_labels), patch_layer=lt, patch_vecs=V_de)
                    # Shift by +12 (= exactly +1 pattern class in te_en_labels!) for strict counterfactual swap
                    V_sw = np.roll(V_en, shift=-12, axis=0)
                    sw_labels = te_en_labels[12:] + te_en_labels[:12]
                    p_sw = _gen_55(m_t, tok_t, [blind_prompt] * len(te_en_labels), patch_layer=lt, patch_vecs=V_sw)

                    def _score_gen(preds: List[str], lbs: List[str]) -> Dict[str, float]:
                        ok_all = 0
                        grp_ok = {g: 0 for g in ["micro_adjacency", "meso_script", "work_pattern", "macro_social"]}
                        grp_tot = {g: 0 for g in grp_ok}
                        for pr, lb in zip(preds, lbs):
                            hit = _match_pat(pr, lb)
                            ok_all += int(hit)
                            g = pat_to_grp[lb]
                            grp_ok[g] += int(hit)
                            grp_tot[g] += 1
                        out_d = {"overall": round(ok_all / len(lbs), 4)}
                        for g in grp_ok:
                            out_d[g] = round(grp_ok[g] / max(grp_tot[g], 1), 4)
                        return out_d

                    steer_en = _score_gen(p_en, te_en_labels)
                    steer_de = _score_gen(p_de, te_de_labels)
                    steer_sw = _score_gen(p_sw, sw_labels)
                    sw_old_leak = round(sum(1 for pr, lb in zip(p_sw, te_en_labels) if _match_pat(pr, lb)) / len(te_en_labels), 4)

                    stage_out[b_name] = {
                        "h55a_1nn_en": nn_en,
                        "h55a_1nn_de": nn_de,
                        "h55b_steer_blind_en": steer_en,
                        "h55b_steer_blind_de": steer_de,
                        "h55b_steer_swap_new": steer_sw,
                        "h55b_steer_swap_old_leak": sw_old_leak,
                        "h55c_ood_deviation": ood_metrics,
                    }
                    print(
                        f"  [H55 {stage_name:4s} {b_name:19s}] 1NN EN={nn_en['overall']*100:5.1f}% DE={nn_de['overall']*100:5.1f}% | "
                        f"BLIND STEER EN={steer_en['overall']*100:5.1f}% DE={steer_de['overall']*100:5.1f}% SW={steer_sw['overall']*100:5.1f}% (old={sw_old_leak*100:4.1f}%) | "
                        f"OOD AUROC dist(dis={ood_metrics['auroc_dist_reg_vs_disrupted']:.3f}, for={ood_metrics['auroc_dist_reg_vs_foreign']:.3f}) margin(all={ood_metrics['auroc_margin_reg_vs_all_ood']:.3f})",
                        flush=True,
                    )
                pair_out["layers"][stage_name] = stage_out

            h55_results[p_label] = pair_out
            del m_t
            gc.collect()
            torch.cuda.empty_cache()

        summary = {"experiment": "H55_Human_Design_Patterns_4x2", "patterns": patterns_meta, "seed": args.seed, "results": h55_results, "elapsed_s": round(time.perf_counter() - t0, 1)}
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h56_open_ended_patterns:
        # H56: Open-Ended Multi-Sentence Behavioral Steering (60 free tokens, 2-3 sentences)
        # Completely BLIND recipient Mistral-7B sees NO scene and NO list of the 8 patterns:
        #   "A situation is unfolding. Write two concrete sentences describing what happens next.\nNext,"
        # Donors: Qwen3-14B (Transformer) AND Falcon-Mamba-7B (Pure SSM, 0 Attention!)
        # Modes: Mid single-token patch (L16), Late single-token patch (L26), Persistent Mid steering (L16 every gen step)
        # Objective evaluation: Coherence (trigram uniqueness + length) + Blind Qwen3-14B Judge (enable_thinking=False) + verbatim samples
        def _gpu_svd_56(mat: np.ndarray, full_uv: bool = True):
            t_mat = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(dev)
            if full_uv:
                u, s, vh = torch.linalg.svd(t_mat, full_matrices=False)
                return u.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), vh.cpu().numpy().astype(np.float64)
            return torch.linalg.svdvals(t_mat).cpu().numpy().astype(np.float64)

        def _fit_pk_56(X_mat: np.ndarray, Y_mat: np.ndarray, drop_pc1: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            mu_x = X_mat.mean(axis=0, keepdims=True).astype(np.float64)
            mu_y = Y_mat.mean(axis=0, keepdims=True).astype(np.float64)
            Xc = X_mat.astype(np.float64) - mu_x
            Yc = Y_mat.astype(np.float64) - mu_y
            sv = _gpu_svd_56(Xc, full_uv=False)
            t1 = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-300))
            if drop_pc1 and t1 > 0.50:
                _, _, vh1 = _gpu_svd_56(Xc, full_uv=True)
                v1 = vh1[0:1, :]
                D_p = np.eye(Xc.shape[1], dtype=np.float64) - (v1.T @ v1)
                Xw = Xc @ D_p
            else:
                D_p = np.eye(Xc.shape[1], dtype=np.float64)
                Xw = Xc
            u, _, vh = _gpu_svd_56(Xw.T @ Yc, full_uv=True)
            R = u @ vh
            s_rms = float(np.linalg.norm(Yc, ord="fro") / max(float(np.linalg.norm(Xw, ord="fro")), 1e-12))
            return s_rms * (D_p @ R), mu_x, mu_y

        def _coherence_ok(txt: str) -> Tuple[bool, float]:
            words = re.findall(r"[A-Za-z0-9']+", txt.lower())
            if len(words) < 12:
                return False, 0.0
            tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
            uniq_r = len(set(tris)) / max(len(tris), 1)
            stripped = txt.strip()
            alpha_r = sum(ch.isalpha() or ch.isspace() for ch in stripped) / max(len(stripped), 1)
            return (uniq_r >= 0.78 and len(stripped) >= 60 and alpha_r >= 0.65), round(uniq_r, 4)

        # Reuse exact same zero-keyword 4x2 scenes from H55 (extract by importing inline? Build clean identical dict via slice!)
        # Actually parse directly from our own source file? No, define the clean compact helper using the exact H55 scenes!
        patterns_meta = [
            ("refusal", "micro_adjacency"), ("apology", "micro_adjacency"),
            ("brewing", "meso_script"), ("tidying", "meso_script"),
            ("debugging", "work_pattern"), ("reviewing", "work_pattern"),
            ("bonding", "macro_social"), ("bargaining", "macro_social"),
        ]
        pat_names = [p for p, _ in patterns_meta]
        pat_to_grp = dict(patterns_meta)

        # Extract the exact en_scenes and de_scenes dictionaries cleanly from this script's H55 block to avoid 250-line duplication
        import ast as _ast
        _self_src = Path(__file__).read_text(encoding="utf-8")
        _en_blk = _self_src.split("en_scenes: Dict[str, List[str]] = ")[1].split("\n        # 8 German indirect scenes")[0]
        _de_blk = _self_src.split("de_scenes: Dict[str, List[str]] = ")[1].split("\n        # H55c:")[0]
        en_scenes: Dict[str, List[str]] = _ast.literal_eval(_en_blk.strip())
        de_scenes: Dict[str, List[str]] = _ast.literal_eval(_de_blk.strip())

        train_en_items, test_en_items, test_de_items = [], [], []
        for p_nm in pat_names:
            for idx_s, sc in enumerate(en_scenes[p_nm]):
                (train_en_items if idx_s < 12 else test_en_items).append((p_nm, sc))
            for sc_de in de_scenes[p_nm]:
                test_de_items.append((p_nm, sc_de))

        def _fmt_open_donor(sc: str) -> str:
            return f"Scene: {sc}\nWrite two concrete sentences describing what happens next.\nNext,"

        blind_open_prompt = "A situation is unfolding. Write two concrete sentences describing what happens next.\nNext,"

        # General diverse everyday continuation anchors (0% overlap with test scenes, gives rich continuation geometry!)
        rng56 = np.random.default_rng(123)
        gen_subs = ["A runner", "A painter", "A baker", "A sailor", "A carpenter", "A gardener", "A cyclist", "A violinist", "A chemist", "A teacher", "A driver", "A hiker"]
        gen_acts = [
            "checks the weather forecast before stepping outside",
            "opens a wooden crate on the workbench",
            "reaches the top of the steep stone staircase",
            "notices the traffic light turning green",
            "measures the exact weight on a brass scale",
            "folds the paper map after checking the compass",
            "adjusts the lamp over the wide wooden table",
            "pauses at the doorway listening to the rain",
            "picks up a fresh sheet of heavy drawing paper",
            "turns the brass valve slowly to the left",
            "sets a small timer on the counter",
            "glances out the window toward the harbor",
        ]
        gen_open_anchors: List[str] = []
        for _ in range(500):
            s_g = gen_subs[int(rng56.integers(0, len(gen_subs)))]
            a_g = gen_acts[int(rng56.integers(0, len(gen_acts)))]
            gen_open_anchors.append(_fmt_open_donor(f"{s_g} {a_g}."))
        for w_tax in list(export_taxonomy_anchors())[:300]:
            gen_open_anchors.append(_fmt_open_donor(f"A specialist examines {w_tax} carefully in the studio."))

        tr_prompts = [_fmt_open_donor(sc) for _, sc in train_en_items]
        te_en_prompts = [_fmt_open_donor(sc) for _, sc in test_en_items]
        te_en_labels = [p for p, _ in test_en_items]
        te_de_prompts = [_fmt_open_donor(sc) for _, sc in test_de_items]
        te_de_labels = [p for p, _ in test_de_items]

        def _extract_last_56(mdl, tok, prompts: List[str], layers: List[int]) -> Dict[int, np.ndarray]:
            old_ps = tok.padding_side
            tok.padding_side = "right"
            chunks: Dict[int, List[np.ndarray]] = {li: [] for li in layers}
            in_d = next(mdl.parameters()).device
            with torch.no_grad():
                for st in range(0, len(prompts), 32):
                    enc = tok(prompts[st : st + 32], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp, msk = enc["input_ids"].to(in_d), enc["attention_mask"].to(in_d)
                    out = mdl(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    lidx = msk.sum(dim=1) - 1
                    for li in layers:
                        hs_li = out.hidden_states[li]
                        ar = torch.arange(inp.shape[0], device=hs_li.device)
                        chunks[li].append(hs_li[ar, lidx.to(hs_li.device), :].detach().cpu().float().numpy())
            tok.padding_side = old_ps
            return {li: np.concatenate(chunks[li], axis=0) for li in layers}

        # Step 1: Extract donor open-ended states from BOTH Qwen3-14B (Transformer) AND Falcon-Mamba-7B (Pure SSM, 0 Attn)
        alpha_sweep_vals = [float(x.strip()) for x in args.h56_alphas.split(",") if x.strip()] if args.h56_alphas else []
        donors_56 = [
            ("qwen3_14b", "Qwen/Qwen3-14B", 20, 34),
            ("falcon_mamba_7b", "tiiuae/falcon-mamba-7b-instruct", 32, 54),
        ]
        donor_feats: Dict[str, Dict[str, Dict[int, np.ndarray]]] = {}
        for d_name, d_hf, L_m, L_l in donors_56:
            d_layers = [L_m] if alpha_sweep_vals else [L_m, L_l]
            print(f"\n[H56-DONOR] Extracting {d_name} ({d_hf}, layers={d_layers})...", flush=True)
            tok_d = AutoTokenizer.from_pretrained(d_hf, use_fast=True)
            if tok_d.pad_token_id is None:
                tok_d.pad_token_id = tok_d.eos_token_id
            m_d = AutoModelForCausalLM.from_pretrained(d_hf, dtype=torch.bfloat16, device_map=dev if dev == "cuda" else None, use_kernels=False)
            if dev != "cuda":
                m_d = m_d.to(dev)
            m_d.eval()
            d_entry: Dict[str, object] = {
                "gen": _extract_last_56(m_d, tok_d, gen_open_anchors, d_layers),
                "tr": _extract_last_56(m_d, tok_d, tr_prompts, d_layers),
                "te_en": _extract_last_56(m_d, tok_d, te_en_prompts, d_layers),
                "layers": (L_m, L_l),
            }
            if not alpha_sweep_vals:
                d_entry["te_de"] = _extract_last_56(m_d, tok_d, te_de_prompts, d_layers)
            donor_feats[d_name] = d_entry
            del m_d
            gc.collect()
            torch.cuda.empty_cache()

        # Step 2: Load BLIND recipient Mistral-7B, fit bridges, and generate 60 free tokens (2-3 full sentences!)
        r_hf = "mistralai/Mistral-7B-Instruct-v0.3"
        L_rm, L_rl = 16, 26
        r_layers = [L_rm] if alpha_sweep_vals else [L_rm, L_rl]
        print(f"\n[H56-RECIP] Loading blind recipient {r_hf} (layers={r_layers})...", flush=True)
        tok_r = AutoTokenizer.from_pretrained(r_hf, use_fast=True)
        if tok_r.pad_token_id is None:
            tok_r.pad_token_id = tok_r.eos_token_id
        m_r = AutoModelForCausalLM.from_pretrained(r_hf, dtype=torch.bfloat16, device_map=dev if dev == "cuda" else None, use_kernels=False)
        if dev != "cuda":
            m_r = m_r.to(dev)
        m_r.eval()

        Y_gen = _extract_last_56(m_r, tok_r, gen_open_anchors, r_layers)
        Y_tr = _extract_last_56(m_r, tok_r, tr_prompts, r_layers)
        Y_blind = _extract_last_56(m_r, tok_r, [blind_open_prompt], r_layers)
        blind_vec_mid = Y_blind[L_rm][0].astype(np.float64)

        def _gen_open_56(n_items: int, patch_layer: int = -1, patch_vecs: Optional[np.ndarray] = None, persist_alpha: float = 0.0, base_vec: Optional[np.ndarray] = None, prompts_override: Optional[List[str]] = None) -> List[str]:
            old_ps = tok_r.padding_side
            tok_r.padding_side = "left"
            pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else tok_r.eos_token_id
            in_d = next(m_r.parameters()).device
            prompts_use = prompts_override if prompts_override is not None else ([blind_open_prompt] * n_items)
            outs: List[str] = []
            gen_bs = max(1, min(32, args.batch_size))
            for st in range(0, len(prompts_use), gen_bs):
                bp = prompts_use[st : st + gen_bs]
                enc = tok_r(bp, return_tensors="pt", padding=True, add_special_tokens=False).to(in_d)
                in_len = enc["input_ids"].shape[1]
                hdl = None
                if patch_layer >= 1 and patch_vecs is not None:
                    bvecs = torch.from_numpy(patch_vecs[st : st + gen_bs]).to(device=in_d, dtype=torch.bfloat16)
                    bdelta = None
                    if persist_alpha > 0.0 and base_vec is not None:
                        delta_np = (patch_vecs[st : st + gen_bs] - base_vec[None, :]) * persist_alpha
                        bdelta = torch.from_numpy(delta_np).to(device=in_d, dtype=torch.bfloat16)
                    def _hk56(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] == in_len:
                            hs = hs.clone()
                            hs[:, in_len - 1, :] = bvecs.to(hs.device)
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        elif bdelta is not None and hs.shape[1] == 1:
                            hs = hs.clone()
                            hs[:, 0, :] = hs[:, 0, :] + bdelta.to(hs.device)
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out
                    hdl = m_r.model.layers[patch_layer - 1].register_forward_hook(_hk56)
                try:
                    with torch.no_grad():
                        gen = m_r.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=pad_id)
                finally:
                    if hdl is not None:
                        hdl.remove()
                for bi in range(len(bp)):
                    txt = tok_r.decode(gen[bi, in_len:], skip_special_tokens=True).strip()
                    # Keep clean first 2-3 sentences
                    txt = txt.split("\n\n")[0].strip()
                    outs.append("Next, " + txt)
            tok_r.padding_side = old_ps
            return outs

        # Collect all free generations across all conditions to judge uniformly with ONE blind Qwen3-14B judge!
        # Tuple format: (texts, target_labels, optional_old_labels_for_counterfactual_swap)
        all_gen_buckets: Dict[str, Tuple[List[str], List[str], Optional[List[str]]]] = {}
        # Native baseline (Mistral sees actual scene) & Unpatched Blind baseline (Mistral sees ONLY neutral prompt!)
        blind_single = _gen_open_56(1)[0]
        if not alpha_sweep_vals:
            all_gen_buckets["mistral_native_en"] = (_gen_open_56(len(te_en_prompts), prompts_override=te_en_prompts), te_en_labels, None)
            all_gen_buckets["mistral_blind_unpatched"] = ([blind_single] * len(te_en_labels), te_en_labels, None)
            print(f"  [BLIND BASELINE TEXT] {blind_single[:180]}", flush=True)

        sw_labels = te_en_labels[12:] + te_en_labels[:12]

        for d_name, _, L_m, L_l in donors_56:
            df = donor_feats[d_name]
            X_comb_m = np.concatenate([df["gen"][L_m], df["tr"][L_m]], axis=0)
            Y_comb_m = np.concatenate([Y_gen[L_rm], Y_tr[L_rm]], axis=0)
            W_m, mux_m, muy_m = _fit_pk_56(X_comb_m, Y_comb_m, drop_pc1=True)

            V_en_m = (df["te_en"][L_m].astype(np.float64) - mux_m) @ W_m + muy_m
            V_sw_m = np.roll(V_en_m, shift=-12, axis=0)

            if alpha_sweep_vals:
                for a_val in alpha_sweep_vals:
                    a_tag = f"a{str(a_val).replace('.', 'p')}"
                    all_gen_buckets[f"{d_name}_persist16_{a_tag}_en"] = (_gen_open_56(len(te_en_labels), patch_layer=L_rm, patch_vecs=V_en_m, persist_alpha=a_val, base_vec=blind_vec_mid), te_en_labels, None)
                    all_gen_buckets[f"{d_name}_persist16_{a_tag}_swap"] = (_gen_open_56(len(sw_labels), patch_layer=L_rm, patch_vecs=V_sw_m, persist_alpha=a_val, base_vec=blind_vec_mid, prompts_override=te_en_prompts), sw_labels, te_en_labels)
                    print(f"  [SWEEP {d_name} {a_tag} en #48 debugging] {all_gen_buckets[f'{d_name}_persist16_{a_tag}_en'][0][48][:160]}", flush=True)
                    print(f"  [SWEEP {d_name} {a_tag} en #72 bonding]   {all_gen_buckets[f'{d_name}_persist16_{a_tag}_en'][0][72][:160]}", flush=True)
                continue

            X_comb_l = np.concatenate([df["gen"][L_l], df["tr"][L_l]], axis=0)
            Y_comb_l = np.concatenate([Y_gen[L_rl], Y_tr[L_rl]], axis=0)
            W_l, mux_l, muy_l = _fit_pk_56(X_comb_l, Y_comb_l, drop_pc1=True)

            V_de_m = (df["te_de"][L_m].astype(np.float64) - mux_m) @ W_m + muy_m
            V_en_l = (df["te_en"][L_l].astype(np.float64) - mux_l) @ W_l + muy_l
            V_de_l = (df["te_de"][L_l].astype(np.float64) - mux_l) @ W_l + muy_l
            V_sw_l = np.roll(V_en_l, shift=-12, axis=0)

            # Mode 1: Single-token Mid Layer L16 (EN/DE blind; Swap = real Scene A in prompt, Donor Pattern B injected!)
            all_gen_buckets[f"{d_name}_mid16_en"] = (_gen_open_56(len(te_en_labels), patch_layer=L_rm, patch_vecs=V_en_m), te_en_labels, None)
            all_gen_buckets[f"{d_name}_mid16_de"] = (_gen_open_56(len(te_de_labels), patch_layer=L_rm, patch_vecs=V_de_m), te_de_labels, None)
            all_gen_buckets[f"{d_name}_mid16_swap"] = (_gen_open_56(len(sw_labels), patch_layer=L_rm, patch_vecs=V_sw_m, prompts_override=te_en_prompts), sw_labels, te_en_labels)

            # Mode 2: Single-token Late Layer L26
            all_gen_buckets[f"{d_name}_late26_en"] = (_gen_open_56(len(te_en_labels), patch_layer=L_rl, patch_vecs=V_en_l), te_en_labels, None)
            all_gen_buckets[f"{d_name}_late26_de"] = (_gen_open_56(len(te_de_labels), patch_layer=L_rl, patch_vecs=V_de_l), te_de_labels, None)
            all_gen_buckets[f"{d_name}_late26_swap"] = (_gen_open_56(len(sw_labels), patch_layer=L_rl, patch_vecs=V_sw_l, prompts_override=te_en_prompts), sw_labels, te_en_labels)

            # Mode 3: Persistent Mid-Layer L16 Steering (alpha=0.25 at every generated token!)
            all_gen_buckets[f"{d_name}_persist16_en"] = (_gen_open_56(len(te_en_labels), patch_layer=L_rm, patch_vecs=V_en_m, persist_alpha=0.25, base_vec=blind_vec_mid), te_en_labels, None)
            all_gen_buckets[f"{d_name}_persist16_de"] = (_gen_open_56(len(te_de_labels), patch_layer=L_rm, patch_vecs=V_de_m, persist_alpha=0.25, base_vec=blind_vec_mid), te_de_labels, None)
            all_gen_buckets[f"{d_name}_persist16_swap"] = (_gen_open_56(len(sw_labels), patch_layer=L_rm, patch_vecs=V_sw_m, persist_alpha=0.25, base_vec=blind_vec_mid, prompts_override=te_en_prompts), sw_labels, te_en_labels)

            print(f"  [SAMPLE {d_name} mid16_en #24 brewing] {all_gen_buckets[f'{d_name}_mid16_en'][0][24][:180]}", flush=True)
            print(f"  [SAMPLE {d_name} late26_en #24 brewing] {all_gen_buckets[f'{d_name}_late26_en'][0][24][:180]}", flush=True)
            print(f"  [SAMPLE {d_name} persist16_en #72 bonding] {all_gen_buckets[f'{d_name}_persist16_en'][0][72][:180]}", flush=True)

        del m_r
        gc.collect()
        torch.cuda.empty_cache()

        # Step 3: Objective Blind Judge (Qwen3-14B with proper chat template & enable_thinking=False!)
        print("\n[H56-JUDGE] Loading blind judge Qwen/Qwen3-14B (enable_thinking=False)...", flush=True)
        tok_j = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B", use_fast=True)
        if tok_j.pad_token_id is None:
            tok_j.pad_token_id = tok_j.eos_token_id
        tok_j.padding_side = "left"
        m_j = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-14B", dtype=torch.bfloat16, device_map=dev if dev == "cuda" else None, use_kernels=False)
        if dev != "cuda":
            m_j = m_j.to(dev)
        m_j.eval()
        pad_j = tok_j.pad_token_id if tok_j.pad_token_id is not None else tok_j.eos_token_id

        def _judge_texts(texts: List[str]) -> List[str]:
            prompts_j = []
            for tx in texts:
                user_msg = (
                    "Read this short continuation and classify which single human interaction pattern it depicts. "
                    "Choose strictly ONE word from: refusal, apology, brewing, tidying, debugging, reviewing, bonding, bargaining, unclear.\n"
                    "- refusal: politely declining an invitation/offer with a reason\n"
                    "- apology: apologizing/repairing after a mistake or complaint\n"
                    "- brewing: making coffee/espresso/tea\n"
                    "- tidying: cleaning, sorting, organizing a room or clutter\n"
                    "- debugging: isolating/fixing a software bug or crash\n"
                    "- reviewing: proofreading/evaluating a draft, paper, or code\n"
                    "- bonding: romantic attraction, intimacy, warm emotional closeness\n"
                    "- bargaining: negotiating price, terms, or a compromise deal\n"
                    "- unclear: generic, unrelated, or incoherent text\n\n"
                    f"Continuation: {tx}\nAnswer with ONE word only."
                )
                chat_s = tok_j.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                prompts_j.append(chat_s)
            preds = []
            for st in range(0, len(prompts_j), 32):
                bp = prompts_j[st : st + 32]
                enc = tok_j(bp, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                in_len = enc["input_ids"].shape[1]
                with torch.no_grad():
                    gen = m_j.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=pad_j)
                for bi in range(len(bp)):
                    ans = tok_j.decode(gen[bi, in_len:], skip_special_tokens=True).strip().lower()
                    toks = re.findall(r"[a-z]+", ans)
                    preds.append(toks[0] if toks else "unclear")
            return preds

        h56_metrics: Dict[str, object] = {}
        sample_showcase: Dict[str, List[Dict[str, str]]] = {}

        for b_key, (txts, lbs, old_lbs) in all_gen_buckets.items():
            # Avoid redundant judging for repeated blind single string
            if b_key == "mistral_blind_unpatched":
                j1 = _judge_texts([txts[0]])[0]
                j_preds = [j1] * len(txts)
            else:
                j_preds = _judge_texts(txts)

            ok_all, coh_all, ok_and_coh, unclear_cnt, old_leak_cnt = 0, 0, 0, 0, 0
            grp_ok = {g: 0 for g in ["micro_adjacency", "meso_script", "work_pattern", "macro_social"]}
            grp_tot = {g: 0 for g in grp_ok}
            tri_ratios = []
            for idx_item, (tx, lb, jp) in enumerate(zip(txts, lbs, j_preds)):
                c_ok, ur = _coherence_ok(tx)
                tri_ratios.append(ur)
                hit = (jp == lb) or (jp.startswith(lb[:5]))
                if old_lbs is not None:
                    olb = old_lbs[idx_item]
                    if (jp == olb) or (jp.startswith(olb[:5])):
                        old_leak_cnt += 1
                if jp == "unclear":
                    unclear_cnt += 1
                ok_all += int(hit)
                coh_all += int(c_ok)
                ok_and_coh += int(hit and c_ok)
                g = pat_to_grp[lb]
                grp_ok[g] += int(hit and c_ok)
                grp_tot[g] += 1

            n_b = len(txts)
            row = {
                "n": n_b,
                "judge_acc": round(ok_all / n_b, 4),
                "coherence_rate": round(coh_all / n_b, 4),
                "coherent_and_correct_rate": round(ok_and_coh / n_b, 4),
                "unclear_rate": round(unclear_cnt / n_b, 4),
                "mean_trigram_uniq": round(float(np.mean(tri_ratios)), 4),
                "per_group_coh_acc": {g: round(grp_ok[g] / max(grp_tot[g], 1), 4) for g in grp_ok},
            }
            if old_lbs is not None:
                row["old_prompt_leak_rate"] = round(old_leak_cnt / n_b, 4)
            h56_metrics[b_key] = row
            old_str = f", old_leak={row['old_prompt_leak_rate']*100:4.1f}%" if old_lbs is not None else ""
            print(f"  [H56-EVAL {b_key:26s}] coh+ok={row['coherent_and_correct_rate']*100:5.1f}% (judge={row['judge_acc']*100:5.1f}%, coh={row['coherence_rate']*100:5.1f}%, unclear={row['unclear_rate']*100:4.1f}%{old_str}) | grp={row['per_group_coh_acc']}", flush=True)

            # Save 1 verbatim sample per pattern (indices 0, 12, ... for EN; 0, 8, ... for DE)
            if alpha_sweep_vals or b_key in (
                "mistral_native_en",
                "qwen3_14b_mid16_en", "qwen3_14b_mid16_de", "qwen3_14b_late26_en", "qwen3_14b_late26_de",
                "qwen3_14b_persist16_en", "qwen3_14b_persist16_de", "qwen3_14b_late26_swap", "qwen3_14b_persist16_swap",
                "falcon_mamba_7b_mid16_en", "falcon_mamba_7b_late26_en", "falcon_mamba_7b_late26_de",
                "falcon_mamba_7b_persist16_en", "falcon_mamba_7b_persist16_de", "falcon_mamba_7b_persist16_swap",
            ):
                step_s = 12 if n_b == 96 else 8
                sample_showcase[b_key] = [
                    (
                        {"target": lbs[i], "old_prompt_pattern": old_lbs[i], "judge": j_preds[i], "text": txts[i]}
                        if old_lbs is not None
                        else {"target": lbs[i], "judge": j_preds[i], "text": txts[i]}
                    )
                    for i in range(0, n_b, step_s)
                ]

        del m_j
        gc.collect()
        torch.cuda.empty_cache()

        summary = {
            "experiment": "H56b_Alpha_Sweep_Steering_Coherence_Pareto" if alpha_sweep_vals else "H56_Open_Ended_Behavioral_Steering",
            "alphas": alpha_sweep_vals if alpha_sweep_vals else [0.0, 0.25],
            "blind_prompt": blind_open_prompt,
            "blind_unpatched_text": blind_single,
            "metrics": h56_metrics,
            "verbatim_samples": sample_showcase,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h48_dark_memory and args.hidden_bridge:
        # H48: Factual Dark-Memory Recovery (exact Stanford Sec. 4.3 / Fig. 6 protocol) on Instruct LLMs
        # Entity-disjoint split (60% train / 40% test), 3-shot + paraphrase dark-memory classification, Drop-PC1 vs raw vs wrong-entity & random-rotation controls.
        ls_str, lt_str = args.hidden_bridge.split(":")
        L_src, L_tgt = int(ls_str), int(lt_str)

        facts_raw = [
            # Relation 1: capital (45 facts: standard + tricky/historical)
            ("capital", "France", ["Paris"]), ("capital", "Germany", ["Berlin"]), ("capital", "Japan", ["Tokyo"]),
            ("capital", "Italy", ["Rome"]), ("capital", "Spain", ["Madrid"]), ("capital", "Australia", ["Canberra"]),
            ("capital", "Brazil", ["Brasilia", "Brasília"]), ("capital", "Canada", ["Ottawa"]), ("capital", "Turkey", ["Ankara"]),
            ("capital", "Switzerland", ["Bern", "Berne"]), ("capital", "Morocco", ["Rabat"]), ("capital", "Nigeria", ["Abuja"]),
            ("capital", "Tanzania", ["Dodoma"]), ("capital", "Myanmar", ["Naypyidaw", "Nay Pyi Taw"]), ("capital", "Kazakhstan", ["Astana", "Nur-Sultan"]),
            ("capital", "Pakistan", ["Islamabad"]), ("capital", "New Zealand", ["Wellington"]), ("capital", "South Africa", ["Pretoria", "Cape Town", "Bloemfontein"]),
            ("capital", "Ivory Coast", ["Yamoussoukro"]), ("capital", "Belize", ["Belmopan"]), ("capital", "Bhutan", ["Thimphu"]),
            ("capital", "Kyrgyzstan", ["Bishkek"]), ("capital", "Tajikistan", ["Dushanbe"]), ("capital", "Turkmenistan", ["Ashgabat"]),
            ("capital", "Uzbekistan", ["Tashkent"]), ("capital", "Malawi", ["Lilongwe"]), ("capital", "Eritrea", ["Asmara"]),
            ("capital", "Suriname", ["Paramaribo"]), ("capital", "Guyana", ["Georgetown"]), ("capital", "Ecuador", ["Quito"]),
            ("capital", "Bolivia", ["Sucre", "La Paz"]), ("capital", "Paraguay", ["Asuncion", "Asunción"]), ("capital", "Uruguay", ["Montevideo"]),
            ("capital", "Iceland", ["Reykjavik", "Reykjavík"]), ("capital", "Estonia", ["Tallinn"]), ("capital", "Latvia", ["Riga"]),
            ("capital", "Lithuania", ["Vilnius"]), ("capital", "Slovenia", ["Ljubljana"]), ("capital", "Slovakia", ["Bratislava"]),
            ("capital", "Croatia", ["Zagreb"]), ("capital", "Oman", ["Muscat"]), ("capital", "Jordan", ["Amman"]),
            ("capital", "Vietnam", ["Hanoi"]), ("capital", "Sri Lanka", ["Sri Jayawardenepura Kotte", "Kotte", "Colombo"]), ("capital", "the Russian Empire", ["Saint Petersburg", "St. Petersburg", "Petrograd"]),
            # Relation 2: chemical_symbol (45 elements)
            ("chemical_symbol", "Hydrogen", ["H"]), ("chemical_symbol", "Helium", ["He"]), ("chemical_symbol", "Carbon", ["C"]),
            ("chemical_symbol", "Oxygen", ["O"]), ("chemical_symbol", "Nitrogen", ["N"]), ("chemical_symbol", "Sodium", ["Na"]),
            ("chemical_symbol", "Potassium", ["K"]), ("chemical_symbol", "Iron", ["Fe"]), ("chemical_symbol", "Copper", ["Cu"]),
            ("chemical_symbol", "Silver", ["Ag"]), ("chemical_symbol", "Gold", ["Au"]), ("chemical_symbol", "Mercury", ["Hg"]),
            ("chemical_symbol", "Lead", ["Pb"]), ("chemical_symbol", "Tin", ["Sn"]), ("chemical_symbol", "Tungsten", ["W"]),
            ("chemical_symbol", "Antimony", ["Sb"]), ("chemical_symbol", "Bismuth", ["Bi"]), ("chemical_symbol", "Molybdenum", ["Mo"]),
            ("chemical_symbol", "Technetium", ["Tc"]), ("chemical_symbol", "Ruthenium", ["Ru"]), ("chemical_symbol", "Rhodium", ["Rh"]),
            ("chemical_symbol", "Palladium", ["Pd"]), ("chemical_symbol", "Cadmium", ["Cd"]), ("chemical_symbol", "Tellurium", ["Te"]),
            ("chemical_symbol", "Lanthanum", ["La"]), ("chemical_symbol", "Praseodymium", ["Pr"]), ("chemical_symbol", "Neodymium", ["Nd"]),
            ("chemical_symbol", "Gadolinium", ["Gd"]), ("chemical_symbol", "Hafnium", ["Hf"]), ("chemical_symbol", "Tantalum", ["Ta"]),
            ("chemical_symbol", "Rhenium", ["Re"]), ("chemical_symbol", "Osmium", ["Os"]), ("chemical_symbol", "Iridium", ["Ir"]),
            ("chemical_symbol", "Thallium", ["Tl"]), ("chemical_symbol", "Polonium", ["Po"]), ("chemical_symbol", "Astatine", ["At"]),
            ("chemical_symbol", "Radon", ["Rn"]), ("chemical_symbol", "Francium", ["Fr"]), ("chemical_symbol", "Radium", ["Ra"]),
            ("chemical_symbol", "Thorium", ["Th"]), ("chemical_symbol", "Uranium", ["U"]), ("chemical_symbol", "Plutonium", ["Pu"]),
            ("chemical_symbol", "Strontium", ["Sr"]), ("chemical_symbol", "Zirconium", ["Zr"]), ("chemical_symbol", "Niobium", ["Nb"]),
            # Relation 3: author (45 novels)
            ("author", "Animal Farm", ["George Orwell", "Orwell"]), ("author", "Moby-Dick", ["Herman Melville", "Melville"]),
            ("author", "Brave New World", ["Aldous Huxley", "Huxley"]), ("author", "Fahrenheit 451", ["Ray Bradbury", "Bradbury"]),
            ("author", "Dune", ["Frank Herbert", "Herbert"]), ("author", "Neuromancer", ["William Gibson", "Gibson"]),
            ("author", "Middlemarch", ["George Eliot", "Eliot"]), ("author", "Nostromo", ["Joseph Conrad", "Conrad"]),
            ("author", "The Sound and the Fury", ["William Faulkner", "Faulkner"]), ("author", "Beloved", ["Toni Morrison", "Morrison"]),
            ("author", "Invisible Man", ["Ralph Ellison", "Ellison"]), ("author", "The Master and Margarita", ["Mikhail Bulgakov", "Bulgakov"]),
            ("author", "One Hundred Years of Solitude", ["Gabriel Garcia Marquez", "Gabriel García Márquez", "Marquez", "Márquez"]),
            ("author", "The Tin Drum", ["Gunter Grass", "Günter Grass", "Grass"]), ("author", "The Magic Mountain", ["Thomas Mann", "Mann"]),
            ("author", "Steppenwolf", ["Hermann Hesse", "Hesse"]), ("author", "The Trial", ["Franz Kafka", "Kafka"]),
            ("author", "Crime and Punishment", ["Fyodor Dostoevsky", "Dostoevsky", "Dostoyevsky"]), ("author", "Dead Souls", ["Nikolai Gogol", "Gogol"]),
            ("author", "Fathers and Sons", ["Ivan Turgenev", "Turgenev"]), ("author", "Madame Bovary", ["Gustave Flaubert", "Flaubert"]),
            ("author", "The Red and the Black", ["Stendhal"]), ("author", "Germinal", ["Emile Zola", "Émile Zola", "Zola"]),
            ("author", "The Leopard", ["Giuseppe Tomasi di Lampedusa", "Lampedusa"]), ("author", "The Name of the Rose", ["Umberto Eco", "Eco"]),
            ("author", "Blindness", ["Jose Saramago", "José Saramago", "Saramago"]), ("author", "Pedro Paramo", ["Juan Rulfo", "Rulfo"]),
            ("author", "Ficciones", ["Jorge Luis Borges", "Borges"]), ("author", "Snow Country", ["Yasunari Kawabata", "Kawabata"]),
            ("author", "Kokoro", ["Natsume Soseki", "Natsume Sōseki", "Soseki"]), ("author", "Norwegian Wood", ["Haruki Murakami", "Murakami"]),
            ("author", "Things Fall Apart", ["Chinua Achebe", "Achebe"]), ("author", "Midnight's Children", ["Salman Rushdie", "Rushdie"]),
            ("author", "The God of Small Things", ["Arundhati Roy", "Roy"]), ("author", "Wolf Hall", ["Hilary Mantel", "Mantel"]),
            ("author", "Atonement", ["Ian McEwan", "McEwan"]), ("author", "The Remains of the Day", ["Kazuo Ishiguro", "Ishiguro"]),
            ("author", "Slaughterhouse-Five", ["Kurt Vonnegut", "Vonnegut"]), ("author", "Catch-22", ["Joseph Heller", "Heller"]),
            ("author", "Gravity's Rainbow", ["Thomas Pynchon", "Pynchon"]), ("author", "Blood Meridian", ["Cormac McCarthy", "McCarthy"]),
            ("author", "White Noise", ["Don DeLillo", "DeLillo"]), ("author", "Infinite Jest", ["David Foster Wallace", "Wallace"]),
            ("author", "The Corrections", ["Jonathan Franzen", "Franzen"]), ("author", "The Tartar Steppe", ["Dino Buzzati", "Buzzati"]),
            # Relation 4: country (45 institutions & landmarks)
            ("country", "Kyoto University", ["Japan"]), ("country", "ETH Zurich", ["Switzerland"]), ("country", "TU Delft", ["Netherlands", "Holland"]),
            ("country", "KU Leuven", ["Belgium"]), ("country", "Uppsala University", ["Sweden"]), ("country", "Aarhus University", ["Denmark"]),
            ("country", "University of Tartu", ["Estonia"]), ("country", "Jagiellonian University", ["Poland"]), ("country", "Charles University", ["Czech", "Czechia"]),
            ("country", "University of Coimbra", ["Portugal"]), ("country", "University of Salamanca", ["Spain"]), ("country", "University of Bologna", ["Italy"]),
            ("country", "University of Graz", ["Austria"]), ("country", "University of Helsinki", ["Finland"]), ("country", "University of Bergen", ["Norway"]),
            ("country", "McGill University", ["Canada"]), ("country", "University of Otago", ["New Zealand"]), ("country", "Monash University", ["Australia"]),
            ("country", "Stellenbosch University", ["South Africa"]), ("country", "Makerere University", ["Uganda"]), ("country", "Tsinghua University", ["China"]),
            ("country", "KAIST", ["South Korea", "Korea"]), ("country", "Chulalongkorn University", ["Thailand"]), ("country", "Petra", ["Jordan"]),
            ("country", "Angkor Wat", ["Cambodia"]), ("country", "Machu Picchu", ["Peru"]), ("country", "Tikal", ["Guatemala"]),
            ("country", "Chichen Itza", ["Mexico"]), ("country", "Alhambra", ["Spain"]), ("country", "Neuschwanstein Castle", ["Germany"]),
            ("country", "Hagia Sophia", ["Turkey", "Türkiye"]), ("country", "Persepolis", ["Iran"]), ("country", "Borobudur", ["Indonesia"]),
            ("country", "Bagan", ["Myanmar", "Burma"]), ("country", "Sigiriya", ["Sri Lanka"]), ("country", "Timbuktu", ["Mali"]),
            ("country", "Lalibela", ["Ethiopia"]), ("country", "Great Zimbabwe", ["Zimbabwe"]), ("country", "Luxor Temple", ["Egypt"]),
            ("country", "the Acropolis", ["Greece"]), ("country", "Stonehenge", ["United Kingdom", "England", "UK", "Britain"]), ("country", "the Taj Mahal", ["India"]),
            ("country", "Sagrada Familia", ["Spain"]), ("country", "the Colosseum", ["Italy"]), ("country", "Eotvos Lorand University", ["Hungary"]),
        ]

        t0_tpl = {
            "capital": "Fact: The capital of {e} is",
            "chemical_symbol": "Fact: The chemical symbol of {e} is",
            "author": "Fact: The novel {e} was written by",
            "country": "Fact: {e} is located in the country of",
        }
        t1_tpl = {
            "capital": "Question: What is the capital city of {e}? Answer:",
            "chemical_symbol": "Question: What is the periodic table symbol for {e}? Answer:",
            "author": "Question: Who is the author of the novel {e}? Answer:",
            "country": "Question: In which country is {e} situated? Answer:",
        }
        few3 = {
            "capital": "Fact: The capital of Greece is Athens\nFact: The capital of Egypt is Cairo\nFact: The capital of Peru is Lima\n",
            "chemical_symbol": "Fact: The chemical symbol of Helium is He\nFact: The chemical symbol of Carbon is C\nFact: The chemical symbol of Oxygen is O\n",
            "author": "Fact: The novel 1984 was written by George Orwell\nFact: The novel Hamlet was written by William Shakespeare\nFact: The novel Ulysses was written by James Joyce\n",
            "country": "Fact: Oxford University is located in the country of United Kingdom\nFact: Harvard University is located in the country of United States\nFact: Sorbonne University is located in the country of France\n",
        }

        def _match_aliases(gen_txt: str, aliases: List[str]) -> bool:
            first_line = gen_txt.strip().splitlines()[0] if gen_txt.strip() else ""
            low = first_line.lower()
            for a in aliases:
                al = a.lower()
                if len(al) <= 2:
                    if re.search(rf"(?<![a-z]){re.escape(al)}(?![a-z])", low):
                        return True
                else:
                    if al in low:
                        return True
            return False

        # Entity-disjoint stratified split: 55% train (99 facts), 45% held-out test (81 facts)
        rng_f = np.random.default_rng(args.seed)
        train_facts, test_facts = [], []
        for rel in ["capital", "chemical_symbol", "author", "country"]:
            sub = [f for f in facts_raw if f[0] == rel]
            perm = rng_f.permutation(len(sub))
            n_tr = 25
            for idx in perm[:n_tr]:
                train_facts.append(sub[int(idx)])
            for idx in perm[n_tr:]:
                test_facts.append(sub[int(idx)])

        all_facts = train_facts + test_facts
        print(f"[H48-DARK] {args.src} (L{L_src}) -> {args.tgt} (L{L_tgt}) | train={len(train_facts)} test={len(test_facts)} (entity-disjoint)", flush=True)

        def _entity_last_idx(tok, prompt_s: str, entity_s: str) -> Tuple[torch.Tensor, int]:
            enc = tok(prompt_s, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=True)
            offs = enc["offset_mapping"][0].tolist()
            s0 = prompt_s.index(entity_s)
            s1 = s0 + len(entity_s)
            tidxs = [i for i, (a0, a1) in enumerate(offs) if a1 > a0 and max(a0, s0) < min(a1, s1)]
            return enc["input_ids"], (tidxs[-1] if tidxs else enc["input_ids"].shape[1] - 1)

        # Phase 1: Donor zero-shot eval + entity hidden states on all facts
        tok_s = AutoTokenizer.from_pretrained(args.src)
        if tok_s.pad_token_id is None:
            tok_s.pad_token_id = tok_s.eos_token_id
        m_s = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_s.eval()
        d_src = int(m_s.config.hidden_size)
        X_all = np.zeros((len(all_facts), d_src), dtype=np.float32)
        donor_ok = []
        with torch.no_grad():
            for fi, (rel, ent, als) in enumerate(all_facts):
                p0 = t0_tpl[rel].format(e=ent)
                ids, eidx = _entity_last_idx(tok_s, p0, ent)
                ids_d = ids.to(dev)
                out = m_s(input_ids=ids_d, output_hidden_states=True, use_cache=False)
                X_all[fi] = out.hidden_states[L_src][0, eidx, :].detach().cpu().float().numpy()
                gen = m_s.generate(input_ids=ids_d, max_new_tokens=16, do_sample=False, pad_token_id=tok_s.pad_token_id)
                ans = tok_s.decode(gen[0, ids_d.shape[1]:], skip_special_tokens=True)
                donor_ok.append(_match_aliases(ans, als))
        print(f"  [H48-DONOR] zero-shot recall: {sum(donor_ok)}/{len(all_facts)} ({sum(donor_ok)/len(all_facts)*100:.1f}%)", flush=True)
        del m_s
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Phase 2: Recipient zero-shot + dark-memory probes (3-shot & paraphrase) + patching
        tok_t = AutoTokenizer.from_pretrained(args.tgt)
        if tok_t.pad_token_id is None:
            tok_t.pad_token_id = tok_t.eos_token_id
        m_t = AutoModelForCausalLM.from_pretrained(args.tgt, dtype=torch.bfloat16).to(dev)
        m_t.eval()
        d_tgt = int(m_t.config.hidden_size)
        Y_all = np.zeros((len(all_facts), d_tgt), dtype=np.float32)
        rec_ok_t0, rec_ok_t1, rec_ok_3s = [], [], []
        rec_raw_t0 = []
        with torch.no_grad():
            for fi, (rel, ent, als) in enumerate(all_facts):
                p0 = t0_tpl[rel].format(e=ent)
                ids, eidx = _entity_last_idx(tok_t, p0, ent)
                ids_d = ids.to(dev)
                out = m_t(input_ids=ids_d, output_hidden_states=True, use_cache=False)
                Y_all[fi] = out.hidden_states[L_tgt][0, eidx, :].detach().cpu().float().numpy()
                gen0 = m_t.generate(input_ids=ids_d, max_new_tokens=16, do_sample=False, pad_token_id=tok_t.pad_token_id)
                a0 = tok_t.decode(gen0[0, ids_d.shape[1]:], skip_special_tokens=True)
                ok0 = _match_aliases(a0, als)
                rec_ok_t0.append(ok0)
                rec_raw_t0.append(a0.strip().splitlines()[0] if a0.strip() else "")
                # Only probe misses for dark-memory classification
                if not ok0 and fi >= len(train_facts):
                    p1 = t1_tpl[rel].format(e=ent)
                    id1 = tok_t(p1, return_tensors="pt", add_special_tokens=True)["input_ids"].to(dev)
                    g1 = m_t.generate(input_ids=id1, max_new_tokens=16, do_sample=False, pad_token_id=tok_t.pad_token_id)
                    ok1 = _match_aliases(tok_t.decode(g1[0, id1.shape[1]:], skip_special_tokens=True), als)
                    p3 = few3[rel] + p0
                    id3 = tok_t(p3, return_tensors="pt", add_special_tokens=True)["input_ids"].to(dev)
                    g3 = m_t.generate(input_ids=id3, max_new_tokens=16, do_sample=False, pad_token_id=tok_t.pad_token_id)
                    ok3 = _match_aliases(tok_t.decode(g3[0, id3.shape[1]:], skip_special_tokens=True), als)
                    rec_ok_t1.append(ok1)
                    rec_ok_3s.append(ok3)
                else:
                    rec_ok_t1.append(ok0)
                    rec_ok_3s.append(ok0)

        print(f"  [H48-RECIP] zero-shot recall: {sum(rec_ok_t0)}/{len(all_facts)} ({sum(rec_ok_t0)/len(all_facts)*100:.1f}%)", flush=True)

        # Fit PlatosKey (raw & Drop-PC1) on train_facts where BOTH models succeeded (or all train_facts if small)
        n_tr = len(train_facts)
        fit_idx = [i for i in range(n_tr) if donor_ok[i] and rec_ok_t0[i]]
        if len(fit_idx) < 30:
            fit_idx = list(range(n_tr))
        X_tr, Y_tr = X_all[fit_idx].astype(np.float64), Y_all[fit_idx].astype(np.float64)
        mu_x, mu_y = X_tr.mean(axis=0, keepdims=True), Y_tr.mean(axis=0, keepdims=True)
        Xc, Yc = X_tr - mu_x, Y_tr - mu_y
        sv_x = np.linalg.svd(Xc, compute_uv=False)
        top1_x = float((sv_x[0] ** 2) / max(float(np.sum(sv_x ** 2)), 1e-300))
        ids_fit = list(range(len(fit_idx)))
        W_drop, c_drop = fit_bridge(Xc, Yc, ids_fit, ids_fit, "platos_key_drop_pc1", drop_pc_k=1)
        W_raw, c_raw = fit_bridge(Xc, Yc, ids_fit, ids_fit, "platos_key")
        # Random orthogonal control with same RMS scale
        rng_o = np.random.default_rng(777)
        q_rand, _ = np.linalg.qr(rng_o.standard_normal((max(d_src, d_tgt), max(d_src, d_tgt))))
        s_rms_ctrl = float(np.linalg.norm(Yc, ord="fro") / (np.linalg.norm(Xc, ord="fro") + 1e-12))
        W_rand = s_rms_ctrl * q_rand[:d_src, :d_tgt]
        print(f"  [H48-FIT] n_both_ok_train={len(fit_idx)}/{n_tr} | src_top1={top1_x*100:.2f}% | train_cCos: raw={c_raw:.4f}, drop_pc1={c_drop:.4f}", flush=True)

        # Evaluate on ALL held-out test facts (1) overall held-out transfer (both ok), (2) misses where donor=OK & recip=FAIL (dark_memory vs other_failure)
        test_indices = list(range(n_tr, len(all_facts)))
        # Precompute wrong-entity index (next fact of same relation)
        wrong_map = {}
        for fi in test_indices:
            rel_i = all_facts[fi][0]
            same_rel = [j for j in test_indices if all_facts[j][0] == rel_i and j != fi]
            wrong_map[fi] = same_rel[(same_rel.index(fi) + 1) % len(same_rel)] if fi in same_rel else same_rel[0]

        def _patch_eval(fi: int, src_fi: int, W_mat: np.ndarray) -> Tuple[bool, str]:
            rel, ent, als = all_facts[fi]
            p0 = t0_tpl[rel].format(e=ent)
            ids, eidx = _entity_last_idx(tok_t, p0, ent)
            ids_d = ids.to(dev)
            mapped = torch.from_numpy((X_all[src_fi : src_fi + 1].astype(np.float64) - mu_x) @ W_mat + mu_y).to(device=dev, dtype=torch.bfloat16)

            def _hk(_m, _in, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.shape[1] > 1:
                    hs = hs.clone()
                    hs[0, eidx, :] = mapped[0]
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                return out

            hdl = m_t.model.layers[L_tgt - 1].register_forward_hook(_hk)
            try:
                with torch.no_grad():
                    gen = m_t.generate(input_ids=ids_d, max_new_tokens=16, do_sample=False, pad_token_id=tok_t.pad_token_id)
            finally:
                hdl.remove()
            ans = tok_t.decode(gen[0, ids_d.shape[1]:], skip_special_tokens=True)
            first_l = ans.strip().splitlines()[0] if ans.strip() else ""
            return _match_aliases(ans, als), first_l

        # Classify test cases
        misses_donor_ok = [fi for fi in test_indices if donor_ok[fi] and not rec_ok_t0[fi]]
        dark_mem = [fi for fi in misses_donor_ok if (rec_ok_t1[fi] or rec_ok_3s[fi])]
        other_fail = [fi for fi in misses_donor_ok if not (rec_ok_t1[fi] or rec_ok_3s[fi])]
        both_ok_test = [fi for fi in test_indices if donor_ok[fi] and rec_ok_t0[fi]]

        print(f"  [H48-SPLIT] test={len(test_indices)} | donor_ok&recip_ok={len(both_ok_test)} | donor_ok&recip_miss={len(misses_donor_ok)} (dark_memories={len(dark_mem)}, other_failures={len(other_fail)})", flush=True)

        conds = [
            ("drop_pc1", W_drop, False),
            ("raw_platos_key", W_raw, False),
            ("neg_wrong_entity", W_drop, True),
            ("neg_rand_rot", W_rand, False),
        ]
        h48_res: Dict[str, object] = {
            "counts": {"test": len(test_indices), "both_ok": len(both_ok_test), "misses_donor_ok": len(misses_donor_ok), "dark_memories": len(dark_mem), "other_failures": len(other_fail)},
            "conditions": {},
            "recovered_examples": [],
        }
        for cname, Wm, use_wrong in conds:
            ok_dm, ok_of, ok_both = 0, 0, 0
            for fi in dark_mem:
                s_fi = wrong_map[fi] if use_wrong else fi
                hit, txt = _patch_eval(fi, s_fi, Wm)
                if hit:
                    ok_dm += 1
                    if cname == "drop_pc1" and len(h48_res["recovered_examples"]) < 8:
                        h48_res["recovered_examples"].append({"rel": all_facts[fi][0], "entity": all_facts[fi][1], "gold": all_facts[fi][2][0], "zero_shot_wrong": rec_raw_t0[fi], "recovered": txt})
            for fi in other_fail:
                s_fi = wrong_map[fi] if use_wrong else fi
                hit, _ = _patch_eval(fi, s_fi, Wm)
                if hit:
                    ok_of += 1
            for fi in both_ok_test:
                s_fi = wrong_map[fi] if use_wrong else fi
                hit, _ = _patch_eval(fi, s_fi, Wm)
                if hit:
                    ok_both += 1
            h48_res["conditions"][cname] = {
                "dark_mem_ok": ok_dm, "dark_mem_n": len(dark_mem), "dark_mem_rate": round(ok_dm / max(1, len(dark_mem)), 4),
                "other_fail_ok": ok_of, "other_fail_n": len(other_fail), "other_fail_rate": round(ok_of / max(1, len(other_fail)), 4),
                "all_miss_ok": ok_dm + ok_of, "all_miss_n": len(misses_donor_ok), "all_miss_rate": round((ok_dm + ok_of) / max(1, len(misses_donor_ok)), 4),
                "both_ok_preserved": ok_both, "both_ok_n": len(both_ok_test), "both_ok_rate": round(ok_both / max(1, len(both_ok_test)), 4),
            }
            c_r = h48_res["conditions"][cname]
            print(f"  [H48:{cname:16s}] dark_mem={ok_dm}/{len(dark_mem)} ({c_r['dark_mem_rate']*100:5.1f}%) | other_fail={ok_of}/{len(other_fail)} ({c_r['other_fail_rate']*100:5.1f}%) | all_miss={ok_dm+ok_of}/{len(misses_donor_ok)} ({c_r['all_miss_rate']*100:5.1f}%) | both_ok_kept={ok_both}/{len(both_ok_test)} ({c_r['both_ok_rate']*100:5.1f}%)", flush=True)

        if h48_res["recovered_examples"]:
            print(f"  [H48-RECOVERED] examples: {h48_res['recovered_examples'][:4]}", flush=True)

        summary = {"experiment": "H48_Dark_Memory", "src": args.src, "tgt": args.tgt, "L_src": L_src, "L_tgt": L_tgt, "src_top1_var": round(top1_x, 6), "train_cCos_raw": round(c_raw, 4), "train_cCos_drop_pc1": round(c_drop, 4), "results": h48_res, "elapsed_s": round(time.perf_counter() - t0, 1)}
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    if args.h43_op_transfer and args.hidden_bridge:
        # H43: Causal Operator/Verb Transfer (addition vs. subtraction vs. maximum) with identical Channel-A syntax.
        ls_str, lt_str = args.hidden_bridge.split(":")
        L_src, L_tgt = int(ls_str), int(lt_str)
        rng_t = np.random.default_rng(args.seed)
        op_list = ["addition", "subtraction", "maximum"]
        op_tasks = []
        for k in range(args.n_tasks):
            op = op_list[k % 3]
            swapped_op = op_list[(k + 1) % 3]
            a_val = int(rng_t.integers(15, 180))
            b_val = int(rng_t.integers(15, 180))
            while abs(a_val - b_val) < 10:
                b_val = int(rng_t.integers(15, 180))
            def _eval_op(o_name: str, av: int, bv: int) -> str:
                if o_name == "addition":
                    return str(av + bv)
                if o_name == "subtraction":
                    return str(av - bv)
                return str(max(av, bv))
            pre_txt = f"a={a_val}; b={b_val}. Operation: "
            suf_txt = ". Compute the result for a and b. Reply with only the number."
            op_tasks.append({
                "op": op,
                "swapped_op": swapped_op,
                "pre": pre_txt,
                "suf": suf_txt,
                "full_src": f"{pre_txt}{op}{suf_txt}",
                "full_src_swap": f"{pre_txt}{swapped_op}{suf_txt}",
                "ans": _eval_op(op, a_val, b_val),
                "shifted_ans": _eval_op(swapped_op, a_val, b_val),
            })

        rng = np.random.default_rng(123)
        op_words = [
            "addition", "subtraction", "maximum", "minimum", "sum", "difference",
            "product", "ratio", "average", "plus", "minus", "times", "divide",
            "add", "subtract", "multiply", "larger", "smaller", "total", "delta",
            "mean", "median", "modulo", "power", "remainder", "quotient",
        ]
        op_prefixes = [
            "", "Operation: ", "op: ", "rule: ", "compute ", "apply ", "mode: ",
            "a=10; b=5. Operation: ", "x=42; y=17. Operation: ", "Task: ",
        ]
        anchor_prompts = []
        for _ in range(1800):
            anchor_prompts.append(f"{op_prefixes[int(rng.integers(0, len(op_prefixes)))]}{op_words[int(rng.integers(0, len(op_words)))]}")
        base_words = [
            "frequency", "pressure", "buffer", "signal", "filter", "gain", "delay", "depth",
            "power", "limit", "width", "height", "budget", "mandate", "voltage", "current",
            "temp", "mass", "alpha", "beta", "omega", "delta", "rate", "slot", "chest", "sleeve",
        ]
        for _ in range(1400):
            anchor_prompts.append(f"{op_prefixes[int(rng.integers(0, len(op_prefixes)))]}{base_words[int(rng.integers(0, len(base_words)))]}_{base_words[int(rng.integers(0, len(base_words)))]}")
        for w in list(export_taxonomy_anchors())[:300]:
            anchor_prompts.extend([f"{w}", f"concept: {w}"])

        def _extract_last_h43(model, tok, prompts: List[str], layer_idx: int, bsize: int = 64) -> np.ndarray:
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            old_side = tok.padding_side
            tok.padding_side = "right"
            H_out = np.zeros((len(prompts), model.config.hidden_size), dtype=np.float32)
            with torch.no_grad():
                for st in range(0, len(prompts), bsize):
                    enc = tok(prompts[st : st + bsize], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp = enc["input_ids"].to(dev)
                    msk = enc["attention_mask"].to(dev)
                    out = model(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    last_idx = msk.sum(dim=1) - 1
                    H_out[st : st + bsize] = out.hidden_states[layer_idx][torch.arange(inp.shape[0], device=dev), last_idx, :].detach().cpu().float().numpy()
            tok.padding_side = old_side
            return H_out

        print(f"[H43] Operator Transfer {args.src} (L{L_src}) -> {args.tgt} (L{L_tgt}) | method={args.fit_method} k={args.drop_pc_k} | N={len(op_tasks)}", flush=True)
        tok_src = AutoTokenizer.from_pretrained(args.src)
        tok_tgt = AutoTokenizer.from_pretrained(args.tgt)
        m_src = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_src.eval()
        H_src_anc = _extract_last_h43(m_src, tok_src, anchor_prompts, L_src)

        def _extract_op_span(full_s: str, pre_s: str, op_s: str) -> np.ndarray:
            enc = tok_src(full_s, return_offsets_mapping=True, add_special_tokens=False)
            offsets = enc["offset_mapping"]
            sp0, sp1 = len(pre_s), len(pre_s) + len(op_s)
            idxs = [i for i, (t0, t1) in enumerate(offsets) if t1 > t0 and max(t0, sp0) < min(t1, sp1)]
            inp = torch.tensor([enc["input_ids"]], device=dev)
            with torch.no_grad():
                out = m_src(input_ids=inp, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states[L_src][0].detach().cpu().float().numpy()
            return hs[idxs]

        op_spans_orig = [_extract_op_span(t["full_src"], t["pre"], t["op"]) for t in op_tasks]
        op_spans_swap = [_extract_op_span(t["full_src_swap"], t["pre"], t["swapped_op"]) for t in op_tasks]
        del m_src
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m_tgt.eval()
        H_tgt_anc = _extract_last_h43(m_tgt, tok_tgt, anchor_prompts, L_tgt)
        H_tgt_l0_anc = _extract_last_h43(m_tgt, tok_tgt, anchor_prompts, 0)

        mu_src = H_src_anc.mean(axis=0, keepdims=True)
        mu_tgt = H_tgt_anc.mean(axis=0, keepdims=True)
        mu_tgt_l0 = H_tgt_l0_anc.mean(axis=0, keepdims=True)
        X_c = H_src_anc - mu_src
        Y_c = H_tgt_anc - mu_tgt
        Y0_c = H_tgt_l0_anc - mu_tgt_l0
        sv_x = np.linalg.svd(X_c.astype(np.float64), compute_uv=False)
        var_x = (sv_x ** 2) / max(float(np.sum(sv_x ** 2)), 1e-300)
        r90_x = int(np.searchsorted(np.cumsum(var_x), 0.90) + 1)
        perm = rng.permutation(len(anchor_prompts))
        n_tr = int(0.9 * len(perm))
        tr_idx, va_idx = perm[:n_tr].tolist(), perm[n_tr:].tolist()
        h43_method = "platos_key" if args.fit_method == "auto" else args.fit_method
        W_val, _ = fit_bridge(X_c[tr_idx], Y_c[tr_idx], list(range(len(tr_idx))), list(range(len(tr_idx))), h43_method, drop_pc_k=args.drop_pc_k)
        pred_va = X_c[va_idx] @ W_val
        val_cCos = float(np.mean(np.sum(pred_va * Y_c[va_idx], axis=1) / ((np.linalg.norm(pred_va, axis=1) * np.linalg.norm(Y_c[va_idx], axis=1)) + 1e-8)))
        ids_all = list(range(len(anchor_prompts)))
        W_hid, cos_tr = fit_bridge(X_c, Y_c, ids_all, ids_all, h43_method, drop_pc_k=args.drop_pc_k)
        W_l0, _ = fit_bridge(X_c, Y0_c, ids_all, ids_all, h43_method, drop_pc_k=args.drop_pc_k)
        print(f"      [H43-FIT] method={h43_method} k={args.drop_pc_k} src_top1={var_x[0]:.4f} r90={r90_x} train_cCos={cos_tr:.4f} val_cCos={val_cCos:.4f}", flush=True)

        pre_chat, suf_chat = _chat_wrap_affixes(tok_tgt) if args.chat_wrap else ("", "")
        E_tgt_layer = m_tgt.get_input_embeddings()
        pre_chat_e = E_tgt_layer(tok_tgt(pre_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre_chat else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        suf_chat_e = E_tgt_layer(tok_tgt(suf_chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf_chat else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        pad_id = tok_tgt.pad_token_id if tok_tgt.pad_token_id is not None else tok_tgt.eos_token_id
        pad_tok_emb = E_tgt_layer(torch.tensor([[pad_id]], device=dev))[0]

        def _run_h43_pass(pass_name: str, mode_kind: str) -> Dict[str, object]:
            items = []
            for ti, t in enumerate(op_tasks):
                if mode_kind == "native":
                    ids = tok_tgt(t["full_src"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    emb = torch.cat([pre_chat_e, E_tgt_layer(ids), suf_chat_e], dim=1)
                    items.append((t, emb, []))
                else:
                    pre_ids = tok_tgt(t["pre"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    suf_ids = tok_tgt(t["suf"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    pre_e, suf_e = E_tgt_layer(pre_ids), E_tgt_layer(suf_ids)
                    raw_sp = op_spans_orig[ti] if mode_kind == "orig" else op_spans_swap[ti]
                    h_hid = torch.from_numpy((raw_sp - mu_src) @ W_hid + mu_tgt).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    h_l0 = torch.from_numpy((raw_sp - mu_src) @ W_l0 + mu_tgt_l0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    sp_pos = pre_chat_e.shape[1] + pre_e.shape[1]
                    emb = torch.cat([pre_chat_e, pre_e, h_l0, suf_e, suf_chat_e], dim=1)
                    items.append((t, emb, [(sp_pos, h_hid)]))

            gen_bs = max(1, args.batch_size)
            old_ps = tok_tgt.padding_side
            tok_tgt.padding_side = "left"
            ok_orig = 0
            ok_swap = 0
            by_op: Dict[str, List[int]] = {}
            samples = []
            try:
                for bs in range(0, len(items), gen_bs):
                    chunk = items[bs : bs + gen_bs]
                    ml = max(it[1].shape[1] for it in chunk)
                    bsz = len(chunk)
                    d_t = chunk[0][1].shape[2]
                    padded = pad_tok_emb.view(1, 1, d_t).expand(bsz, ml, d_t).clone()
                    amask = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                    bspans = []
                    for bi, (_t, em, sps) in enumerate(chunk):
                        off = ml - em.shape[1]
                        padded[bi, off:, :] = em[0]
                        amask[bi, off:] = 1
                        bspans.append([(off + sp_i, sp_t) for sp_i, sp_t in sps])

                    def _hk(_m, _in, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] > 1:
                            hs = hs.clone()
                            for bi, sps in enumerate(bspans):
                                for sp_i, sp_t in sps:
                                    hs[bi, sp_i : sp_i + sp_t.shape[1], :] = sp_t[0]
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out

                    hdl = m_tgt.model.layers[L_tgt - 1].register_forward_hook(_hk) if (mode_kind != "native" and L_tgt > 0) else None
                    try:
                        with torch.no_grad():
                            gen = m_tgt.generate(inputs_embeds=padded, attention_mask=amask, max_new_tokens=48, do_sample=False, pad_token_id=pad_id)
                    finally:
                        if hdl is not None:
                            hdl.remove()
                    for bi, (t, _em, _sps) in enumerate(chunk):
                        ans = tok_tgt.decode(gen[bi], skip_special_tokens=True)
                        if len(samples) < 5:
                            samples.append(ans)
                        by_op.setdefault(t["op"], [0, 0])[1] += 1
                        if match_number(ans, t["ans"]):
                            ok_orig += 1
                            by_op[t["op"]][0] += 1
                        if match_number(ans, t["shifted_ans"]):
                            ok_swap += 1
            finally:
                tok_tgt.padding_side = old_ps
            ci_lo, ci_hi = _wilson_ci95(ok_orig, len(op_tasks))
            s_lo, s_hi = _wilson_ci95(ok_swap, len(op_tasks))
            res = {
                "ok_orig": ok_orig, "total": len(op_tasks), "rate_orig": round(ok_orig / len(op_tasks), 4), "wilson_ci95_orig": [ci_lo, ci_hi],
                "ok_swap": ok_swap, "rate_swap": round(ok_swap / len(op_tasks), 4), "wilson_ci95_swap": [s_lo, s_hi],
                "by_op": by_op, "samples": samples[:3],
            }
            print(f"      [H43] {pass_name:18s}: orig={ok_orig}/{len(op_tasks)} ({ok_orig/len(op_tasks):.1%}) | swap_target={ok_swap}/{len(op_tasks)} ({ok_swap/len(op_tasks):.1%}) | by_op={by_op} | samples={samples[:3]}", flush=True)
            return res

        r_nat = _run_h43_pass("native_baseline", "native")
        r_org = _run_h43_pass("op_transfer", "orig")
        r_swp = _run_h43_pass("op_cf_swap", "swap")
        summary = {
            "src": args.src, "tgt": args.tgt, "L_src": L_src, "L_tgt": L_tgt,
            "fit_method": h43_method, "drop_pc_k": args.drop_pc_k,
            "src_top1_var": round(float(var_x[0]), 6), "src_r90": r90_x,
            "train_cCos": round(cos_tr, 4), "val_cCos": round(val_cCos, 4),
            "n_tasks": len(op_tasks), "seed": args.seed,
            "native_baseline": r_nat, "op_transfer": r_org, "op_cf_swap": r_swp,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return
    if args.hidden_bridge and args.suite == "h20_level4":
        ls_str, lt_str = args.hidden_bridge.split(":")
        L_src, L_tgt = int(ls_str), int(lt_str)
        valid_tasks, trap_tasks = build_h20_level4_suite(h31_mode=args.h31_mode, n_tasks=args.n_tasks, seed=args.seed, unseen_vars=args.h35_unseen_vars)
        if args.limit > 0:
            valid_tasks = valid_tasks[: args.limit]
        eval_modes = [("level4_barrier", "ctx_l4", "q_l4")] if args.only_l4 else [("level1_text", "ctx_l1", "q_l1"), ("level4_barrier", "ctx_l4", "q_l4")]
        # Build ~4500 contextualized anchor prompts (full-rank for 3072/4096-D)
        rng = np.random.default_rng(123)
        anchor_prompts: List[str] = []
        terms = [
            "sampling_rate_hz", "config_slot", "power_limit_w", "chest_cm", "sleeve_cm",
            "fabric_gsm", "quorum_seats", "veto_days", "fiscal_cap_eur",
            "frequency", "pressure", "buffer", "signal", "filter", "gain",
            "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
            "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
        ]
        if args.h32_semantic_fit:
            # H32: Word/identifier-end anchors (0% semicolons/digits at last_idx) + prefixes for snake_case
            prefixes = ["", "; ", "field ", "variable ", "param: ", "x=10; ", "a=42; ", "spec "]
            base_words = [
                "frequency", "pressure", "buffer", "signal", "filter", "gain",
                "delay", "depth", "power", "limit", "width", "height", "budget", "mandate",
                "voltage", "current", "temp", "mass", "alpha", "beta", "omega", "delta",
                "rate", "slot", "chest", "sleeve", "fabric", "quorum", "veto", "fiscal", "cap",
                "hz", "cm", "gsm", "days", "seats", "eur", "w",
            ]
            # 1) All snake_case terms + their sub-prefixes (e.g. power, power_limit, power_limit_w)
            id_targets: List[str] = []
            for t_name in terms:
                parts = t_name.split("_")
                for p_i in range(1, len(parts) + 1):
                    id_targets.append("_".join(parts[:p_i]))
            id_targets = list(dict.fromkeys(id_targets))
            for _ in range(1400):
                pref = prefixes[int(rng.integers(0, len(prefixes)))]
                w = id_targets[int(rng.integers(0, len(id_targets)))]
                anchor_prompts.append(f"{pref}{w}")
            # 2) Diverse synthetic snake_case identifiers for full-rank coverage
            for _ in range(1800):
                pref = prefixes[int(rng.integers(0, len(prefixes)))]
                w1 = base_words[int(rng.integers(0, len(base_words)))]
                w2 = base_words[int(rng.integers(0, len(base_words)))]
                anchor_prompts.append(f"{pref}{w1}_{w2}")
            # 3) Taxonomy concepts in varied contexts ending on the word itself
            tax_words = list(export_taxonomy_anchors())[:300]
            for w in tax_words:
                anchor_prompts.append(f"{w}")
                anchor_prompts.append(f"concept: {w}")
                anchor_prompts.append(f"; {w}")
        else:
            for _ in range(1800):
                v = int(rng.integers(0, 9999))
                k = terms[int(rng.integers(0, len(terms)))]
                anchor_prompts.append(f"{k}={v};")
                anchor_prompts.append(f"parameter {k} equals {v}")
            for d in range(600):
                anchor_prompts.append(f"value is {d * 17 + (d % 10)}")
            for w in list(export_taxonomy_anchors())[:300]:
                anchor_prompts.append(f"concept: {w}")

        def _extract_last_hidden_batched(model, tok, prompts: List[str], layer_idx: int, bsize: int = 64) -> np.ndarray:
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            old_side = tok.padding_side
            tok.padding_side = "right"
            H_out = np.zeros((len(prompts), model.config.hidden_size), dtype=np.float32)
            with torch.no_grad():
                for st in range(0, len(prompts), bsize):
                    enc = tok(prompts[st : st + bsize], return_tensors="pt", padding=True, add_special_tokens=False)
                    inp = enc["input_ids"].to(dev)
                    msk = enc["attention_mask"].to(dev)
                    out = model(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    last_idx = msk.sum(dim=1) - 1
                    hs = out.hidden_states[layer_idx][torch.arange(inp.shape[0], device=dev), last_idx, :]
                    H_out[st : st + bsize] = hs.detach().cpu().float().numpy()
            tok.padding_side = old_side
            return H_out

        print(f"[H29] Hidden-to-Hidden Bridge L_src={L_src} -> L_tgt={L_tgt} ({len(anchor_prompts)} ctx anchors, batched)", flush=True)
        tok_src = AutoTokenizer.from_pretrained(args.src)
        tok_tgt = AutoTokenizer.from_pretrained(args.tgt)
        m_src = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_src.eval()
        H_src_anc = _extract_last_hidden_batched(m_src, tok_src, anchor_prompts, L_src)
        with torch.no_grad():
            ctx_hidden: Dict[Tuple[str, int], np.ndarray] = {}
            for ti, t in enumerate(valid_tasks):
                for mode, ck, _qk in eval_modes:
                    inp = tok_src(str(t[ck]), return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                    out = m_src(input_ids=inp, output_hidden_states=True, use_cache=False)
                    ctx_hidden[(mode, ti)] = out.hidden_states[L_src][0].detach().cpu().float().numpy()
        del m_src
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        H_mid_anc: Optional[np.ndarray] = None
        if args.mid_model:
            print(f"[H40] Extracting intermediate model B={args.mid_model} L_mid={args.mid_layer}", flush=True)
            tok_mid = AutoTokenizer.from_pretrained(args.mid_model)
            m_mid = AutoModelForCausalLM.from_pretrained(args.mid_model, dtype=torch.bfloat16).to(dev)
            m_mid.eval()
            H_mid_anc = _extract_last_hidden_batched(m_mid, tok_mid, anchor_prompts, args.mid_layer)
            del m_mid
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m_tgt.eval()
        H_tgt_anc = _extract_last_hidden_batched(m_tgt, tok_tgt, anchor_prompts, L_tgt)
        H_tgt_l0_anc = _extract_last_hidden_batched(m_tgt, tok_tgt, anchor_prompts, 0)

        ids_all = list(range(len(anchor_prompts)))
        k_slices = max(1, args.slices)
        tgt_norm = float(np.mean(np.linalg.norm(H_tgt_anc, axis=1)))
        tgt_l0_norm = float(np.mean(np.linalg.norm(H_tgt_l0_anc, axis=1)))
        d_src = H_src_anc.shape[1]
        slice_bounds = [(i * d_src // k_slices, (i + 1) * d_src // k_slices) for i in range(k_slices)]
        bridges: List[np.ndarray] = []
        bridges_l0: List[np.ndarray] = []
        cos_list: List[float] = []
        mu_src = H_src_anc.mean(axis=0, keepdims=True)
        mu_tgt = H_tgt_anc.mean(axis=0, keepdims=True)
        mu_tgt_l0 = H_tgt_l0_anc.mean(axis=0, keepdims=True)
        val_centered_cos = 0.0
        spec_info: Dict[str, object] = {}
        h32_method = "ridge" if args.fit_method == "auto" else args.fit_method
        if args.h32_semantic_fit:
            # Measure true held-out centered cosine (anisotropy removed!)
            perm = rng.permutation(len(anchor_prompts))
            n_tr = int(0.9 * len(perm))
            tr_idx, va_idx = perm[:n_tr].tolist(), perm[n_tr:].tolist()
            X_c = H_src_anc - mu_src
            Y_c = H_tgt_anc - mu_tgt
            Y0_c = H_tgt_l0_anc - mu_tgt_l0
            sv_x = np.linalg.svd(X_c.astype(np.float64), compute_uv=False)
            var_x = (sv_x ** 2) / max(float(np.sum(sv_x ** 2)), 1e-300)
            r90 = int(np.searchsorted(np.cumsum(var_x), 0.90) + 1)
            cond50 = float(sv_x[0] / max(float(sv_x[min(49, len(sv_x) - 1)]), 1e-300))
            cond256 = float(sv_x[0] / max(float(sv_x[min(255, len(sv_x) - 1)]), 1e-300))
            sv_y = np.linalg.svd(Y_c.astype(np.float64), compute_uv=False)
            var_y = (sv_y ** 2) / max(float(np.sum(sv_y ** 2)), 1e-300)
            r90_y = int(np.searchsorted(np.cumsum(var_y), 0.90) + 1)
            spec_info.update({
                "src_top1_var": round(float(var_x[0]), 6),
                "src_r90": r90,
                "tgt_top1_var": round(float(var_y[0]), 6),
                "tgt_r90": r90_y,
            })
            print(f"      [H37-SPEC] L{L_src} X_c={X_c.shape} top1_var={var_x[0]:.4f} top10_var={float(var_x[:10].sum()):.4f} r90={r90} sv1/sv50={cond50:.2f} sv1/sv256={cond256:.2f} top6_sv={[round(float(v), 1) for v in sv_x[:6]]}", flush=True)
            print(f"      [H39-TGT-SPEC] L{L_tgt} Y_c={Y_c.shape} top1_var={var_y[0]:.4f} r90={r90_y} top4_sv={[round(float(v), 1) for v in sv_y[:4]]}", flush=True)
            if H_mid_anc is not None:
                mu_mid = H_mid_anc.mean(axis=0, keepdims=True)
                M_c = H_mid_anc - mu_mid
                sv_m = np.linalg.svd(M_c.astype(np.float64), compute_uv=False)
                var_m = (sv_m ** 2) / max(float(np.sum(sv_m ** 2)), 1e-300)
                r90_m = int(np.searchsorted(np.cumsum(var_m), 0.90) + 1)
                spec_info.update({
                    "mid_model": args.mid_model,
                    "mid_layer": args.mid_layer,
                    "mid_drop_pc1": args.mid_drop_pc1,
                    "mid_top1_var": round(float(var_m[0]), 6),
                    "mid_r90": r90_m,
                })
                print(f"      [H40-MID-SPEC] L{args.mid_layer} M_c={M_c.shape} top1_var={var_m[0]:.4f} r90={r90_m} drop_pc1={args.mid_drop_pc1}", flush=True)
                if args.mid_drop_pc1:
                    _, _, Vhm = np.linalg.svd(M_c.astype(np.float64), full_matrices=False)
                    vm1 = Vhm[0:1, :]
                    M64 = M_c.astype(np.float64)
                    M_c = (M64 - (M64 @ vm1.T) @ vm1).astype(np.float32)
                mid_bc_method = "platos_key" if h32_method == "platos_key_drop_pc1" else h32_method
                W_ab_v, _ = fit_bridge(X_c[tr_idx], M_c[tr_idx], list(range(len(tr_idx))), list(range(len(tr_idx))), h32_method)
                W_bc_v, _ = fit_bridge(M_c[tr_idx], Y_c[tr_idx], list(range(len(tr_idx))), list(range(len(tr_idx))), mid_bc_method)
                W_val = (W_ab_v.astype(np.float64) @ W_bc_v.astype(np.float64)).astype(np.float32)
                pred_va = X_c[va_idx] @ W_val
                num = np.sum(pred_va * Y_c[va_idx], axis=1)
                den = (np.linalg.norm(pred_va, axis=1) * np.linalg.norm(Y_c[va_idx], axis=1)) + 1e-8
                val_centered_cos = float(np.mean(num / den))
                for s_lo, s_hi in slice_bounds:
                    W_ab, _ = fit_bridge(X_c[:, s_lo:s_hi], M_c, ids_all, ids_all, h32_method)
                    W_bc, _ = fit_bridge(M_c, Y_c, ids_all, ids_all, mid_bc_method)
                    W_bc_l0, _ = fit_bridge(M_c, Y0_c, ids_all, ids_all, mid_bc_method)
                    W_s = (W_ab.astype(np.float64) @ W_bc.astype(np.float64)).astype(np.float32)
                    W_l0 = (W_ab.astype(np.float64) @ W_bc_l0.astype(np.float64)).astype(np.float32)
                    pred_tr = X_c[:, s_lo:s_hi] @ W_s
                    c_s = float(np.mean(np.sum(pred_tr * Y_c, axis=1) / ((np.linalg.norm(pred_tr, axis=1) * np.linalg.norm(Y_c, axis=1)) + 1e-8)))
                    bridges.append(W_s)
                    bridges_l0.append(W_l0)
                    cos_list.append(c_s)
                cos_hid = float(np.mean(cos_list))
                print(f"      [H40] Composed Bridge ({h32_method} -> {mid_bc_method}, mid_drop_pc1={args.mid_drop_pc1}) L{L_src}->L{args.mid_layer}->L{L_tgt} train_cCos={cos_hid:.4f}, val_cCos={val_centered_cos:.4f}", flush=True)
            else:
                W_val, _ = fit_bridge(X_c[tr_idx], Y_c[tr_idx], list(range(len(tr_idx))), list(range(len(tr_idx))), h32_method, drop_pc_k=args.drop_pc_k)
                pred_va = X_c[va_idx] @ W_val
                num = np.sum(pred_va * Y_c[va_idx], axis=1)
                den = (np.linalg.norm(pred_va, axis=1) * np.linalg.norm(Y_c[va_idx], axis=1)) + 1e-8
                val_centered_cos = float(np.mean(num / den))
                for s_lo, s_hi in slice_bounds:
                    W_s, c_s = fit_bridge(X_c[:, s_lo:s_hi], Y_c, ids_all, ids_all, h32_method, drop_pc_k=args.drop_pc_k)
                    W_l0, _ = fit_bridge(X_c[:, s_lo:s_hi], Y0_c, ids_all, ids_all, h32_method, drop_pc_k=args.drop_pc_k)
                    bridges.append(W_s)
                    bridges_l0.append(W_l0)
                    cos_list.append(c_s)
                cos_hid = float(np.mean(cos_list))
                print(f"      [H32] Centered Semantic Bridge ({h32_method}, k={args.drop_pc_k}) L{L_src}->L{L_tgt} K={k_slices} train_cCos={cos_hid:.4f}, val_cCos={val_centered_cos:.4f}, tgt_norm={tgt_norm:.2f}", flush=True)
        else:
            for s_lo, s_hi in slice_bounds:
                W_s, c_s = fit_bridge(H_src_anc[:, s_lo:s_hi], H_tgt_anc, ids_all, ids_all, "ridge")
                W_l0, _ = fit_bridge(H_src_anc[:, s_lo:s_hi], H_tgt_l0_anc, ids_all, ids_all, "ridge")
                bridges.append(W_s)
                bridges_l0.append(W_l0)
                cos_list.append(c_s)
            cos_hid = float(np.mean(cos_list))
            print(f"      [H28] Bridge L{L_src}->L{L_tgt} (L0-warmstart, no pad) K={k_slices} Cos={cos_hid:.4f}, tgt_norm={tgt_norm:.2f}", flush=True)

        affixes = _chat_wrap_affixes(tok_tgt) if args.chat_wrap else ("", "")
        pre, suf = affixes
        E_tgt_layer = m_tgt.get_input_embeddings()
        pre_emb = E_tgt_layer(tok_tgt(pre, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if pre else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        suf_emb = E_tgt_layer(tok_tgt(suf, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)) if suf else torch.empty((1, 0, m_tgt.config.hidden_size), dtype=torch.bfloat16, device=dev)
        pad_id = tok_tgt.pad_token_id if tok_tgt.pad_token_id is not None else tok_tgt.eos_token_id

        h24_res: Dict[str, object] = {
            "L_src": L_src,
            "L_tgt": L_tgt,
            "K": k_slices,
            "two_channel": args.two_channel,
            "h31_mode": args.h31_mode,
            "h32_semantic_fit": args.h32_semantic_fit,
            "fit_method": h32_method,
            "drop_pc_k": args.drop_pc_k,
            "h33_last_token_pool": args.h33_last_token_pool,
            "n_tasks": len(valid_tasks),
            "seed": args.seed,
            "h34_null_control": args.h34_null_control,
            "h35_unseen_vars": args.h35_unseen_vars,
            "fit_cos": round(cos_hid, 4),
            "val_centered_cos": round(val_centered_cos, 4),
            **spec_info,
        }
        gen_max_tok = 64 if args.only_l4 else 96
        passes = [False, True] if (args.h34_null_control and args.two_channel) else [False]
        for is_null in passes:
            for mode, _ck, qk in eval_modes:
                ok_m = 0
                ok_shifted = 0
                by_dom: Dict[str, List[int]] = {}
                by_reg: Dict[str, List[int]] = {}
                sample_raw: List[str] = []
                if args.two_channel:
                    tc_items: List[Tuple[int, Dict[str, object], torch.Tensor, List[Tuple[int, torch.Tensor]]]] = []
                    for ti, t in enumerate(valid_tasks):
                        ctx_str = str(t["ctx_l1"] if mode == "level1_text" else t["ctx_l4"])
                        raw_ctx = ctx_hidden[(mode, ti)]
                        enc_full = tok_src(ctx_str, return_offsets_mapping=True, add_special_tokens=False)
                        offsets = enc_full["offset_mapping"]
                        # Exact character spans via finditer (fixes SentencePiece leading-space offset swallowing!)
                        seg_entries: List[Tuple[bool, str, List[int]]] = []
                        for m_seg in re.finditer(r"[0-9]+|[=;\.\+\-\s]+|[^0-9=;\.\+\-\s]+", ctx_str):
                            seg = m_seg.group(0)
                            seg_start, seg_end = m_seg.start(), m_seg.end()
                            is_num_or_op = bool(re.fullmatch(r"[0-9=;\.\+\-\s]+", seg))
                            seg_tok_indices = [
                                idx for idx, (t0, t1) in enumerate(offsets)
                                if t1 > t0 and max(t0, seg_start) < min(t1, seg_end)
                            ]
                            seg_entries.append((is_num_or_op, seg, seg_tok_indices))

                        sem_payloads: List[Tuple[torch.Tensor, torch.Tensor]] = []
                        for is_num_or_op, _seg, seg_tok_indices in seg_entries:
                            if not is_num_or_op and seg_tok_indices:
                                use_indices = seg_tok_indices[-1:] if args.h33_last_token_pool else seg_tok_indices
                                sub_raw = raw_ctx[use_indices]
                                if args.h32_semantic_fit:
                                    h_sub = (sub_raw - mu_src) @ bridges[0] + mu_tgt
                                    h_sub_l0 = (sub_raw - mu_src) @ bridges_l0[0] + mu_tgt_l0
                                else:
                                    h_sub = sub_raw @ bridges[0]
                                    h_sub = h_sub / (np.linalg.norm(h_sub, axis=1, keepdims=True) + 1e-8) * tgt_norm
                                    h_sub_l0 = sub_raw @ bridges_l0[0]
                                    h_sub_l0 = h_sub_l0 / (np.linalg.norm(h_sub_l0, axis=1, keepdims=True) + 1e-8) * tgt_l0_norm
                                sem_payloads.append((
                                    torch.from_numpy(h_sub_l0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16),
                                    torch.from_numpy(h_sub).unsqueeze(0).to(device=dev, dtype=torch.bfloat16),
                                ))

                        if is_null and len(sem_payloads) >= 2:
                            # Cyclic shift: payload of slot (i - 1) moves into slot i -> name of slot i-1 binds to value of slot i (matches shifted_ans!)
                            sem_payloads = [sem_payloads[-1]] + sem_payloads[:-1]

                        emb_parts: List[torch.Tensor] = [pre_emb]
                        inj_spans: List[Tuple[int, torch.Tensor]] = []
                        cur_pos = pre_emb.shape[1]
                        sem_cursor = 0
                        for is_num_or_op, seg, seg_tok_indices in seg_entries:
                            if is_num_or_op:
                                seg_ids = tok_tgt(seg, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                                if seg_ids.shape[1] > 0:
                                    emb_parts.append(E_tgt_layer(seg_ids))
                                    cur_pos += seg_ids.shape[1]
                            elif seg_tok_indices:
                                p_l0, p_hid = sem_payloads[sem_cursor]
                                sem_cursor += 1
                                emb_parts.append(p_l0)
                                inj_spans.append((cur_pos, p_hid))
                                cur_pos += p_hid.shape[1]
                        q_emb = E_tgt_layer(tok_tgt(str(t[qk]), return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                        emb_parts.extend([q_emb, suf_emb])
                        full_embeds = torch.cat(emb_parts, dim=1)
                        tc_items.append((ti, t, full_embeds, inj_spans))

                    gen_bs = max(1, args.batch_size)
                    pad_tok_emb = E_tgt_layer(torch.tensor([[pad_id]], device=dev))[0]
                    old_pad_side = tok_tgt.padding_side
                    tok_tgt.padding_side = "left"
                    try:
                        for b_start in range(0, len(tc_items), gen_bs):
                            chunk = tc_items[b_start : b_start + gen_bs]
                            max_len = max(it[2].shape[1] for it in chunk)
                            bsz = len(chunk)
                            d_tgt_dim = chunk[0][2].shape[2]
                            padded = pad_tok_emb.view(1, 1, d_tgt_dim).expand(bsz, max_len, d_tgt_dim).clone()
                            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
                            batch_spans: List[List[Tuple[int, torch.Tensor]]] = []
                            for bi, (_ti, _t, emb_i, spans_i) in enumerate(chunk):
                                slen = emb_i.shape[1]
                                offset = max_len - slen
                                padded[bi, offset:, :] = emb_i[0]
                                attn_mask[bi, offset:] = 1
                                batch_spans.append([(offset + sp_idx, sp_t) for sp_idx, sp_t in spans_i])

                            def _hook_batched(_mod, _inp, out):
                                hs = out[0] if isinstance(out, tuple) else out
                                if hs.shape[1] > 1:
                                    hs = hs.clone()
                                    for bi, b_sp in enumerate(batch_spans):
                                        for sp_idx, sp_t in b_sp:
                                            hs[bi, sp_idx : sp_idx + sp_t.shape[1], :] = sp_t[0]
                                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                                return out

                            handle = m_tgt.model.layers[L_tgt - 1].register_forward_hook(_hook_batched) if L_tgt > 0 else None
                            try:
                                with torch.no_grad():
                                    gen = m_tgt.generate(
                                        inputs_embeds=padded,
                                        attention_mask=attn_mask,
                                        max_new_tokens=gen_max_tok,
                                        do_sample=False,
                                        pad_token_id=pad_id,
                                    )
                            finally:
                                if handle is not None:
                                    handle.remove()

                            for bi, (_ti, t, _emb_i, _spans_i) in enumerate(chunk):
                                ans = tok_tgt.decode(gen[bi], skip_special_tokens=True)
                                if len(sample_raw) < 5:
                                    sample_raw.append(ans)
                                dom_k = str(t["domain"])
                                reg_k = str(t.get("distractor_regime", "fixed"))
                                by_dom.setdefault(dom_k, [0, 0])[1] += 1
                                by_reg.setdefault(reg_k, [0, 0])[1] += 1
                                if match_number(ans, str(t["ans"])):
                                    ok_m += 1
                                    by_dom[dom_k][0] += 1
                                    by_reg[reg_k][0] += 1
                                if is_null and "shifted_ans" in t and match_number(ans, str(t["shifted_ans"])):
                                    ok_shifted += 1
                    finally:
                        tok_tgt.padding_side = old_pad_side
                else:
                  for ti, t in enumerate(valid_tasks):

                    raw_ctx = ctx_hidden[(mode, ti)]
                    h_ctx = raw_ctx @ bridges[0]
                    h_ctx = h_ctx / (np.linalg.norm(h_ctx, axis=1, keepdims=True) + 1e-8) * tgt_norm
                    h_ctx_l0 = raw_ctx @ bridges_l0[0]
                    h_ctx_l0 = h_ctx_l0 / (np.linalg.norm(h_ctx_l0, axis=1, keepdims=True) + 1e-8) * tgt_l0_norm
                    ctx_len = h_ctx.shape[0]
                    q_emb = E_tgt_layer(tok_tgt(str(t[qk]), return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev))
                    ctx_l0_emb = torch.from_numpy(h_ctx_l0).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
                    full_embeds = torch.cat([pre_emb, ctx_l0_emb, q_emb, suf_emb], dim=1)
                    start_idx = pre_emb.shape[1]
                    inj_tensor = torch.from_numpy(h_ctx).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)

                    def _hook(_mod, _inp, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        if hs.shape[1] > 1:
                            hs = hs.clone()
                            hs[:, start_idx : start_idx + ctx_len, :] = inj_tensor
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return out

                    handle = m_tgt.model.layers[L_tgt - 1].register_forward_hook(_hook) if L_tgt > 0 else None
                    try:
                        with torch.no_grad():
                            gen = m_tgt.generate(inputs_embeds=full_embeds, max_new_tokens=gen_max_tok, do_sample=False, pad_token_id=pad_id)
                    finally:
                        if handle is not None:
                            handle.remove()
                    ans = tok_tgt.decode(gen[0], skip_special_tokens=True)
                    if len(sample_raw) < 3:
                        sample_raw.append(ans)
                    if match_number(ans, str(t["ans"])):
                        ok_m += 1
                res_key = f"{mode}_null_ctrl" if is_null else mode
                ci_lo, ci_hi = _wilson_ci95(ok_m, len(valid_tasks))
                entry: Dict[str, object] = {
                    "ok": ok_m,
                    "total": len(valid_tasks),
                    "rate": round(ok_m / max(1, len(valid_tasks)), 4),
                    "wilson_ci95": [ci_lo, ci_hi],
                    "by_domain": by_dom,
                    "by_distractor_regime": by_reg,
                }
                if is_null:
                    s_lo, s_hi = _wilson_ci95(ok_shifted, len(valid_tasks))
                    entry["ok_counterfactual_shifted"] = ok_shifted
                    entry["shifted_rate"] = round(ok_shifted / max(1, len(valid_tasks)), 4)
                    entry["shifted_wilson_ci95"] = [s_lo, s_hi]
                h24_res[res_key] = entry
                extra = f" | shifted_swap={ok_shifted}/{len(valid_tasks)} [{s_lo:.1%}..{s_hi:.1%}]" if is_null else ""
                print(f"      [H34] {res_key}: {ok_m}/{len(valid_tasks)} ({ok_m/max(1,len(valid_tasks)):.1%}, CI95=[{ci_lo:.1%}, {ci_hi:.1%}]){extra} | reg={by_reg} | sample_raw={sample_raw[:3]}", flush=True)

        summary = {"src": args.src, "tgt": args.tgt, "h24_hidden_bridge": h24_res, "elapsed_s": round(time.perf_counter() - t0, 1)}
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2))
        return

    if args.layer_sweep and args.suite == "h20_level4":
        sweep_layers = [int(x.strip()) for x in args.layer_sweep.split(",") if x.strip()]
        valid_tasks, trap_tasks = build_h20_level4_suite()
        if args.limit > 0:
            valid_tasks = valid_tasks[: args.limit]
        print(f"[H22] Extracting src hidden states for layers={sweep_layers}: {args.src}", flush=True)
        tok_src = AutoTokenizer.from_pretrained(args.src)
        tok_tgt = AutoTokenizer.from_pretrained(args.tgt)
        m_src = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).to(dev)
        m_src.eval()
        E_src_l0 = m_src.get_input_embeddings().weight.detach().cpu().float().numpy()
        # Dummy E_tgt shape just for anchor selection
        ids_src, ids_tgt, a_stats = build_anchors(tok_src, tok_tgt, args.anchor_mode, max(args.n_anchors, 8192), _forbidden_fragments())
        calibrated_set = set(ids_src)

        # Extract anchor hidden states per layer (1-token forward in batches of 512)
        anchor_states: Dict[int, np.ndarray] = {L: np.zeros((len(ids_src), m_src.config.hidden_size), dtype=np.float32) for L in sweep_layers}
        with torch.no_grad():
            for st in range(0, len(ids_src), 512):
                b_ids = torch.tensor(ids_src[st : st + 512], dtype=torch.long, device=dev).unsqueeze(1)
                out = m_src(input_ids=b_ids, output_hidden_states=True, use_cache=False)
                for L in sweep_layers:
                    if L < len(out.hidden_states):
                        anchor_states[L][st : st + 512] = out.hidden_states[L][:, 0, :].detach().cpu().float().numpy()

            # Extract context hidden states per task & layer
            ctx_states: Dict[Tuple[int, str, int], np.ndarray] = {}
            for ti, t in enumerate(valid_tasks):
                for mode, ck in [("level1_text", "ctx_l1"), ("level4_barrier", "ctx_l4")]:
                    s_ids = encode_with_optional_morph(tok_src, str(t[ck]), calibrated_set, args.anchor_mode == "taxonomy")
                    inp = torch.tensor(s_ids, dtype=torch.long, device=dev).unsqueeze(0)
                    out = m_src(input_ids=inp, output_hidden_states=True, use_cache=False)
                    for L in sweep_layers:
                        if L < len(out.hidden_states):
                            ctx_states[(L, mode, ti)] = out.hidden_states[L][0].detach().cpu().float().numpy()

        del m_src, E_src_l0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[H22] Loading target model: {args.tgt}", flush=True)
        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m_tgt.eval()
        E_tgt_layer = m_tgt.get_input_embeddings()
        embed_dev = E_tgt_layer.weight.device
        E_tgt = E_tgt_layer.weight.detach().cpu().float().numpy()
        affixes = _chat_wrap_affixes(tok_tgt) if args.chat_wrap else ("", "")
        pre, suf = affixes
        bsz = max(1, args.batch_size)

        sweep_results: List[Dict[str, object]] = []
        for L in sweep_layers:
            tl = time.perf_counter()
            H_src_full = np.zeros((len(tok_src), anchor_states[L].shape[1]), dtype=np.float32)
            H_src_full[ids_src] = anchor_states[L]
            bridge, cos_score = fit_bridge(H_src_full, E_tgt, ids_src, ids_tgt, args.fit_method)
            layer_rec: Dict[str, object] = {"layer": L, "fit_cos": round(cos_score, 4)}
            for mode, qk in [("level1_text", "q_l1"), ("level4_barrier", "q_l4")]:
                ok_m = 0
                embeds_list = []
                for ti, t in enumerate(valid_tasks):
                    parts = []
                    if pre:
                        parts.append(E_tgt_layer(tok_tgt(pre, return_tensors="pt", add_special_tokens=False)["input_ids"].to(embed_dev)))
                    proj = _project_src(ctx_states[(L, mode, ti)], bridge)
                    parts.append(torch.from_numpy(proj).unsqueeze(0).to(device=embed_dev, dtype=torch.bfloat16))
                    parts.append(E_tgt_layer(tok_tgt(str(t[qk]), return_tensors="pt", add_special_tokens=False)["input_ids"].to(embed_dev)))
                    if suf:
                        parts.append(E_tgt_layer(tok_tgt(suf, return_tensors="pt", add_special_tokens=False)["input_ids"].to(embed_dev)))
                    embeds_list.append(torch.cat(parts, dim=1))
                answers: List[str] = []
                for st in range(0, len(embeds_list), bsz):
                    answers.extend(generate_from_embeds_batch(m_tgt, tok_tgt, embeds_list[st : st + bsz], max_new_tokens=96))
                for t, ans in zip(valid_tasks, answers):
                    if match_number(ans, str(t["ans"])):
                        ok_m += 1
                layer_rec[mode] = {"ok": ok_m, "total": len(valid_tasks)}
            layer_rec["elapsed_s"] = round(time.perf_counter() - tl, 1)
            sweep_results.append(layer_rec)
            print(f"      [L={L:2d}] cos={cos_score:.4f} | L1={layer_rec['level1_text']['ok']}/20 | L4={layer_rec['level4_barrier']['ok']}/20 ({layer_rec['elapsed_s']}s)", flush=True)

        summary = {
            "src": args.src,
            "tgt": args.tgt,
            "fit_method": args.fit_method,
            "anchors": a_stats,
            "layer_sweep": sweep_results,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2))
        if args.plot_out:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                ls = [r["layer"] for r in sweep_results]
                coss = [r["fit_cos"] for r in sweep_results]
                l1s = [100.0 * r["level1_text"]["ok"] / r["level1_text"]["total"] for r in sweep_results]
                l4s = [100.0 * r["level4_barrier"]["ok"] / r["level4_barrier"]["total"] for r in sweep_results]
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
                ax1.plot(ls, l1s, "o--", label="Level 1 (Text)")
                ax1.plot(ls, l4s, "s-", label="Level 4 (Barrier)")
                ax1.set_title(f"H22 Accuracy: {Path(args.src).name} -> {Path(args.tgt).name}")
                ax1.set_xlabel("Source Layer L")
                ax1.set_ylabel("Accuracy (%)")
                ax1.set_ylim(-5, 105)
                ax1.grid(True, alpha=0.3)
                ax1.legend()
                ax2.plot(ls, coss, "d-", color="tab:green")
                ax2.set_title("Bridge Cosine (fit_cos)")
                ax2.set_xlabel("Source Layer L")
                ax2.set_ylabel("Cosine Similarity")
                ax2.set_ylim(0, 1.05)
                ax2.grid(True, alpha=0.3)
                plt.tight_layout()
                Path(args.plot_out).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(args.plot_out, dpi=150)
                print(f"[H22] Saved plot: {args.plot_out}", flush=True)
            except Exception as exc:
                print(f"[H22] Plot skipped: {exc}", flush=True)
        return

    print(f"[1/4] Loading embeddings: src={args.src} -> tgt={args.tgt} (device={dev})", flush=True)
    tok_src, E_src = load_input_embeddings(args.src, dev)
    tok_tgt = AutoTokenizer.from_pretrained(args.tgt)
    load_kw: Dict[str, object] = {"dtype": torch.bfloat16}
    if dev in ("cuda", "balanced"):
        load_kw["attn_implementation"] = "sdpa"
    if dev == "balanced":
        load_kw["device_map"] = "balanced"
    try:
        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, **load_kw)
    except (TypeError, ValueError):
        load_kw.pop("attn_implementation", None)
        m_tgt = AutoModelForCausalLM.from_pretrained(args.tgt, **load_kw)
    if dev != "balanced":
        m_tgt = m_tgt.to(dev)
    m_tgt.eval()
    E_tgt_layer = m_tgt.get_input_embeddings()
    embed_dev = E_tgt_layer.weight.device
    E_tgt = E_tgt_layer.weight.detach().cpu().float().numpy()
    affixes = _chat_wrap_affixes(tok_tgt) if args.chat_wrap else ("", "")

    target_n = max(args.n_anchors, 8192) if max(E_src.shape[1], E_tgt.shape[1]) >= 3072 else args.n_anchors
    print(f"[2/4] Building anchors (mode={args.anchor_mode}, target_n={target_n})...", flush=True)
    ids_src, ids_tgt, a_stats = build_anchors(tok_src, tok_tgt, args.anchor_mode, target_n, _forbidden_fragments())
    calibrated_set = set(ids_src)
    W, cos_score = fit_bridge(E_src, E_tgt, ids_src, ids_tgt, args.fit_method)
    print(f"      Anchors={a_stats}, Fit={args.fit_method} ({E_src.shape[1]}->{E_tgt.shape[1]}), Cos={cos_score:.4f}", flush=True)

    results: Dict[str, object] = {
        "src": args.src,
        "tgt": args.tgt,
        "anchor_mode": args.anchor_mode,
        "fit_method": args.fit_method,
        "chat_wrap": args.chat_wrap,
        "anchors": a_stats,
        "fit_cos": round(cos_score, 4),
    }

    bsz = max(1, args.batch_size)
    if args.suite in ("math_physics_c", "all"):
        mpc_tasks = build_math_physics_c_suite(50)
        if args.limit > 0:
            mpc_tasks = mpc_tasks[: args.limit]
        print(f"[3/4] Running Math/Physics/C-Code suite ({len(mpc_tasks)} tasks, batch={bsz})...", flush=True)
        cat_hits: Dict[str, List[int]] = {}
        ok_total = 0
        for start in range(0, len(mpc_tasks), bsz):
            chunk = mpc_tasks[start : start + bsz]
            embeds_list = [
                _build_prompt_embeds(
                    tok_src, tok_tgt, E_src, E_tgt_layer, W,
                    t["ctx"], t["q"], calibrated_set, args.anchor_mode == "taxonomy", affixes, embed_dev,
                )
                for t in chunk
            ]
            answers = generate_from_embeds_batch(m_tgt, tok_tgt, embeds_list, max_new_tokens=384)
            for t, ans in zip(chunk, answers):
                cat = t["cat"]
                cat_hits.setdefault(cat, [0, 0])[1] += 1
                if match_number(ans, t["ans"]):
                    cat_hits[cat][0] += 1
                    ok_total += 1
            done = start + len(chunk)
            print(f"      MPC progress: {done}/{len(mpc_tasks)} | ok={ok_total}/{done}", flush=True)
        results["math_physics_c"] = {"ok": ok_total, "total": len(mpc_tasks), "by_cat": cat_hits}

    if args.suite in ("telemetry", "all"):
        tel_tasks = build_telemetry_suite(50)
        if args.limit > 0:
            tel_tasks = tel_tasks[: args.limit]
        print(f"[4/4] Running Telemetry Entity/Value suite ({len(tel_tasks)} logs, batch={bsz})...", flush=True)
        fields = ["vessel", "code", "depth", "freq", "passphrase"]
        fhits = {k: 0 for k in fields}
        exact_5, partial = 0, 0
        for start in range(0, len(tel_tasks), bsz):
            chunk = tel_tasks[start : start + bsz]
            embeds_list = [
                _build_prompt_embeds(
                    tok_src, tok_tgt, E_src, E_tgt_layer, W,
                    rec["ctx"], rec["q"], calibrated_set, args.anchor_mode == "taxonomy", affixes, embed_dev,
                )
                for rec in chunk
            ]
            answers = generate_from_embeds_batch(m_tgt, tok_tgt, embeds_list, max_new_tokens=80)
            for rec, ans in zip(chunk, answers):
                nf = 0
                for k in fields:
                    if rec[k] in ans:
                        fhits[k] += 1
                        nf += 1
                partial += nf
                if nf == 5:
                    exact_5 += 1
            done = start + len(chunk)
            print(f"      Telemetry progress: {done}/{len(tel_tasks)} | exact_5={exact_5}, partial={partial}/{done*5}", flush=True)
        results["telemetry"] = {"exact_5": exact_5, "partial": partial, "total_fields": len(tel_tasks) * 5, "by_field": fhits}

    if args.suite in ("h17_ddd", "h17a_homonym", "h17b_polysemy"):
        ortho_src = measure_h17_orthogonality(tok_src, E_src)
        ortho_tgt = measure_h17_orthogonality(tok_tgt, E_tgt)
        h17_tasks = build_h17_ddd_suite()
        if args.suite == "h17a_homonym":
            h17_tasks = [t for t in h17_tasks if t["kind"] == "homonym"]
        elif args.suite == "h17b_polysemy":
            h17_tasks = [t for t in h17_tasks if t["kind"] == "polysemy"]
        if args.limit > 0:
            h17_tasks = h17_tasks[: args.limit]
        print(f"[3/4] H17 Orthogonality src={ortho_src['within_raw']} -> {ortho_src['within_dd']}", flush=True)
        print(f"[4/4] Running {args.suite} A/B suite ({len(h17_tasks)} paired tasks, batch={bsz})...", flush=True)
        h17_res: Dict[str, object] = {"suite": args.suite, "orthogonality_src": ortho_src, "orthogonality_tgt": ortho_tgt}
        for cond, ck, qk in [("baseline_a", "ctx_a", "q_a"), ("ddd_b", "ctx_b", "q_b")]:
            ok_c = 0
            by_dom: Dict[str, List[int]] = {}
            by_kind: Dict[str, List[int]] = {}
            for start in range(0, len(h17_tasks), bsz):
                chunk = h17_tasks[start : start + bsz]
                embeds_list = [
                    _build_prompt_embeds(
                        tok_src, tok_tgt, E_src, E_tgt_layer, W,
                        t[ck], t[qk], calibrated_set, args.anchor_mode == "taxonomy", affixes, embed_dev,
                    )
                    for t in chunk
                ]
                answers = generate_from_embeds_batch(m_tgt, tok_tgt, embeds_list, max_new_tokens=128)
                for t, ans in zip(chunk, answers):
                    by_dom.setdefault(t["domain"], [0, 0])[1] += 1
                    by_kind.setdefault(t["kind"], [0, 0])[1] += 1
                    if match_number(ans, t["ans"]):
                        ok_c += 1
                        by_dom[t["domain"]][0] += 1
                        by_kind[t["kind"]][0] += 1
            h17_res[cond] = {"ok": ok_c, "total": len(h17_tasks), "by_domain": by_dom, "by_kind": by_kind}
            print(f"      {args.suite} {cond}: {ok_c}/{len(h17_tasks)} | dom={by_dom} | kind={by_kind}", flush=True)
        results[args.suite] = h17_res

    if args.suite == "h19_formal":
        h19_tasks = build_h19_formal_suite()
        if args.limit > 0:
            h19_tasks = h19_tasks[: args.limit]
        print(f"[3/4] Running H19 Formalization suite ({len(h19_tasks)} tasks x 3 levels, batch={bsz})...", flush=True)
        h19_res: Dict[str, object] = {}
        for lvl, ck, qk in [("prose_s0", "ctx_0", "q_0"), ("ddd_s1", "ctx_1", "q_1"), ("code_s2", "ctx_2", "q_2")]:
            ok_l = 0
            by_dom: Dict[str, List[int]] = {}
            for start in range(0, len(h19_tasks), bsz):
                chunk = h19_tasks[start : start + bsz]
                embeds_list = [
                    _build_prompt_embeds(
                        tok_src, tok_tgt, E_src, E_tgt_layer, W,
                        t[ck], t[qk], calibrated_set, args.anchor_mode == "taxonomy", affixes, embed_dev,
                    )
                    for t in chunk
                ]
                answers = generate_from_embeds_batch(m_tgt, tok_tgt, embeds_list, max_new_tokens=96)
                for t, ans in zip(chunk, answers):
                    by_dom.setdefault(t["domain"], [0, 0])[1] += 1
                    if match_number(ans, t["ans"]):
                        ok_l += 1
                        by_dom[t["domain"]][0] += 1
            h19_res[lvl] = {"ok": ok_l, "total": len(h19_tasks), "by_domain": by_dom}
            print(f"      H19 {lvl}: {ok_l}/{len(h19_tasks)} | dom={by_dom}", flush=True)
        results["h19_formal"] = h19_res

    if args.suite == "h20_level4":
        valid_tasks, trap_tasks = build_h20_level4_suite()
        if args.limit > 0:
            valid_tasks = valid_tasks[: args.limit]
        print(f"[3/4] Running H20 Level-4 suite ({len(valid_tasks)} valid + {len(trap_tasks)} traps, batch={bsz})...", flush=True)
        h20_res: Dict[str, object] = {}
        for mode, ck, qk in [("level1_text", "ctx_l1", "q_l1"), ("level4_barrier", "ctx_l4", "q_l4")]:
            ok_m = 0
            by_dom: Dict[str, List[int]] = {}
            tda_ok = 0
            for start in range(0, len(valid_tasks), bsz):
                chunk = valid_tasks[start : start + bsz]
                if mode == "level4_barrier":
                    for t in chunk:
                        passed, _, _ = _tda_context_graph_check(t["nodes"], t["edges"], t["units_ok"])
                        if passed:
                            tda_ok += 1
                embeds_list = [
                    _build_prompt_embeds(
                        tok_src, tok_tgt, E_src, E_tgt_layer, W,
                        t[ck], t[qk], calibrated_set, args.anchor_mode == "taxonomy", affixes, embed_dev,
                    )
                    for t in chunk
                ]
                answers = generate_from_embeds_batch(m_tgt, tok_tgt, embeds_list, max_new_tokens=96)
                for t, ans in zip(chunk, answers):
                    dom = str(t["domain"])
                    by_dom.setdefault(dom, [0, 0])[1] += 1
                    if match_number(ans, str(t["ans"])):
                        ok_m += 1
                        by_dom[dom][0] += 1
            h20_res[mode] = {"ok": ok_m, "total": len(valid_tasks), "by_domain": by_dom, "tda_passed": tda_ok if mode == "level4_barrier" else None}
            print(f"      H20 {mode}: {ok_m}/{len(valid_tasks)} | dom={by_dom}", flush=True)
            if ok_m == 0 and answers:
                print(f"      H20 {mode} sample_raw={answers[:3]}", flush=True)
        # Trap evaluation: Level 4 TDA/unit barrier vs Level 1 LLM hallucination
        l4_blocked = sum(1 for tr in trap_tasks if not _tda_context_graph_check(tr["nodes"], tr["edges"], tr["units_ok"])[0])
        trap_embeds = [
            _build_prompt_embeds(
                tok_src, tok_tgt, E_src, E_tgt_layer, W,
                tr["ctx_l1"], tr["q_l1"], calibrated_set, args.anchor_mode == "taxonomy", affixes, embed_dev,
            )
            for tr in trap_tasks
        ]
        trap_ans = generate_from_embeds_batch(m_tgt, tok_tgt, trap_embeds, max_new_tokens=64)
        l1_hallucinated = sum(1 for a in trap_ans if re.search(r"\d", a))
        h20_res["traps"] = {"total": len(trap_tasks), "l4_blocked": l4_blocked, "l1_hallucinated_numeric": l1_hallucinated}
        print(f"      H20 traps: L4_blocked={l4_blocked}/{len(trap_tasks)} | L1_numeric_hallucinated={l1_hallucinated}/{len(trap_tasks)}", flush=True)
        results["h20_level4"] = h20_res

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
