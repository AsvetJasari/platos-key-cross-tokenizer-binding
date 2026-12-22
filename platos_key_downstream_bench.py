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

# Optional linguistic_analyzer integration; self-contained fallback for portability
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
