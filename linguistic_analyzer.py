#!/usr/bin/env python3
"""
Core Linguistic Analyzer (4-Tool CLI):
1. morph    - Morphological decomposition (prefix, stem, suffix, CamelCase/hyphen compounds)
2. ner      - Word-class & entity separation (closed syntax, open semantics, measures, proper/ID)
3. frames   - Semantic role extraction (Agent, Predicate, Instrument, Measure+Unit, ID/Auth)
4. taxonomy - Domain word-field hierarchy & systematic anchor generation (offline-safe + optional WordNet)
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple


# --- 1. Morphology ------------------------------------------------------------

COMMON_PREFIXES = (
    "hydro", "trans", "micro", "macro", "multi", "inter", "sub", "super",
    "anti", "auto", "tele", "geo", "bio", "aero", "un", "re", "pre", "de",
)
COMMON_SUFFIXES = (
    "ation", "ment", "ness", "ity", "ing", "ers", "er", "ed", "es", "ly", "al",
)

CLOSED_CLASS_WORDS = {
    "a", "an", "the", "at", "by", "for", "from", "in", "into", "of", "on",
    "to", "with", "without", "and", "or", "but", "as", "is", "are", "was",
    "were", "be", "been", "being", "that", "this", "these", "those", "it",
    "der", "die", "das", "ein", "eine", "und", "oder", "mit", "bei", "von",
    "zu", "im", "in", "am", "auf", "für", "als", "ist", "sind", "war",
}

UNIT_WORDS = {
    "m", "meter", "meters", "metre", "metres", "km", "cm", "mm",
    "hz", "khz", "mhz", "ghz", "s", "ms", "us", "kg", "g", "db", "v", "a",
    "bar", "pa", "kpa", "mpa", "deg", "c", "k",
}

DOMAIN_TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "vehicle": {
        "surface_vessel": ["vessel", "ship", "boat", "rv", "usv", "craft"],
        "underwater_vehicle": ["auv", "submarine", "rov", "glider", "probe"],
    },
    "instrument": {
        "acoustic": ["hydrophone", "transponder", "sonar", "beacon", "pinger"],
        "sensor": ["sensor", "transducer", "probe", "receiver", "transmitter"],
    },
    "geology_mineral": {
        "silicate": ["quartz", "feldspar", "mica", "zircon", "beryl", "jade", "garnet", "topaz", "agate", "opal", "jasper", "flint", "chert"],
        "rock": ["basalt", "granite", "slate", "marble", "sandstone", "shale", "obsidian"],
        "organic_gem": ["amber", "calcite", "pyrite", "onyx"],
    },
    "maritime_feature": {
        "coastal": ["fjord", "bay", "pier", "wave", "buoy", "mouth", "cliff", "sand", "rock", "tide", "bank", "shoal"],
        "deep_water": ["basin", "deep", "sill", "trench", "belt", "channel", "strait"],
    },
    "telemetry_physics": {
        "quantity": ["depth", "frequency", "carrier", "pressure", "range", "velocity"],
        "action": ["deployed", "recorded", "logged", "transmitted", "measured", "calibrated"],
        "identifier": ["log", "code", "auth", "id", "station", "telemetry"],
    },
}


@dataclass
class MorphemeResult:
    """Morphological decomposition of a single token."""

    token: str
    compounds: List[str]
    prefix: Optional[str]
    stem: str
    suffix: Optional[str]


def _split_compounds(word: str) -> List[str]:
    """Split hyphenated, underscored, and CamelCase compounds."""
    parts: List[str] = []
    for chunk in re.split(r"[-_]+", word):
        if not chunk:
            continue
        camel_parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", chunk)
        parts.extend(camel_parts if camel_parts else [chunk])
    return parts


def analyze_morphology(text: str) -> List[MorphemeResult]:
    """Decompose words in `text` into compound parts, prefix, stem, and suffix."""
    tokens = re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", text)
    results: List[MorphemeResult] = []
    for tok in tokens:
        compounds = _split_compounds(tok)
        low = compounds[-1].lower() if compounds else tok.lower()
        prefix: Optional[str] = None
        suffix: Optional[str] = None

        for p in COMMON_PREFIXES:
            min_rest = 4 if len(p) <= 2 else 3
            if low.startswith(p) and len(low) - len(p) >= min_rest:
                prefix = p
                low = low[len(p):]
                break

        for s in COMMON_SUFFIXES:
            if low.endswith(s) and len(low) - len(s) >= 3:
                suffix = s
                low = low[: -len(s)]
                break

        results.append(
            MorphemeResult(
                token=tok,
                compounds=compounds,
                prefix=prefix,
                stem=low,
                suffix=suffix,
            )
        )
    return results


# --- 2. Word Classes & NER ----------------------------------------------------

def _build_known_domain_words() -> set[str]:
    known: set[str] = set(UNIT_WORDS)
    for group in DOMAIN_TAXONOMY.values():
        for cat, words in group.items():
            known.add(cat)
            known.update(words)
    return known


KNOWN_DOMAIN_WORDS = _build_known_domain_words()
_SPACY_NLP = None


def _get_spacy_nlp():
    """Lazily load spaCy `en_core_web_sm` if installed; return None otherwise."""
    global _SPACY_NLP
    if _SPACY_NLP is False:
        return None
    if _SPACY_NLP is None:
        try:
            import spacy  # type: ignore

            _SPACY_NLP = spacy.load("en_core_web_sm")
        except Exception:
            _SPACY_NLP = False
            return None
    return _SPACY_NLP


def classify_entities(text: str) -> List[Dict[str, str]]:
    """
    Classify tokens into 4 linguistic buckets (enriched with spaCy POS/lemma/dep when available):
    - CLOSED_SYNTAX: function words (at, and, with, ...)
    - MEASURE_VALUE / MEASURE_UNIT: numeric values & physical units
    - PROPER_OR_ID: serial codes, hash/log IDs, or capitalized proper names
    - OPEN_SEMANTIC: content words with world meaning
    """
    nlp = _get_spacy_nlp()
    spacy_map: Dict[str, Tuple[str, str, str]] = {}
    if nlp is not None:
        doc = nlp(text)
        for t in doc:
            spacy_map[t.text] = (t.pos_, t.lemma_, t.dep_)

    raw_tokens = re.findall(r"#?\d+(?:\.\d+)?|[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", text)
    classified: List[Dict[str, str]] = []

    for tok in raw_tokens:
        low = tok.lower()
        pos, lemma, dep = spacy_map.get(tok, ("", "", ""))
        if re.fullmatch(r"#?\d+(?:\.\d+)?", tok):
            bucket = "MEASURE_VALUE"
        elif low in UNIT_WORDS:
            bucket = "MEASURE_UNIT"
        elif low in CLOSED_CLASS_WORDS or pos in ("ADP", "CCONJ", "SCONJ", "DET", "PRON", "AUX"):
            bucket = "CLOSED_SYNTAX"
        elif low in KNOWN_DOMAIN_WORDS:
            bucket = "OPEN_SEMANTIC"
        elif (
            "-" in tok
            or "_" in tok
            or any(ch.isdigit() for ch in tok)
            or (tok.isupper() and len(tok) >= 2)
            or pos == "PROPN"
            or tok[0].isupper()
        ):
            bucket = "PROPER_OR_ID"
        else:
            bucket = "OPEN_SEMANTIC"
        entry: Dict[str, str] = {"token": tok, "class": bucket}
        if pos:
            entry["pos"] = pos
            entry["lemma"] = lemma
            entry["dep"] = dep
        classified.append(entry)

    return classified


# --- 3. Semantic Roles (Frame Semantics) --------------------------------------

def extract_frames(text: str) -> Dict[str, object]:
    """Extract predicate-argument frame roles (Agent, Predicate, Instrument, Measures, IDs)."""
    measures = [
        {"value": m.group(1), "unit": m.group(2)}
        for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(meters?|metres?|m|km|cm|mm|kHz|MHz|GHz|Hz|ms|s|kg|dB|bar|kPa|MPa)\b", text, re.IGNORECASE)
    ]

    log_match = re.search(r"\bLog\s*#?(\d+)\b", text, re.IGNORECASE)
    vessel_match = re.search(r"\b(?:Vessel|Ship|Craft)\s+([A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+)?)", text)
    pred_match = re.search(r"\b(deployed|recorded|logged|transmitted|received|measured|calibrated)\b", text, re.IGNORECASE)
    instr_match = re.search(r"\b(hydrophone\s+transponder|transponder|hydrophone|sonar|sensor|beacon)\b", text, re.IGNORECASE)
    serials = re.findall(r"\b[A-Z0-9]{2,}-[A-Z0-9-]{3,}\b", text)

    agent = vessel_match.group(1) if vessel_match else None
    predicate = pred_match.group(1).lower() if pred_match else None
    instrument = instr_match.group(1).lower() if instr_match else None

    nlp = _get_spacy_nlp()
    if nlp is not None and (agent is None or predicate is None or instrument is None):
        doc = nlp(text)
        for t in doc:
            if predicate is None and t.dep_ == "ROOT" and t.pos_ == "VERB":
                predicate = t.lemma_.lower()
            elif agent is None and t.dep_ in ("nsubj", "nsubjpass"):
                agent = t.text
            elif instrument is None and t.dep_ == "dobj":
                instrument = t.text

    return {
        "log_id": log_match.group(1) if log_match else None,
        "agent": agent,
        "predicate": predicate,
        "instrument": instrument,
        "measures": measures,
        "identifiers": serials,
    }


# --- 4. Taxonomy & Systematic Anchor Builder ----------------------------------

def lookup_taxonomy(term: str) -> Dict[str, object]:
    """Find domain hypernyms and optional local NLTK WordNet hypernyms for `term`."""
    low = term.strip().lower()
    domain_hits: List[Tuple[str, str]] = []
    for root_cat, subcats in DOMAIN_TAXONOMY.items():
        for subcat, words in subcats.items():
            if low in words or low == subcat:
                domain_hits.append((root_cat, subcat))

    wn_hypernyms: List[str] = []
    try:
        from nltk.corpus import wordnet as wn  # type: ignore

        synsets = wn.synsets(low)
        for syn in synsets[:2]:
            for h in syn.hypernyms():
                wn_hypernyms.append(h.name().split(".")[0])
    except Exception:
        pass

    return {
        "term": term,
        "domain_paths": [f"{r} -> {s}" for r, s in domain_hits],
        "wordnet_hypernyms": sorted(set(wn_hypernyms)),
    }


def export_taxonomy_anchors() -> List[str]:
    """Return a clean, deduplicated list of domain anchor terms from the taxonomy."""
    anchors: List[str] = []
    seen: set[str] = set()
    for root_cat, subcats in DOMAIN_TAXONOMY.items():
        for item in [root_cat, *subcats.keys()]:
            if item not in seen:
                seen.add(item)
                anchors.append(item)
        for words in subcats.values():
            for w in words:
                if w not in seen:
                    seen.add(w)
                    anchors.append(w)
    return anchors


# --- CLI ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="4-Tool Linguistic Analyzer")
    parser.add_argument("--mode", choices=["morph", "ner", "frames", "taxonomy", "all"], default="all")
    parser.add_argument("--input", type=str, default="", help="Input sentence or term")
    parser.add_argument("--anchors", action="store_true", help="Export all domain taxonomy anchors")
    parser.add_argument("--json", action="store_true", help="Output compact JSON")
    args = parser.parse_args()

    if args.anchors:
        anchors = export_taxonomy_anchors()
        print(json.dumps(anchors, indent=2) if args.json else "\n".join(anchors))
        return

    if not args.input:
        parser.error("--input is required unless --anchors is set")

    out: Dict[str, object] = {}
    if args.mode in ("morph", "all"):
        out["morph"] = [asdict(m) for m in analyze_morphology(args.input)]
    if args.mode in ("ner", "all"):
        out["ner"] = classify_entities(args.input)
    if args.mode in ("frames", "all"):
        out["frames"] = extract_frames(args.input)
    if args.mode in ("taxonomy", "all"):
        terms = sorted({c["token"] for c in classify_entities(args.input) if c["class"] in ("OPEN_SEMANTIC", "PROPER_OR_ID")})
        tax = [lookup_taxonomy(t) for t in terms]
        out["taxonomy"] = [t for t in tax if t["domain_paths"] or t["wordnet_hypernyms"]]

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
