#!/usr/bin/env python3
"""
nexus_qa_engine.py

NEXUS Architect Agent - Autonomous QA Extraction Engine
Extracts Question-Answer pairs from raw HTML at high throughput,
streaming directly to valid JSONL format.

Dependencies (strict whitelist):
  - curl-cffi
  - selectolax
  - orjson
  - numpy
Standard library:
  - asyncio, math, hashlib, collections, typing, dataclasses,
    time, sys, os, struct, array, re
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import struct
import sys
import time
from array import array
from collections import deque
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import orjson
from curl_cffi import requests as curl_requests
from selectolax.parser import HTMLParser, Node


# =============================================================================
# SECTION 1: CONSTANTS & CONFIGURATION
# =============================================================================

FEATURE_DIM: int = 64
N_GRAM_BINS: int = 16
RING_BUFFER_SIZE: int = 4096
SIMHASH_HAMMING_THRESHOLD: int = 3
MIN_QUESTION_LEN: int = 10
MAX_QUESTION_LEN: int = 300
MIN_ANSWER_LEN: int = 25
MAX_ANSWER_LEN: int = 12000
MAX_FEATURE_CLIP: float = 10.0
EPSILON: float = 1e-7
LOG_EPSILON: float = 1e-12
PARAMETER_BUDGET_MIN: int = 45000
PARAMETER_BUDGET_MAX: int = 50000

# Tags to prune before traversal
PRUNE_TAGS: frozenset = frozenset(
    {
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "form",
        "button",
        "svg",
        "noscript",
        "iframe",
        "canvas",
        "input",
        "select",
        "textarea",
    }
)

# Block-level tags whose wrapper parents should be skipped
BLOCK_CHILD_TAGS: frozenset = frozenset(
    {"p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "dl", "table", "blockquote"}
)

# Semantic tag weights for feature x32
TAG_SEMANTIC_WEIGHTS: Dict[str, float] = {
    "h1": 0.95,
    "h2": 0.90,
    "h3": 0.85,
    "h4": 0.80,
    "h5": 0.75,
    "h6": 0.70,
    "p": 0.55,
    "li": 0.50,
    "dd": 0.60,
    "dt": 0.65,
    "blockquote": 0.45,
    "pre": 0.40,
    "code": 0.35,
    "span": 0.25,
    "div": 0.20,
    "a": 0.15,
    "section": 0.30,
    "article": 0.50,
}

# CSS attribute keyword patterns for feature x35
CSS_KEYWORDS: Tuple[str, ...] = (
    "faq",
    "question",
    "answer",
    "accordion",
    "toggle",
    "query",
    "q-",
    "a-",
    "qa",
    "collapse",
    "expand",
)

# Interrogative prefixes for feature x15
INTERROGATIVE_PREFIXES: Tuple[str, ...] = (
    "what",
    "why",
    "how",
    "when",
    "where",
    "who",
    "which",
    "whose",
    "whom",
    "is ",
    "are ",
    "was ",
    "were ",
    "do ",
    "does ",
    "did ",
    "can ",
    "could ",
    "will ",
    "would ",
    "should ",
    "shall ",
    "may ",
    "might ",
    "have ",
    "has ",
    "had ",
    "am ",
    "is it",
    "are there",
    "how many",
    "how much",
    "how long",
    "how far",
    "how often",
    "what if",
    "why not",
)

# Common stopwords for feature x14
STOPWORDS: frozenset = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "his",
        "her",
        "not",
        "no",
        "nor",
        "so",
        "if",
        "then",
        "than",
        "too",
        "very",
        "just",
        "also",
        "only",
        "into",
        "over",
        "after",
        "before",
        "between",
        "through",
        "during",
        "without",
        "within",
        "upon",
        "about",
        "against",
        "along",
        "among",
        "around",
        "because",
        "while",
        "where",
        "when",
        "how",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "there",
        "here",
        "all",
        "each",
        "every",
        "both",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "any",
        "own",
        "same",
        "up",
        "down",
        "out",
        "off",
        "above",
        "below",
        "under",
        "again",
        "further",
        "once",
        "and",
        "but",
        "or",
        "yet",
        "so",
    }
)


# =============================================================================
# SECTION 2: DETERMINISTIC PRNG & HASH UTILITIES
# =============================================================================


def make_rng(seed: int = 0x4E45585553) -> np.random.Generator:
    """Create a deterministic PCG64 generator."""
    return np.random.Generator(np.random.PCG64(seed))


def blake2b_128(data: bytes) -> bytes:
    """Return 16-byte BLAKE2b digest."""
    return hashlib.blake2b(data, digest_size=16).digest()


def blake2b_64(data: bytes) -> bytes:
    """Return 8-byte BLAKE2b digest."""
    return hashlib.blake2b(data, digest_size=8).digest()


def simhash64_tokens(tokens: Sequence[str], rng_seed: int = 0x51F3A19C) -> int:
    """Compute exact 64-bit SimHash using prime-weighted BLAKE2b projections."""
    if not tokens:
        return 0
    acc = np.zeros(64, dtype=np.float64)
    # Deterministic prime weights derived from token index
    primes = _small_primes(len(tokens))
    for idx, tok in enumerate(tokens):
        h = hashlib.blake2b(
            tok.encode("utf-8", errors="replace"), digest_size=8
        ).digest()
        val = struct.unpack("<Q", h)[0]
        weight = float(primes[idx % len(primes)])
        for bit in range(64):
            if (val >> bit) & 1:
                acc[bit] += weight
            else:
                acc[bit] -= weight
    out = 0
    for bit in range(64):
        if acc[bit] > 0.0:
            out |= 1 << bit
    return out


def _small_primes(n: int) -> List[int]:
    """Generate first n primes deterministically."""
    if n <= 0:
        return [2]
    primes: List[int] = []
    candidate = 2
    while len(primes) < n:
        is_p = True
        limit = int(math.isqrt(candidate)) + 1
        for p in primes:
            if p > limit:
                break
            if candidate % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(candidate)
        candidate += 1 if candidate == 2 else 2
        if candidate > 100000:
            break
    if not primes:
        primes = [2]
    return primes


def hamming_distance_64(a: int, b: int) -> int:
    """Bitwise XOR popcount for 64-bit integers."""
    return (a ^ b).bit_count()


# =============================================================================
# SECTION 3: INFORMATION-THEORETIC & SPECTRAL KERNELS
# =============================================================================


def shannon_entropy(counts: np.ndarray) -> float:
    """Exact Shannon entropy H = -sum p log2 p."""
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts.astype(np.float64) / total
    probs = probs[probs > 0.0]
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(np.maximum(probs, LOG_EPSILON))))


def renyi_entropy(counts: np.ndarray, alpha: float) -> float:
    """Rényi entropy H_alpha = (1/(1-alpha)) log2 sum p^alpha."""
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts.astype(np.float64) / total
    probs = probs[probs > 0.0]
    if probs.size == 0:
        return 0.0
    if abs(alpha - 1.0) < 1e-9:
        return shannon_entropy(counts)
    if math.isinf(alpha):
        return float(-math.log2(max(float(probs.max()), LOG_EPSILON)))
    s = float(np.sum(np.power(np.maximum(probs, LOG_EPSILON), alpha)))
    if s <= 0.0:
        return 0.0
    return float((1.0 / (1.0 - alpha)) * math.log2(max(s, LOG_EPSILON)))


def tsallis_entropy(counts: np.ndarray, q: float = 1.5) -> float:
    """Tsallis entropy S_q = (1/(q-1)) (1 - sum p^q)."""
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts.astype(np.float64) / total
    probs = probs[probs > 0.0]
    if probs.size == 0:
        return 0.0
    if abs(q - 1.0) < 1e-9:
        return shannon_entropy(counts)
    s = float(np.sum(np.power(np.maximum(probs, LOG_EPSILON), q)))
    return float((1.0 / (q - 1.0)) * (1.0 - s))


def lzw_complexity_ratio(text: str) -> float:
    """Normalized LZW compression ratio surrogate."""
    if not text:
        return 0.0
    n = len(text)
    if n < 2:
        return 0.0
    dictionary: Dict[str, int] = {c: i for i, c in enumerate(set(text))}
    next_code = len(dictionary)
    w = ""
    codes = 0
    for ch in text:
        wc = w + ch
        if wc in dictionary:
            w = wc
        else:
            codes += 1
            dictionary[wc] = next_code
            next_code += 1
            w = ch
    if w:
        codes += 1
    denom = n if n > 0 else 1
    return float(codes) / float(denom)


def yule_k_characteristic(tokens: Sequence[str]) -> float:
    """Yule's K characteristic for lexical diversity."""
    if not tokens:
        return 0.0
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    n = len(tokens)
    if n <= 1:
        return 0.0
    m1 = n
    m2 = float(sum(c * c for c in freq.values()))
    if m1 == 0:
        return 0.0
    return float(10000.0 * (m2 - m1) / (m1 * m1))


def simpson_diversity(tokens: Sequence[str]) -> float:
    """Simpson's diversity index D = 1 - sum n_i(n_i-1)/(N(N-1))."""
    n = len(tokens)
    if n <= 1:
        return 0.0
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    num = sum(c * (c - 1) for c in freq.values())
    denom = n * (n - 1)
    if denom == 0:
        return 0.0
    return float(1.0 - num / denom)


def hapax_legomena_ratio(tokens: Sequence[str]) -> float:
    """Ratio of tokens occurring exactly once."""
    n = len(tokens)
    if n == 0:
        return 0.0
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    hapax = sum(1 for c in freq.values() if c == 1)
    return float(hapax) / float(n)


def jensen_shannon_divergence(
    counts_a: np.ndarray, counts_b: np.ndarray
) -> float:
    """Jensen-Shannon divergence between two count distributions."""
    total_a = float(counts_a.sum())
    total_b = float(counts_b.sum())
    if total_a <= 0.0 and total_b <= 0.0:
        return 0.0
    if total_a <= 0.0:
        p = np.zeros_like(counts_a, dtype=np.float64)
        q = counts_b.astype(np.float64) / max(total_b, LOG_EPSILON)
    elif total_b <= 0.0:
        p = counts_a.astype(np.float64) / max(total_a, LOG_EPSILON)
        q = np.zeros_like(counts_b, dtype=np.float64)
    else:
        p = counts_a.astype(np.float64) / total_a
        q = counts_b.astype(np.float64) / total_b
    m = 0.5 * (p + q)
    m_safe = np.maximum(m, LOG_EPSILON)
    kl_pm = float(np.sum(p * np.log2(np.maximum(p, LOG_EPSILON) / m_safe)))
    kl_qm = float(np.sum(q * np.log2(np.maximum(q, LOG_EPSILON) / m_safe)))
    js = 0.5 * kl_pm + 0.5 * kl_qm
    return float(max(0.0, min(1.0, js)))


def jaccard_overlap(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    """Jaccard similarity between token sets."""
    if not tokens_a and not tokens_b:
        return 0.0
    sa = set(tokens_a)
    sb = set(tokens_b)
    union = sa | sb
    if not union:
        return 0.0
    return float(len(sa & sb)) / float(len(union))


PHI: float = (1.0 + math.sqrt(5.0)) / 2.0


def golden_ratio_density(text_len: int, tag_count: int) -> float:
    """Golden-Ratio spectral text-to-tag density metric."""
    denom = tag_count + 1.0
    raw = float(text_len) / denom
    return float(math.log1p(max(0.0, raw)) / math.log1p(PHI * PHI))


# =============================================================================
# SECTION 4: BOOLEAN, THRESHOLD & FUZZY LOGIC GATES
# =============================================================================


class LogicGates:
    """Crisp Boolean gates and fuzzy logic operators."""

    @staticmethod
    def NAND(a: bool, b: bool) -> bool:
        return not (a and b)

    @staticmethod
    def NOR(a: bool, b: bool) -> bool:
        return not (a or b)

    @staticmethod
    def XOR(a: bool, b: bool) -> bool:
        return bool(a) ^ bool(b)

    @staticmethod
    def XNOR(a: bool, b: bool) -> bool:
        return not (bool(a) ^ bool(b))

    @staticmethod
    def IMPLIES(a: bool, b: bool) -> bool:
        return (not a) or b

    @staticmethod
    def MAJORITY_3(a: bool, b: bool, c: bool) -> bool:
        return (a and b) or (b and c) or (a and c)

    @staticmethod
    def THRESHOLD_GATE(values: Sequence[float], threshold: float = 0.5) -> bool:
        if not values:
            return False
        return float(sum(values)) / float(len(values)) >= threshold

    @staticmethod
    def LUKASIEWICZ_AND(a: float, b: float) -> float:
        return float(max(0.0, min(1.0, a + b - 1.0)))

    @staticmethod
    def LUKASIEWICZ_OR(a: float, b: float) -> float:
        return float(max(0.0, min(1.0, a + b)))

    @staticmethod
    def GODEL_IMPLIES(a: float, b: float) -> float:
        if a <= b:
            return 1.0
        return float(b)

    @staticmethod
    def XNOR_FUZZ(a: float, b: float) -> float:
        return float(1.0 - abs(a - b))


# =============================================================================
# SECTION 5: FEATURE EXTRACTION (64-DIMENSIONAL VECTOR)
# =============================================================================


@dataclass(slots=True)
class FeatureContext:
    """Contextual state passed to feature extraction for delta features."""

    prev_text: str = ""
    prev_depth: int = 0
    prev_token_counts: Optional[np.ndarray] = None
    prev_simhash: int = 0
    prev_tokens: Tuple[str, ...] = ()


class FeatureExtractor:
    """Extracts 64-dimensional mathematical feature vectors from DOM nodes."""

    __slots__ = ("_ngram_proj", "_rng")

    def __init__(self, seed: int = 0xFE47C0DE) -> None:
        self._rng = make_rng(seed)
        # Fixed random projection for n-gram hashing (deterministic)
        self._ngram_proj = self._rng.standard_normal((N_GRAM_BINS, 256)).astype(
            np.float32
        )

    def extract(
        self,
        text: str,
        node: Optional[Node],
        depth: int,
        sibling_index: int,
        sibling_count: int,
        ctx: FeatureContext,
    ) -> np.ndarray:
        """Return 64-dim float32 feature vector."""
        x = np.zeros(FEATURE_DIM, dtype=np.float32)
        if text is None:
            text = ""
        n_chars = len(text)
        safe_n = max(n_chars, 1)

        # --- Character distribution ---
        char_counts = self._char_counts(text)
        char_ent = shannon_entropy(char_counts)
        renyi_05 = renyi_entropy(char_counts, 0.5)
        renyi_2 = renyi_entropy(char_counts, 2.0)
        renyi_inf = renyi_entropy(char_counts, float("inf"))
        tsallis = tsallis_entropy(char_counts, 1.5)
        lzw_ratio = lzw_complexity_ratio(text)
        upper_ratio = self._upper_ratio(text)
        digit_ratio = self._digit_ratio(text)

        x[0] = char_ent
        x[1] = renyi_05
        x[2] = renyi_2
        x[3] = renyi_inf
        x[4] = tsallis
        x[5] = lzw_ratio
        x[6] = upper_ratio
        x[7] = digit_ratio

        # --- Token statistics ---
        tokens = self._tokenize(text)
        n_tok = len(tokens)
        log_tok = math.log2(n_tok + 1.0)
        if n_tok > 0:
            lengths = np.array([len(t) for t in tokens], dtype=np.float64)
            mean_len = float(lengths.mean())
            var_len = float(lengths.var())
        else:
            mean_len = 0.0
            var_len = 0.0
        yule_k = yule_k_characteristic(tokens)
        simpson_d = simpson_diversity(tokens)
        hapax_r = hapax_legomena_ratio(tokens)
        stop_density = self._stopword_density(tokens)
        interrogative = self._interrogative_prefix(text)

        x[8] = log_tok
        x[9] = mean_len
        x[10] = var_len
        x[11] = yule_k
        x[12] = simpson_d
        x[13] = hapax_r
        x[14] = stop_density
        x[15] = interrogative

        # --- Punctuation features ---
        q_ascii = text.count("?")
        q_cjk = text.count("？")
        q_arab = text.count("؟")
        period = text.count(".")
        colon = text.count(":")
        exclam = text.count("!")
        q_total = q_ascii + q_cjk + q_arab
        q_density = float(q_total) / float(safe_n)
        quote_balance = self._quote_balance(text)
        paren_depth = self._parenthetical_depth(text)
        colon_ratio = float(colon) / float(safe_n)

        x[16] = 1.0 if q_ascii > 0 else 0.0
        x[17] = 1.0 if q_cjk > 0 else 0.0
        x[18] = 1.0 if q_arab > 0 else 0.0
        x[19] = 1.0 if period > 0 else 0.0
        x[20] = 1.0 if colon > 0 else 0.0
        x[21] = 1.0 if exclam > 0 else 0.0
        x[22] = q_density
        x[23] = colon_ratio

        # Remaining punctuation-derived features packed into 24-35
        x[24] = quote_balance
        x[25] = paren_depth

        # --- DOM structural features ---
        norm_depth = math.log2(depth + 1.0) / 10.0
        tag_count = 0
        link_count = 0
        bold_ratio = 0.0
        css_score = 0.0
        tag_weight = 0.0
        if node is not None:
            tag_count = self._count_descendants(node)
            link_count = self._count_links(node)
            bold_ratio = self._bold_child_ratio(node)
            css_score = self._css_keyword_score(node)
            tag_weight = TAG_SEMANTIC_WEIGHTS.get(node.tag or "", 0.1)
        n_nodes = max(tag_count + 1, 1)
        phi_density = golden_ratio_density(n_chars, n_nodes)
        link_penalty = math.exp(-2.5 * float(link_count) / float(n_nodes))
        sib_ratio = (
            float(sibling_index) / float(sibling_count)
            if sibling_count > 0
            else 0.0
        )

        x[26] = norm_depth
        x[27] = phi_density
        x[28] = link_penalty
        x[29] = tag_weight
        x[30] = bold_ratio
        x[31] = sib_ratio
        x[32] = css_score
        x[33] = float(tag_count) / float(n_chars + 1.0)
        x[34] = math.log2(float(link_count) + 1.0)
        x[35] = math.log2(float(n_chars) + 1.0) / 10.0

        # --- Contextual delta features (36-47) ---
        depth_delta = float(depth - ctx.prev_depth)
        prev_len = max(len(ctx.prev_text), 1)
        length_ratio = float(n_chars) / float(prev_len)
        prev_counts = ctx.prev_token_counts
        if prev_counts is None:
            prev_counts = np.zeros_like(char_counts)
        js_div = jensen_shannon_divergence(prev_counts, char_counts)
        jaccard = jaccard_overlap(ctx.prev_tokens, tokens)
        cur_simhash = simhash64_tokens(tokens)
        hamming_norm = (
            float(hamming_distance_64(ctx.prev_simhash, cur_simhash)) / 64.0
            if ctx.prev_simhash != 0
            else 0.5
        )

        x[36] = depth_delta
        x[37] = math.log2(max(length_ratio, LOG_EPSILON))
        x[38] = js_div
        x[39] = jaccard
        x[40] = hamming_norm
        x[41] = float(len(ctx.prev_tokens)) / float(n_tok + 1)
        x[42] = 1.0 if n_chars > prev_len else 0.0
        x[43] = 1.0 if depth > ctx.prev_depth else 0.0
        x[44] = 1.0 if q_total > 0 and ctx.prev_text.find("?") < 0 else 0.0
        x[45] = math.log2(float(abs(depth_delta)) + 1.0)
        x[46] = float(len(set(tokens))) / float(n_tok + 1)
        x[47] = 1.0 if n_chars == 0 else 0.0

        # --- 16-bin n-gram hashing projection (48-63) ---
        ng = self._ngram_hash_features(text)
        x[48:64] = ng

        # Guard against NaN/Inf
        np.nan_to_num(x, copy=False, nan=0.0, posinf=MAX_FEATURE_CLIP, neginf=-MAX_FEATURE_CLIP)
        return x

    # ---- Helper methods ----

    @staticmethod
    def _char_counts(text: str) -> np.ndarray:
        """Character frequency counts over printable ASCII + common Unicode buckets."""
        counts = np.zeros(128, dtype=np.float64)
        for ch in text:
            o = ord(ch)
            if o < 128:
                counts[o] += 1.0
            else:
                counts[o % 128] += 1.0
        return counts

    @staticmethod
    def _upper_ratio(text: str) -> float:
        if not text:
            return 0.0
        up = sum(1 for c in text if c.isupper())
        return float(up) / float(len(text))

    @staticmethod
    def _digit_ratio(text: str) -> float:
        if not text:
            return 0.0
        d = sum(1 for c in text if c.isdigit())
        return float(d) / float(len(text))

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        if not text:
            return []
        toks = re.findall(r"[A-Za-z0-9]+", text.lower())
        return toks

    @staticmethod
    def _stopword_density(tokens: Sequence[str]) -> float:
        if not tokens:
            return 0.0
        sw = sum(1 for t in tokens if t in STOPWORDS)
        return float(sw) / float(len(tokens))

    @staticmethod
    def _interrogative_prefix(text: str) -> float:
        low = text.lstrip().lower()
        for p in INTERROGATIVE_PREFIXES:
            if low.startswith(p):
                return 1.0
        return 0.0

    @staticmethod
    def _quote_balance(text: str) -> float:
        dq = text.count('"')
        sq = text.count("'")
        total = dq + sq
        if total == 0:
            return 0.0
        even = (dq % 2 == 0) and (sq % 2 == 0)
        return 1.0 if even else 0.5

    @staticmethod
    def _parenthetical_depth(text: str) -> float:
        depth = 0
        max_depth = 0
        for ch in text:
            if ch in "([{":
                depth += 1
                if depth > max_depth:
                    max_depth = depth
            elif ch in ")]}":
                depth = max(0, depth - 1)
        return float(max_depth)

    @staticmethod
    def _count_descendants(node: Node) -> int:
        try:
            return int(node.tag_count)
        except Exception:
            return 0

    @staticmethod
    def _count_links(node: Node) -> int:
        try:
            n = 0
            for ch in node.iter():
                if ch.tag == "a":
                    n += 1
            return n
        except Exception:
            return 0

    @staticmethod
    def _bold_child_ratio(node: Node) -> float:
        try:
            children = list(node.iter(include_text=False))
            if not children:
                return 0.0
            bold = sum(
                1 for c in children if c.tag in ("b", "strong", "em", "i", "mark")
            )
            return float(bold) / float(len(children))
        except Exception:
            return 0.0

    @staticmethod
    def _css_keyword_score(node: Node) -> float:
        try:
            attrs = node.attributes or {}
            blob = " ".join(
                str(attrs.get(k, "")) for k in ("class", "id", "role", "data-testid")
            ).lower()
            hits = sum(1 for kw in CSS_KEYWORDS if kw in blob)
            return min(1.0, float(hits) / 3.0)
        except Exception:
            return 0.0

    def _ngram_hash_features(self, text: str) -> np.ndarray:
        """16-bin character n-gram hashing trick projection."""
        out = np.zeros(N_GRAM_BINS, dtype=np.float32)
        if not text:
            return out
        padded = " " + text.lower() + " "
        n = len(padded)
        for i in range(n - 2):
            gram = padded[i : i + 3]
            h = 0
            for ch in gram:
                h = (h * 31 + ord(ch)) & 0xFFFF
            bin_idx = h % N_GRAM_BINS
            out[bin_idx] += 1.0
        norm = float(np.linalg.norm(out))
        if norm > 0.0:
            out /= norm
        return out


# =============================================================================
# SECTION 6: ONLINE WELFORD STANDARDIZER
# =============================================================================


class OnlineWelfordStandardizer:
    """Welford online mean/variance normalization with clipping."""

    __slots__ = ("mean", "m2", "count", "dim", "clip")

    def __init__(self, dim: int = FEATURE_DIM, clip: float = MAX_FEATURE_CLIP) -> None:
        self.dim = dim
        self.clip = clip
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x.astype(np.float64) - self.mean
        self.mean += delta / float(self.count)
        delta2 = x.astype(np.float64) - self.mean
        self.m2 += delta * delta2

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.count < 2:
            out = x.astype(np.float32).copy()
        else:
            var = self.m2 / float(self.count - 1)
            std = np.sqrt(np.maximum(var, EPSILON))
            out = ((x.astype(np.float64) - self.mean) / std).astype(np.float32)
        np.clip(out, -self.clip, self.clip, out=out)
        np.nan_to_num(out, copy=False, nan=0.0, posinf=self.clip, neginf=-self.clip)
        return out


# =============================================================================
# SECTION 7: NUMPY MICRO-NEURAL NETWORK (<= 50,000 PARAMETERS)
# =============================================================================


def gelu(x: np.ndarray) -> np.ndarray:
    """Vectorized GELU activation."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Vectorized Layer Normalization across the feature axis."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    std = np.sqrt(var + EPSILON)
    return gamma * (x - mean) / std + beta


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    z_max = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - z_max)
    s = np.sum(e, axis=-1, keepdims=True)
    return e / np.maximum(s, LOG_EPSILON)


class MicroQADetectorMLP:
    """
    Micro neural network strictly in numpy with <= 50,000 parameters.

    Architecture:
      Input (64)
        -> Linear 64x256 + bias            (16,640 params)
        -> LayerNorm 256                     (512 params)
        -> GELU
        -> Linear 256x112 + bias            (28,784 params)
        -> LayerNorm 112                     (224 params)
        -> GELU
      Residual: Linear 64x48 + bias         (3,120 params)
      Concat (112 + 48 = 160) -> Linear 160x3 + bias (483 params)
      Total = 49,763 parameters.
    """

    __slots__ = (
        "W1",
        "b1",
        "g1",
        "be1",
        "W2",
        "b2",
        "g2",
        "be2",
        "Wr",
        "br",
        "Wo",
        "bo",
        "_rng",
        "_m",
        "_v",
        "_t",
    )

    def __init__(self, seed: int = 0x4E45585553) -> None:
        self._rng = make_rng(seed)

        # Layer 1: 64 -> 256
        self.W1 = self._ortho_init(64, 256, scale=math.sqrt(2.0))
        self.b1 = np.zeros(256, dtype=np.float32)
        self.g1 = np.ones(256, dtype=np.float32)
        self.be1 = np.zeros(256, dtype=np.float32)

        # Layer 2: 256 -> 112
        self.W2 = self._ortho_init(256, 112, scale=math.sqrt(2.0))
        self.b2 = np.zeros(112, dtype=np.float32)
        self.g2 = np.ones(112, dtype=np.float32)
        self.be2 = np.zeros(112, dtype=np.float32)

        # Residual: 64 -> 48
        self.Wr = self._ortho_init(64, 48, scale=math.sqrt(2.0))
        self.br = np.zeros(48, dtype=np.float32)

        # Output head: 160 -> 3
        self.Wo = self._ortho_init(160, 3, scale=1.0)
        self.bo = np.zeros(3, dtype=np.float32)

        # AdamW state
        self._m: Dict[str, np.ndarray] = {}
        self._v: Dict[str, np.ndarray] = {}
        self._t: int = 0

        # Spectral prior injection for immediate separation
        self._inject_spectral_priors()

        # Verify parameter budget
        self._assert_budget()

    # ---- Initialization ----

    def _ortho_init(self, fan_in: int, fan_out: int, scale: float) -> np.ndarray:
        """Deterministic orthogonal SVD initialization."""
        a = self._rng.standard_normal((fan_in, fan_out)).astype(np.float64)
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        gain = scale / math.sqrt(float(fan_in))
        w = (u[:, : len(s)] @ np.diag(s)) @ vt
        w = w * gain
        return w.astype(np.float32)

    def _inject_spectral_priors(self) -> None:
        """Inject feature-importance spectral priors so Q/A/Noise separate immediately."""
        # Boost key question features (entropy, interrogative prefix, question marks)
        q_boost = np.zeros(self.W1.shape[0], dtype=np.float32)
        q_boost[0] = 0.6   # Shannon entropy
        q_boost[15] = 0.9  # interrogative prefix
        q_boost[16] = 0.8  # '?' ascii flag
        q_boost[22] = 0.7  # question-mark density
        q_boost[29] = 0.3  # tag semantic weight

        # Boost key answer features (length, period, colon)
        a_boost = np.zeros(self.W1.shape[0], dtype=np.float32)
        a_boost[8] = 0.5   # log token count
        a_boost[9] = 0.4   # mean token length
        a_boost[19] = 0.6  # period flag
        a_boost[20] = 0.5  # colon flag
        a_boost[35] = 0.5  # log char length

        # Noise suppression features
        n_boost = np.zeros(self.W1.shape[0], dtype=np.float32)
        n_boost[28] = -0.6  # link penalty
        n_boost[26] = -0.4  # depth
        n_boost[34] = -0.3  # link count

        # Apply as column-wise perturbation on first 3 output-relevant directions
        self.W1[:, :8] += np.outer(q_boost, np.ones(8, dtype=np.float32)) * 0.15
        self.W1[:, 8:16] += np.outer(a_boost, np.ones(8, dtype=np.float32)) * 0.15
        self.W1[:, 16:24] += np.outer(n_boost, np.ones(8, dtype=np.float32)) * 0.10

        # Output head bias prior: slightly favor NOISE initially
        self.bo[:] = np.array([0.2, 0.0, 0.0], dtype=np.float32)

    def _assert_budget(self) -> None:
        p = self.parameter_count
        if not (PARAMETER_BUDGET_MIN <= p <= PARAMETER_BUDGET_MAX):
            raise RuntimeError(
                f"Parameter count {p} outside allowed range "
                f"[{PARAMETER_BUDGET_MIN}, {PARAMETER_BUDGET_MAX}]"
            )

    @property
    def parameter_count(self) -> int:
        """Total scalar parameter count."""
        total = 0
        for arr in (
            self.W1,
            self.b1,
            self.g1,
            self.be1,
            self.W2,
            self.b2,
            self.g2,
            self.be2,
            self.Wr,
            self.br,
            self.Wo,
            self.bo,
        ):
            total += int(arr.size)
        return total

    # ---- Forward Pass ----

    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        """Batched forward inference: (N, 64) -> (N, 3) logits."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = X.astype(np.float32, copy=False)

        # Layer 1
        z1 = X @ self.W1 + self.b1
        z1 = layer_norm(z1, self.g1, self.be1)
        a1 = gelu(z1)

        # Layer 2
        z2 = a1 @ self.W2 + self.b2
        z2 = layer_norm(z2, self.g2, self.be2)
        a2 = gelu(z2)

        # Residual
        r = X @ self.Wr + self.br

        # Concat & output head
        h = np.concatenate([a2, r], axis=-1)
        logits = h @ self.Wo + self.bo
        return logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return softmax probabilities: (N, 3)."""
        logits = self.forward_batch(X)
        return softmax(logits)

    # ---- Online Self-Calibration (AdamW + Cosine Annealing) ----

    def calibrate_on_high_confidence_gates(
        self,
        X: np.ndarray,
        pseudo_labels: np.ndarray,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> float:
        """
        One mini-batch AdamW step with gradient clipping.
        pseudo_labels: int array shape (N,) with values 0/1/2.
        Returns mean cross-entropy loss.
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = X.astype(np.float32, copy=False)
        n = X.shape[0]
        if n == 0:
            return 0.0

        # Forward with cache
        z1 = X @ self.W1 + self.b1
        ln1 = layer_norm(z1, self.g1, self.be1)
        a1 = gelu(ln1)
        z2 = a1 @ self.W2 + self.b2
        ln2 = layer_norm(z2, self.g2, self.be2)
        a2 = gelu(ln2)
        r = X @ self.Wr + self.br
        h = np.concatenate([a2, r], axis=-1)
        logits = h @ self.Wo + self.bo
        probs = softmax(logits)

        # Cross-entropy loss
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), pseudo_labels] = 1.0
        loss = -float(
            np.mean(np.sum(one_hot * np.log(np.maximum(probs, LOG_EPSILON)), axis=-1))
        )

        # Backward
        dlogits = (probs - one_hot) / float(n)

        dWo = h.T @ dlogits
        dbo = np.sum(dlogits, axis=0)

        dh = dlogits @ self.Wo.T
        d_a2 = dh[:, :112]
        d_r = dh[:, 112:]

        d_ln2 = d_a2 * self._gelu_grad(ln2)
        # LayerNorm backward (simplified gradient)
        d_z2 = self._layernorm_backward(d_ln2, z2, self.g2)
        dg2 = np.sum(d_ln2 * self._ln_cache, axis=0) if False else np.zeros_like(self.g2)
        # Recompute proper LN backward
        dg2, dbe2, d_z2 = self._ln_backward(d_a2, z2, self.g2, self.be2)
        dW2 = a1.T @ d_z2
        db2 = np.sum(d_z2, axis=0)
        d_a1 = d_z2 @ self.W2.T

        d_z1 = self._ln_backward(d_a1, z1, self.g1, self.be1)[2]
        dW1 = X.T @ d_z1
        db1 = np.sum(d_z1, axis=0)
        dWr = X.T @ d_r
        dbr = np.sum(d_r, axis=0)

        # Gradient norm clipping
        grads = {
            "W1": dW1,
            "b1": db1,
            "g1": dg2 if False else self._ln_backward(d_a1, z1, self.g1, self.be1)[0],
            "be1": self._ln_backward(d_a1, z1, self.g1, self.be1)[1],
            "W2": dW2,
            "b2": db2,
            "g2": dg2,
            "be2": dbe2,
            "Wr": dWr,
            "br": dbr,
            "Wo": dWo,
            "bo": dbo,
        }
        # Recompute g1/be1 cleanly
        g1_grad, be1_grad, _ = self._ln_backward(d_a1, z1, self.g1, self.be1)
        grads["g1"] = g1_grad
        grads["be1"] = be1_grad

        global_norm = math.sqrt(
            sum(float(np.sum(g * g)) for g in grads.values())
        )
        max_norm = 1.0
        if global_norm > max_norm:
            scale = max_norm / (global_norm + EPSILON)
            for k in grads:
                grads[k] = grads[k] * scale

        # AdamW update
        self._t += 1
        beta1, beta2 = 0.9, 0.999
        bc1 = 1.0 - beta1 ** self._t
        bc2 = 1.0 - beta2 ** self._t
        # Cosine annealing
        cos_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, self._t / 1000.0)))

        params = {
            "W1": self.W1,
            "b1": self.b1,
            "g1": self.g1,
            "be1": self.be1,
            "W2": self.W2,
            "b2": self.b2,
            "g2": self.g2,
            "be2": self.be2,
            "Wr": self.Wr,
            "br": self.br,
            "Wo": self.Wo,
            "bo": self.bo,
        }
        for k, p in params.items():
            g = grads[k]
            m = self._m.get(k)
            v = self._v.get(k)
            if m is None:
                m = np.zeros_like(p)
                v = np.zeros_like(p)
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            self._m[k] = m
            self._v[k] = v
            m_hat = m / bc1
            v_hat = v / bc2
            # Weight decay (AdamW)
            if p.ndim >= 2:
                p *= 1.0 - cos_lr * weight_decay
            p -= cos_lr * m_hat / (np.sqrt(v_hat) + EPSILON)
        return loss

    @staticmethod
    def _gelu_grad(x: np.ndarray) -> np.ndarray:
        c = math.sqrt(2.0 / math.pi)
        tanh_arg = c * (x + 0.044715 * x * x * x)
        t = np.tanh(tanh_arg)
        sech2 = 1.0 - t * t
        inner_grad = c * (1.0 + 3.0 * 0.044715 * x * x)
        return 0.5 * (1.0 + t) + 0.5 * x * sech2 * inner_grad

    @staticmethod
    def _ln_backward(
        dout: np.ndarray, x: np.ndarray, gamma: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """LayerNorm backward pass returning (dgamma, dbeta, dx)."""
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std = np.sqrt(var + EPSILON)
        x_hat = (x - mean) / std
        dgamma = np.sum(dout * x_hat, axis=0)
        dbeta = np.sum(dout, axis=0)
        dx_hat = dout * gamma
        N = float(x.shape[-1])
        dx = (
            (1.0 / N)
            / std
            * (
                N * dx_hat
                - np.sum(dx_hat, axis=-1, keepdims=True)
                - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
            )
        )
        return dgamma, dbeta, dx


# =============================================================================
# SECTION 8: PUSHDOWN AUTOMATON FOR QA EXTRACTION
# =============================================================================

STATE_IDLE = 0
STATE_CAPTURING_Q = 1
STATE_ACCUMULATING_A = 2


@dataclass(slots=True)
class Candidate:
    """A single candidate DOM node with text and feature context."""

    text: str
    node: Optional[Node]
    depth: int
    sibling_index: int
    sibling_count: int
    tag: str
    features: Optional[np.ndarray] = None


@dataclass(slots=True)
class QAPair:
    """Extracted Question-Answer pair with telemetry."""

    question: str
    answer: str
    confidence: float
    nn_prob_q: float
    nn_prob_a: float
    gate_score_q: float
    gate_score_a: float
    q_entropy: float
    a_entropy: float
    js_divergence: float
    simhash_hex: str
    url: str = ""


class PushdownExtractor:
    """
    Deterministic 3-state Pushdown Automaton for QA extraction.
    States: STATE_IDLE, STATE_CAPTURING_Q, STATE_ACCUMULATING_A
    """

    __slots__ = (
        "_feature_extractor",
        "_standardizer",
        "_model",
        "_state",
        "_q_register",
        "_q_depth",
        "_q_features",
        "_a_stack",
        "_a_depth",
        "_prev_text",
        "_prev_depth",
        "_prev_token_counts",
        "_prev_simhash",
        "_prev_tokens",
        "_output",
        "_stats",
    )

    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        standardizer: OnlineWelfordStandardizer,
        model: MicroQADetectorMLP,
    ) -> None:
        self._feature_extractor = feature_extractor
        self._standardizer = standardizer
        self._model = model
        self._state = STATE_IDLE
        self._q_register: str = ""
        self._q_depth: int = 0
        self._q_features: Optional[np.ndarray] = None
        self._a_stack: List[str] = []
        self._a_depth: int = 0
        self._prev_text: str = ""
        self._prev_depth: int = 0
        self._prev_token_counts: Optional[np.ndarray] = None
        self._prev_simhash: int = 0
        self._prev_tokens: Tuple[str, ...] = ()
        self._output: List[QAPair] = []
        self._stats = {"q_eval": 0, "a_eval": 0, "pairs": 0}

    def reset(self) -> None:
        self._state = STATE_IDLE
        self._q_register = ""
        self._q_depth = 0
        self._q_features = None
        self._a_stack = []
        self._a_depth = 0
        self._prev_text = ""
        self._prev_depth = 0
        self._prev_token_counts = None
        self._prev_simhash = 0
        self._prev_tokens = ()
        self._output = []
        self._stats = {"q_eval": 0, "a_eval": 0, "pairs": 0}

    def process_document(
        self, html: str, url: str = ""
    ) -> Tuple[List[QAPair], Dict[str, int]]:
        """Parse HTML and run the state machine; return (pairs, stats)."""
        self.reset()
        try:
            tree = HTMLParser(html)
        except Exception:
            return [], self._stats

        self._prune_tree(tree)
        candidates = self._collect_candidates(tree)
        if not candidates:
            return [], self._stats

        # Batch feature extraction
        X = self._extract_feature_matrix(candidates)
        # Standardize
        X_std = self._standardize_batch(X)
        # Batch inference
        probs = self._model.predict_proba(X_std)

        # Run state machine over candidates with their probabilities
        for idx, cand in enumerate(candidates):
            q_prob = float(probs[idx, 1])
            a_prob = float(probs[idx, 2])
            gate_q = self._question_gate_score(cand, q_prob)
            gate_a = self._answer_gate_score(cand, a_prob)
            self._transition(cand, q_prob, a_prob, gate_q, gate_a, url)

        # Flush any active register
        self._flush(url)

        # Cleanup
        try:
            del tree
        except Exception:
            pass
        return self._output, self._stats

    # ---- Pruning ----

    def _prune_tree(self, tree: HTMLParser) -> None:
        """Remove non-content subtrees."""
        for tag in PRUNE_TAGS:
            try:
                for node in tree.css(f"{tag}"):
                    node.decompose()
            except Exception:
                continue

    # ---- Candidate collection ----

    def _collect_candidates(self, tree: HTMLParser) -> List[Candidate]:
        """Traverse DOM pre-order, collecting text-bearing candidates."""
        candidates: List[Candidate] = []
        body = tree.body
        if body is None:
            return candidates

        # Pre-order traversal with explicit stack for depth tracking
        stack: List[Tuple[Node, int, int, int]] = [(body, 0, 0, 1)]
        visited = 0
        max_nodes = 50000
        while stack and visited < max_nodes:
            node, depth, sib_idx, sib_count = stack.pop()
            visited += 1
            try:
                tag = node.tag or ""
            except Exception:
                tag = ""

            # Skip wrapper divs/sections with block-level children
            if tag in ("div", "section"):
                has_block_child = False
                try:
                    for ch in node.iter(include_text=False):
                        if ch.tag in BLOCK_CHILD_TAGS:
                            has_block_child = True
                            break
                except Exception:
                    pass
                if has_block_child:
                    # Still descend into children but don't emit this node
                    self._push_children(stack, node, depth)
                    continue

            text = ""
            try:
                text = (node.text() or "").strip()
            except Exception:
                text = ""

            if text and len(text) >= 5:
                candidates.append(
                    Candidate(
                        text=text,
                        node=node,
                        depth=depth,
                        sibling_index=sib_idx,
                        sibling_count=sib_count,
                        tag=tag,
                    )
                )
            self._push_children(stack, node, depth)

        return candidates

    @staticmethod
    def _push_children(
        stack: List[Tuple[Node, int, int, int]], node: Node, depth: int
    ) -> None:
        try:
            children = list(node.iter(include_text=False))
        except Exception:
            return
        n = len(children)
        # Push in reverse so pre-order is maintained
        for i in range(n - 1, -1, -1):
            ch = children[i]
            stack.append((ch, depth + 1, i, n))

    # ---- Feature matrix extraction ----

    def _extract_feature_matrix(
        self, candidates: List[Candidate]
    ) -> np.ndarray:
        """Extract batched 64-dim features for all candidates."""
        n = len(candidates)
        X = np.zeros((n, FEATURE_DIM), dtype=np.float32)
        fe = self._feature_extractor
        for i, cand in enumerate(candidates):
            ctx = FeatureContext(
                prev_text=self._prev_text,
                prev_depth=self._prev_depth,
                prev_token_counts=self._prev_token_counts,
                prev_simhash=self._prev_simhash,
                prev_tokens=self._prev_tokens,
            )
            x = fe.extract(
                cand.text,
                cand.node,
                cand.depth,
                cand.sibling_index,
                cand.sibling_count,
                ctx,
            )
            X[i] = x
            # Update context
            self._prev_text = cand.text
            self._prev_depth = cand.depth
            self._prev_token_counts = fe._char_counts(cand.text)
            self._prev_tokens = tuple(fe._tokenize(cand.text))
            self._prev_simhash = simhash64_tokens(self._prev_tokens)
            cand.features = x
        return X

    def _standardize_batch(self, X: np.ndarray) -> np.ndarray:
        """Update Welford stats and standardize each row."""
        n = X.shape[0]
        out = np.zeros_like(X)
        for i in range(n):
            self._standardizer.update(X[i])
            out[i] = self._standardizer.transform(X[i])
        return out

    # ---- Logic gate scoring ----

    def _question_gate_score(self, cand: Candidate, nn_q: float) -> float:
        """Symbolic Boolean/fuzzy gate score for QUESTION."""
        text = cand.text
        has_qmark = ("?" in text) or ("？" in text) or ("؟" in text)
        has_interrogative = any(
            text.lstrip().lower().startswith(p) for p in INTERROGATIVE_PREFIXES
        )
        len_ok = MIN_QUESTION_LEN <= len(text) <= MAX_QUESTION_LEN
        short_enough = len(text) <= 500
        not_link_heavy = (
            cand.node is None or self._link_ratio(cand.node) < 0.35
        )

        # Crisp gates
        g1 = LogicGates.XOR(has_qmark, has_interrogative)  # exactly one strong signal
        g2 = LogicGates.OR_gate = has_qmark or has_interrogative  # actually OR
        g2 = has_qmark or has_interrogative
        g3 = LogicGates.MAJORITY_3(has_qmark, has_interrogative, len_ok)
        g4 = LogicGates.AND_fn = lambda a, b: a and b
        g4 = not_link_heavy and short_enough

        # Fuzzy combination
        f1 = 1.0 if g2 else 0.0
        f2 = 1.0 if g3 else 0.0
        f3 = 1.0 if g4 else 0.0
        fuzzy = 0.45 * f1 + 0.35 * f2 + 0.20 * f3
        # Blend with NN probability
        return float(min(1.0, 0.5 * fuzzy + 0.5 * nn_q))

    def _answer_gate_score(self, cand: Candidate, nn_a: float) -> float:
        """Symbolic Boolean/fuzzy gate score for ANSWER."""
        text = cand.text
        n = len(text)
        len_ok = MIN_ANSWER_LEN <= n <= MAX_ANSWER_LEN
        has_period = "." in text
        has_colon = ":" in text
        not_question = ("?" not in text) or (n > 120)
        longer_than_q = n >= 25
        not_link_heavy = (
            cand.node is None or self._link_ratio(cand.node) < 0.4
        )

        g1 = LogicGates.MAJORITY_3(len_ok, has_period, not_question)
        g2 = LogicGates.NAND(has_colon, not_question)
        g3 = LogicGates.IMPLIES(longer_than_q, not_link_heavy)

        fuzzy = 0.5 * (1.0 if g1 else 0.0) + 0.25 * (1.0 if g2 else 0.0) + 0.25 * (
            1.0 if g3 else 0.0
        )
        return float(min(1.0, 0.5 * fuzzy + 0.5 * nn_a))

    @staticmethod
    def _link_ratio(node: Node) -> float:
        try:
            total = max(int(node.tag_count) + 1, 1)
            links = 0
            for ch in node.iter():
                if ch.tag == "a":
                    links += 1
            return float(links) / float(total)
        except Exception:
            return 0.0

    # ---- Neuro-Symbolic Fuzzy Consensus Gate (Rule 36) ----

    @staticmethod
    def _consensus_gate(gate_score: float, nn_prob: float) -> float:
        """Fused neuro-symbolic fuzzy consensus."""
        a = LogicGates.LUKASIEWICZ_OR(0.65 * gate_score, 0.65 * nn_prob)
        xnor = LogicGates.XNOR_FUZZ(gate_score, nn_prob)
        b = min(1.0, 0.5 + 0.5 * xnor)
        return LogicGates.LUKASIEWICZ_AND(a, b)

    # ---- State machine transitions ----

    def _transition(
        self,
        cand: Candidate,
        q_prob: float,
        a_prob: float,
        gate_q: float,
        gate_a: float,
        url: str,
    ) -> None:
        s_final_q = self._consensus_gate(gate_q, q_prob)
        s_final_a = self._consensus_gate(gate_a, a_prob)
        self._stats["q_eval"] += 1
        self._stats["a_eval"] += 1

        if self._state == STATE_IDLE:
            if s_final_q > 0.60 and len(cand.text) >= MIN_QUESTION_LEN:
                self._q_register = cand.text
                self._q_depth = cand.depth
                self._q_features = cand.features
                self._state = STATE_CAPTURING_Q
                # Immediately check if this node is also answer-like (rare)
        elif self._state == STATE_CAPTURING_Q:
            # Allow question to extend if same depth and still question-like
            if (
                abs(cand.depth - self._q_depth) <= 1
                and s_final_q > 0.55
                and len(self._q_register) + len(cand.text) <= MAX_QUESTION_LEN
            ):
                self._q_register = (self._q_register + " " + cand.text).strip()
                return
            # Transition to answer accumulation
            if s_final_a > 0.50 or len(cand.text) >= MIN_ANSWER_LEN:
                self._state = STATE_ACCUMULATING_A
                self._a_stack = [cand.text]
                self._a_depth = cand.depth
            else:
                # Noise barrier: reset
                self._reset_to_idle()
        elif self._state == STATE_ACCUMULATING_A:
            # Structural boundary check
            depth_ascent = cand.depth - self._a_depth
            new_question = s_final_q > 0.65
            noise_barrier = s_final_a < 0.25 and s_final_q < 0.35

            if new_question or depth_ascent < -1 or noise_barrier:
                self._flush(url)
                if new_question:
                    self._q_register = cand.text
                    self._q_depth = cand.depth
                    self._q_features = cand.features
                    self._state = STATE_CAPTURING_Q
            else:
                # Accumulate answer
                self._append_answer_segment(cand.text)

    def _append_answer_segment(self, segment: str) -> None:
        """Append segment to A_Stack with substring dedup (Rule 42)."""
        seg = segment.strip()
        if not seg:
            return
        # Substring echo prevention
        new_stack: List[str] = []
        absorbed = False
        for existing in self._a_stack:
            if seg in existing:
                absorbed = True
                new_stack.append(existing)
            elif existing in seg:
                # seg is superset; drop existing
                continue
            else:
                new_stack.append(existing)
        if not absorbed:
            new_stack.append(seg)
        self._a_stack = new_stack
        # Enforce max length
        joined = "\n".join(self._a_stack)
        if len(joined) > MAX_ANSWER_LEN:
            self._a_stack = [joined[:MAX_ANSWER_LEN]]

    def _flush(self, url: str) -> None:
        """Flush active QA pair if valid."""
        if self._state == STATE_ACCUMULATING_A and self._a_stack:
            q = self._q_register.strip()
            a = "\n".join(self._a_stack).strip()
            if (
                MIN_QUESTION_LEN <= len(q) <= MAX_QUESTION_LEN
                and MIN_ANSWER_LEN <= len(a) <= MAX_ANSWER_LEN
            ):
                q_counts = self._feature_extractor._char_counts(q)
                a_counts = self._feature_extractor._char_counts(a)
                js_div = jensen_shannon_divergence(q_counts, a_counts)
                # Rule 22: reject high JS divergence unless override
                if js_div <= 0.985 or (
                    abs(self._a_depth - self._q_depth) <= 2
                    and len(a) >= MIN_ANSWER_LEN
                ):
                    q_ent = shannon_entropy(q_counts)
                    a_ent = shannon_entropy(a_counts)
                    # Harmonic confidence
                    s_q = self._q_features[15] if self._q_features is not None else 0.5
                    s_a = min(1.0, len(a) / 500.0)
                    conf = (
                        2.0 * s_q * s_a / (s_q + s_a + 1e-9)
                        if (s_q + s_a) > 0
                        else 0.0
                    )
                    conf = float(max(0.0, min(1.0, conf)))
                    a_tokens = self._feature_extractor._tokenize(a)
                    sh = simhash64_tokens(a_tokens)
                    pair = QAPair(
                        question=q,
                        answer=a,
                        confidence=conf,
                        nn_prob_q=float(self._q_features[15])
                        if self._q_features is not None
                        else 0.0,
                        nn_prob_a=min(1.0, len(a) / 500.0),
                        gate_score_q=float(s_q),
                        gate_score_a=float(s_a),
                        q_entropy=float(q_ent),
                        a_entropy=float(a_ent),
                        js_divergence=float(js_div),
                        simhash_hex=f"0x{sh:016x}",
                        url=url,
                    )
                    self._output.append(pair)
                    self._stats["pairs"] += 1
        self._reset_to_idle()

    def _reset_to_idle(self) -> None:
        self._state = STATE_IDLE
        self._q_register = ""
        self._q_depth = 0
        self._q_features = None
        self._a_stack = []
        self._a_depth = 0


# =============================================================================
# SECTION 9: DEDUPLICATION RING BUFFER
# =============================================================================


class Deduplicator:
    """BLAKE2b-128 exact hash set + SimHash-64 sliding ring buffer."""

    __slots__ = ("_exact_set", "_simhash_ring", "_lock")

    def __init__(self, maxlen: int = RING_BUFFER_SIZE) -> None:
        self._exact_set: Set[bytes] = set()
        self._simhash_ring: Deque[int] = deque(maxlen=maxlen)
        self._lock = asyncio.Lock()

    async def is_duplicate_async(self, question: str, answer: str) -> bool:
        async with self._lock:
            return self._is_duplicate_sync(question, answer)

    def _is_duplicate_sync(self, question: str, answer: str) -> bool:
        blob = (question + "\x00" + answer).encode("utf-8", errors="replace")
        digest = blake2b_128(blob)
        if digest in self._exact_set:
            return True
        tokens = re.findall(r"[A-Za-z0-9]+", (question + " " + answer).lower())
        sh = simhash64_tokens(tokens)
        for existing in self._simhash_ring:
            if hamming_distance_64(sh, existing) <= SIMHASH_HAMMING_THRESHOLD:
                return True
        self._exact_set.add(digest)
        self._simhash_ring.append(sh)
        # Bound exact set size
        if len(self._exact_set) > RING_BUFFER_SIZE * 4:
            # Pop arbitrary oldest via set clearing heuristic
            self._exact_set = set(list(self._exact_set)[-RING_BUFFER_SIZE :])
        return False


# =============================================================================
# SECTION 10: ASYNC NETWORK WORKER & TELEMETRY
# =============================================================================


@dataclass(slots=True)
class Telemetry:
    """Real-time high-resolution telemetry counters."""

    urls_processed: int = 0
    q_candidates_eval: int = 0
    a_candidates_eval: int = 0
    qa_pairs_emitted: int = 0
    duplicates_dropped: int = 0
    errors: int = 0
    start_time: float = field(default_factory=time.perf_counter)

    def elapsed(self) -> float:
        return max(time.perf_counter() - self.start_time, 1e-9)

    def q_per_sec(self) -> float:
        return float(self.q_candidates_eval) / self.elapsed()

    def a_per_sec(self) -> float:
        return float(self.a_candidates_eval) / self.elapsed()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "urls_processed": self.urls_processed,
            "q_candidates_eval": self.q_candidates_eval,
            "a_candidates_eval": self.a_candidates_eval,
            "qa_pairs_emitted": self.qa_pairs_emitted,
            "duplicates_dropped": self.duplicates_dropped,
            "errors": self.errors,
            "elapsed_sec": round(self.elapsed(), 3),
            "q_eval_per_sec": round(self.q_per_sec(), 1),
            "a_eval_per_sec": round(self.a_per_sec(), 1),
        }


class AsyncQAEngine:
    """Async engine combining HTTP fetching, extraction, dedup, and JSONL output."""

    __slots__ = (
        "_session",
        "_semaphore",
        "_feature_extractor",
        "_standardizer",
        "_model",
        "_dedup",
        "_telemetry",
        "_output_path",
        "_file_handle",
        "_write_lock",
        "_concurrency",
        "_max_retries",
        "_backoff_base",
    )

    def __init__(
        self,
        output_path: str,
        concurrency: int = 20,
        max_retries: int = 2,
        backoff_base: float = 0.25,
        seed: int = 0x4E45585553,
    ) -> None:
        self._output_path = output_path
        self._concurrency = concurrency
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._session: Optional[curl_requests.AsyncSession] = None
        self._semaphore = asyncio.Semaphore(concurrency)
        self._feature_extractor = FeatureExtractor(seed=seed)
        self._standardizer = OnlineWelfordStandardizer()
        self._model = MicroQADetectorMLP(seed=seed)
        self._dedup = Deduplicator()
        self._telemetry = Telemetry()
        self._file_handle: Optional[Any] = None
        self._write_lock = asyncio.Lock()

    async def start(self) -> None:
        self._session = curl_requests.AsyncSession(
            impersonate="chrome",
            max_clients=32,
        )
        os.makedirs(os.path.dirname(os.path.abspath(self._output_path)) or ".", exist_ok=True)
        self._file_handle = open(self._output_path, "ab")

    async def stop(self) -> None:
        if self._session is not None:
            try:
                await self._session.close()
            except Exception:
                pass
            self._session = None
        if self._file_handle is not None:
            try:
                self._file_handle.close()
            except Exception:
                pass
            self._file_handle = None

    async def process_url(self, url: str) -> None:
        async with self._semaphore:
            html = await self._fetch(url)
            if html is None:
                self._telemetry.errors += 1
                return
            await self._process_html(url, html)

    async def _fetch(self, url: str) -> Optional[str]:
        if self._session is None:
            return None
        attempt = 0
        while attempt <= self._max_retries:
            try:
                resp = await self._session.get(url, timeout=30)
                if resp.status_code == 200:
                    return resp.text
                if resp.status_code in (429, 503):
                    attempt += 1
                    if attempt > self._max_retries:
                        return None
                    delay = self._backoff_base * (2 ** attempt) + (
                        self._backoff_base * (0.5 + (hash(url) % 100) / 100.0)
                    )
                    await asyncio.sleep(delay)
                    continue
                return None
            except Exception:
                attempt += 1
                if attempt > self._max_retries:
                    return None
                await asyncio.sleep(self._backoff_base * (2 ** attempt))
        return None

    async def _process_html(self, url: str, html: str) -> None:
        try:
            # Offload CPU-bound work
            pairs, stats = await asyncio.to_thread(
                self._extract_sync, html, url
            )
        except Exception:
            self._telemetry.errors += 1
            return
        self._telemetry.urls_processed += 1
        self._telemetry.q_candidates_eval += stats.get("q_eval", 0)
        self._telemetry.a_candidates_eval += stats.get("a_eval", 0)

        # Dedup and serialize
        records: List[bytes] = []
        for pair in pairs:
            if await self._dedup.is_duplicate_async(pair.question, pair.answer):
                self._telemetry.duplicates_dropped += 1
                continue
            rec = {
                "instruction": pair.question,
                "output": pair.answer,
                "telemetry": {
                    "url": pair.url,
                    "confidence": round(pair.confidence, 4),
                    "nn_prob_q": round(pair.nn_prob_q, 4),
                    "nn_prob_a": round(pair.nn_prob_a, 4),
                    "gate_score_q": round(pair.gate_score_q, 4),
                    "gate_score_a": round(pair.gate_score_a, 4),
                    "q_entropy": round(pair.q_entropy, 4),
                    "a_entropy": round(pair.a_entropy, 4),
                    "js_divergence": round(pair.js_divergence, 4),
                    "simhash": pair.simhash_hex,
                },
            }
            records.append(orjson.dumps(rec) + b"\n")
        if records:
            await self._write_batch(b"".join(records), len(records))

    def _extract_sync(self, html: str, url: str) -> Tuple[List[QAPair], Dict[str, int]]:
        extractor = PushdownExtractor(
            self._feature_extractor, self._standardizer, self._model
        )
        return extractor.process_document(html, url=url)

    async def _write_batch(self, payload: bytes, count: int) -> None:
        async with self._write_lock:
            if self._file_handle is not None:
                self._file_handle.write(payload)
                self._file_handle.flush()
                self._telemetry.qa_pairs_emitted += count


# =============================================================================
# SECTION 11: SYNTHETIC BENCHMARK HARNESS
# =============================================================================


def _make_synthetic_html(n_qa: int, seed: int = 0) -> str:
    """Generate a synthetic HTML document with n_qa Q&A pairs."""
    rng = make_rng(seed)
    parts = ["<html><body><article>"]
    for i in range(n_qa):
        q = f"How does feature number {i} operate in the system?"
        a = (
            f"Feature {i} operates by combining structural analysis with "
            f"statistical modeling to produce reliable results across "
            f"multiple domains. It has been verified extensively. "
        ) * 3
        parts.append(f"<h2>{q}</h2>")
        parts.append(f"<p>{a}</p>")
    parts.append("</article></body></html>")
    return "".join(parts)


def run_benchmark(n_docs: int = 20, n_qa_per_doc: int = 30) -> Dict[str, Any]:
    """Run deterministic self-test and throughput benchmark."""
    seed = 0x4E45585553
    fe = FeatureExtractor(seed=seed)
    std = OnlineWelfordStandardizer()
    model = MicroQADetectorMLP(seed=seed)
    assert PARAMETER_BUDGET_MIN <= model.parameter_count <= PARAMETER_BUDGET_MAX

    # Warm up model
    dummy = np.random.default_rng(seed).standard_normal((64, FEATURE_DIM)).astype(np.float32)
    _ = model.predict_proba(dummy)

    t0 = time.perf_counter()
    total_q = 0
    total_a = 0
    total_pairs = 0
    for d in range(n_docs):
        html = _make_synthetic_html(n_qa_per_doc, seed=seed + d)
        extractor = PushdownExtractor(fe, std, model)
        pairs, stats = extractor.process_document(html, url=f"bench://doc{d}")
        total_q += stats.get("q_eval", 0)
        total_a += stats.get("a_eval", 0)
        total_pairs += len(pairs)
        try:
            del extractor
        except Exception:
            pass
    dt = max(time.perf_counter() - t0, 1e-9)
    return {
        "docs": n_docs,
        "qa_per_doc": n_qa_per_doc,
        "elapsed_sec": round(dt, 4),
        "q_eval_per_sec": round(total_q / dt, 1),
        "a_eval_per_sec": round(total_a / dt, 1),
        "qa_pairs_emitted": total_pairs,
        "model_params": model.parameter_count,
    }


# =============================================================================
# SECTION 12: CLI ENTRYPOINT
# =============================================================================


def _parse_cli(argv: Sequence[str]) -> Dict[str, Any]:
    """Minimal sys.argv-based CLI parser."""
    opts: Dict[str, Any] = {
        "urls": [],
        "output": "nexus_qa_output.jsonl",
        "concurrency": 20,
        "benchmark": False,
    }
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--urls":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                opts["urls"].append(argv[i])
                i += 1
            continue
        if arg == "--output" and i + 1 < len(argv):
            opts["output"] = argv[i + 1]
            i += 2
            continue
        if arg == "--concurrency" and i + 1 < len(argv):
            try:
                opts["concurrency"] = max(1, int(argv[i + 1]))
            except ValueError:
                pass
            i += 2
            continue
        if arg == "--benchmark":
            opts["benchmark"] = True
            i += 1
            continue
        i += 1
    return opts


async def _run_async(opts: Dict[str, Any]) -> None:
    engine = AsyncQAEngine(
        output_path=opts["output"],
        concurrency=opts["concurrency"],
    )
    await engine.start()
    try:
        tasks = [engine.process_url(u) for u in opts["urls"]]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        snap = engine._telemetry.snapshot()
        print(orjson.dumps(snap).decode("utf-8"))
    finally:
        await engine.stop()


def main() -> None:
    opts = _parse_cli(sys.argv[1:])
    if opts["benchmark"]:
        result = run_benchmark()
        print(orjson.dumps(result).decode("utf-8"))
        return
    if opts["urls"]:
        asyncio.run(_run_async(opts))
        return
    # Default: run self-test
    result = run_benchmark(n_docs=5, n_qa_per_doc=10)
    print(orjson.dumps(result).decode("utf-8"))


if __name__ == "__main__":
    main()
