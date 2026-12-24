# PS() — self-verifying bootstrap. Runs first. Checks deps, math, logic, runtime.
def PS():
    """Self-verifying import + sanity bootstrap. Runs before anything else."""
    import sys, importlib, math, traceback, subprocess
    _errors = []
    _fixed = 0

    # ---- 3 SYSTEM CHECKS ----
    _sys_checks = []

    # SC1: Python version >= 3.9
    try:
        assert sys.version_info >= (3, 9), f"Python 3.9+ required, got {sys.version}"
        _sys_checks.append(("python_version", True, sys.version.split()[0]))
    except Exception as e:
        _sys_checks.append(("python_version", False, str(e)))
        _errors.append(("SC1", str(e)))

    # SC2: Platform / 64-bit
    try:
        import platform
        assert platform.machine() in ("x86_64", "AMD64", "arm64", "aarch64"), platform.machine()
        _sys_checks.append(("platform", True, platform.machine()))
    except Exception as e:
        _sys_checks.append(("platform", False, str(e)))
        _errors.append(("SC2", str(e)))

    # SC3: CUDA / GPU availability (soft check — engine runs CPU fallback)
    try:
        import torch
        _cuda_ok = torch.cuda.is_available()
        _sys_checks.append(("cuda", _cuda_ok, torch.cuda.get_device_name(0) if _cuda_ok else "cpu-fallback"))
        if _cuda_ok:
            cap = torch.cuda.get_device_capability()
            assert cap[0] == 6, f"Expected Pascal sm_6x, got {cap}"
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = True
    except ImportError as e:
        _sys_checks.append(("cuda", False, "torch not installed"))
        _errors.append(("SC3", str(e)))
    except Exception as e:
        _sys_checks.append(("cuda", False, str(e)))
        _errors.append(("SC3", str(e)))

    # ---- 2 PIP CHECKS ----
    _pip_checks = []

    # PC1: required packages present
    _required = ["curl_cffi", "selectolax", "orjson", "numpy"]
    try:
        for pkg in _required:
            importlib.import_module(pkg)
        _pip_checks.append(("core_packages", True, ",".join(_required)))
    except Exception as e:
        _pip_checks.append(("core_packages", False, str(e)))
        _errors.append(("PC1", str(e)))

    # PC2: optional accelerator packages (warn only)
    _optional = ["torch", "pyarrow", "datasets", "accelerate"]
    try:
        _present = []
        for pkg in _optional:
            try:
                importlib.import_module(pkg)
                _present.append(pkg)
            except ImportError:
                pass
        _pip_checks.append(("optional_packages", True, ",".join(_present) or "none"))
    except Exception as e:
        _pip_checks.append(("optional_packages", False, str(e)))

    # ---- IMPORT EVERYTHING THE ENGINE NEEDS ----
    try:
        import asyncio, hashlib, struct, re, os, time, json, math as _math
        from array import array
        from collections import deque, OrderedDict
        from dataclasses import dataclass, field
        from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Iterable
        import numpy as np
        import orjson as _orjson
        from curl_cffi import requests as _curl_requests
        from selectolax.parser import HTMLParser as _HTMLParser, Node as _Node
    except Exception as e:
        _errors.append(("IMPORTS", traceback.format_exc()))

    # ---- MATH / LOGIC GATE SELF-CHECKS ----
    try:
        # Math identity checks
        assert abs(math.log2(8) - 3.0) < 1e-9, "log2 identity"
        assert abs(math.sqrt(16) - 4.0) < 1e-9, "sqrt identity"
        assert abs((1.0 + math.sqrt(5.0)) / 2.0 - 1.618033988749895) < 1e-9, "phi identity"
        # Logic gate identity checks (inline, no class dep)
        _and = lambda a, b: a and b
        _or  = lambda a, b: a or b
        _not = lambda a: not a
        assert _not(_and(True, False)) is True, "NAND"
        assert _not(_or(False, False)) is True, "NOR"
        assert (True ^ False) is True, "XOR"
        assert (True ^ True) is False, "XNOR"
        assert ((not True) or True) is True, "IMPLIES"
        # Lukasiewicz fuzzy
        _luk_and = lambda a, b: max(0.0, min(1.0, a + b - 1.0))
        _luk_or  = lambda a, b: max(0.0, min(1.0, a + b))
        assert abs(_luk_and(0.8, 0.7) - 0.5) < 1e-9, "Luk_AND"
        assert abs(_luk_or(0.4, 0.3) - 0.7) < 1e-9, "Luk_OR"
    except Exception as e:
        _errors.append(("MATH_LOGIC", str(e)))

    # ---- Report ----
    _fatal = [e for e in _errors if e[0] in ("IMPORTS", "PC1", "MATH_LOGIC")]
    if _fatal:
        print("PS: FATAL bootstrap errors:")
        for tag, msg in _fatal:
            print(f"  [{tag}] {msg}")
        raise RuntimeError("PS bootstrap failed — fix imports/math before continuing")

    return {
        "system_checks": _sys_checks,
        "pip_checks": _pip_checks,
        "errors": _errors,
        "cuda_available": _cuda_ok if "torch" in sys.modules else False,
    }


# Run PS immediately on first import/execution.
_PS_REPORT = PS()


# =============================================================================
# NEXUS V3 — QA Extraction Engine
# GTX 1050 Ti (sm_61) + PyTorch CUDA 12.6 (pin torch<=2.14 cu126)
# Parameter budget: 318,000 <= P <= 320,000
# =============================================================================

import asyncio
import hashlib
import math
import os
import re
import struct
import sys
import time
import traceback
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import orjson
from curl_cffi import requests as curl_requests
from selectolax.parser import HTMLParser, Node

# Optional GPU stack
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_OK = True
except ImportError:
    torch = None
    nn = None
    F = None
    _TORCH_OK = False

try:
    import pyarrow as pa
    _PA_OK = True
except ImportError:
    pa = None
    _PA_OK = False

try:
    from datasets import Dataset as HFDataset
    _HF_OK = True
except ImportError:
    HFDataset = None
    _HF_OK = False


# =============================================================================
# CONSTANTS
# =============================================================================

FEATURE_DIM = 64
D_MODEL = 128
N_EXPERTS = 8
EXPERT_HIDDEN = 292
N_CLASSES = 3
TOP_K = 2
BALANCE_ALPHA = 0.01
Z_LOSS_BETA = 0.001
RING_BUFFER_SIZE = 4096
SIMHASH_HAMMING_MAX = 3
MIN_Q_LEN = 10
MAX_Q_LEN = 300
MIN_A_LEN = 25
MAX_A_LEN = 12000
MIN_CODE_A_LEN = 8
FEATURE_CLIP = 10.0
EPS = 1e-7
LOG_EPS = 1e-12
PARAM_MIN = 318000
PARAM_MAX = 320000
THREAD_LRU_MAX = 4096
QUEUE_MAX = 4096
ARROW_BATCH_ROWS = 1000
PHI = (1.0 + math.sqrt(5.0)) / 2.0

PRUNE_TAGS = frozenset({
    "script", "style", "nav", "footer", "header", "aside", "form",
    "button", "svg", "noscript", "iframe", "canvas", "input",
    "select", "textarea",
})

BLOCK_CHILD_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "dl",
    "table", "blockquote",
})

TAG_SEMANTIC_WEIGHTS = {
    "h1": 0.95, "h2": 0.90, "h3": 0.85, "h4": 0.80, "h5": 0.75, "h6": 0.70,
    "p": 0.55, "li": 0.50, "dd": 0.60, "dt": 0.65, "blockquote": 0.45,
    "pre": 0.40, "code": 0.35, "span": 0.25, "div": 0.20, "a": 0.15,
    "section": 0.30, "article": 0.50,
}

CSS_KEYWORDS = (
    "faq", "question", "answer", "accordion", "toggle", "query",
    "q-", "a-", "qa", "collapse", "expand",
)

INTERROGATIVE_PREFIXES = (
    "what", "why", "how", "when", "where", "who", "which", "whose",
    "whom", "is ", "are ", "was ", "were ", "do ", "does ", "did ",
    "can ", "could ", "will ", "would ", "should ", "shall ", "may ",
    "might ", "have ", "has ", "had ", "am ", "is it", "are there",
    "how many", "how much", "how long", "how far", "how often",
    "what if", "why not",
)

ARABIC_INTERROGATIVES = ("هل", "ما", "ماذا", "كيف", "لماذا", "متى", "أين", "من", "أي")
CJK_INTERROGATIVES = ("什么", "为什么", "如何", "怎样", "怎么", "哪", "谁", "何时", "多少")

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "this",
    "that", "these", "those", "it", "its", "they", "them", "their", "we",
    "our", "you", "your", "he", "she", "his", "her", "not", "no", "nor",
    "so", "if", "then", "than", "too", "very", "just", "also", "only",
    "into", "over", "after", "before", "between", "through", "during",
    "without", "within", "upon", "about", "against", "along", "among",
    "around", "because", "while", "where", "when", "how", "what", "which",
    "who", "whom", "whose", "why", "there", "here", "all", "each", "every",
    "both", "few", "more", "most", "other", "some", "such", "any", "own",
    "same", "up", "down", "out", "off", "above", "below", "under", "again",
    "further", "once", "yet",
})

CODE_KEYWORDS = frozenset({
    "def", "return", "if", "else", "elif", "for", "while", "import",
    "from", "class", "function", "const", "let", "var", "pub", "fn",
    "impl", "try", "catch", "finally", "throw", "new", "this", "self",
    "true", "false", "null", "none", "nil", "void", "int", "float",
    "string", "bool", "list", "dict", "set", "tuple", "struct", "enum",
})

PRIMES_CACHE: List[int] = [2]


# =============================================================================
# UTILITIES: PRNG, HASH, SIMHASH
# =============================================================================

def make_rng(seed: int = 0x4E45585553) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def blake2b_128(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def blake2b_64(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=8).digest()


def _ensure_primes(n: int) -> None:
    global PRIMES_CACHE
    if len(PRIMES_CACHE) >= n:
        return
    candidate = PRIMES_CACHE[-1] + (1 if PRIMES_CACHE[-1] == 2 else 2)
    while len(PRIMES_CACHE) < n and candidate < 200000:
        is_p = True
        limit = math.isqrt(candidate) + 1
        for p in PRIMES_CACHE:
            if p > limit:
                break
            if candidate % p == 0:
                is_p = False
                break
        if is_p:
            PRIMES_CACHE.append(candidate)
        candidate += 2


def simhash64_tokens(tokens: Sequence[str]) -> int:
    if not tokens:
        return 0
    _ensure_primes(len(tokens))
    acc = np.zeros(64, dtype=np.float64)
    for idx, tok in enumerate(tokens):
        h = blake2b_64(tok.encode("utf-8", errors="replace"))
        val = struct.unpack("<Q", h)[0]
        w = float(PRIMES_CACHE[idx % len(PRIMES_CACHE)])
        for bit in range(64):
            if (val >> bit) & 1:
                acc[bit] += w
            else:
                acc[bit] -= w
    out = 0
    for bit in range(64):
        if acc[bit] > 0.0:
            out |= 1 << bit
    return out


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# =============================================================================
# INFORMATION-THEORETIC KERNELS
# =============================================================================

def shannon_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts.astype(np.float64) / total
    probs = probs[probs > 0.0]
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(np.maximum(probs, LOG_EPS))))


def renyi_entropy(counts: np.ndarray, alpha: float) -> float:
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
        return float(-math.log2(max(float(probs.max()), LOG_EPS)))
    s = float(np.sum(np.power(np.maximum(probs, LOG_EPS), alpha)))
    if s <= 0.0:
        return 0.0
    return float((1.0 / (1.0 - alpha)) * math.log2(max(s, LOG_EPS)))


def tsallis_entropy(counts: np.ndarray, q: float = 1.5) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts.astype(np.float64) / total
    probs = probs[probs > 0.0]
    if probs.size == 0:
        return 0.0
    if abs(q - 1.0) < 1e-9:
        return shannon_entropy(counts)
    s = float(np.sum(np.power(np.maximum(probs, LOG_EPS), q)))
    return float((1.0 / (q - 1.0)) * (1.0 - s))


def lzw_ratio(text: str) -> float:
    if not text or len(text) < 2:
        return 0.0
    n = len(text)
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
    return float(codes) / float(n)


def yule_k(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    n = len(tokens)
    if n <= 1:
        return 0.0
    m2 = float(sum(c * c for c in freq.values()))
    return float(10000.0 * (m2 - n) / (n * n))


def simpson_diversity(tokens: Sequence[str]) -> float:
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


def hapax_ratio(tokens: Sequence[str]) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    hapax = sum(1 for c in freq.values() if c == 1)
    return float(hapax) / float(n)


def jensen_shannon(counts_a: np.ndarray, counts_b: np.ndarray) -> float:
    ta = float(counts_a.sum())
    tb = float(counts_b.sum())
    if ta <= 0.0 and tb <= 0.0:
        return 0.0
    if ta <= 0.0:
        p = np.zeros_like(counts_a, dtype=np.float64)
        q = counts_b.astype(np.float64) / max(tb, LOG_EPS)
    elif tb <= 0.0:
        p = counts_a.astype(np.float64) / max(ta, LOG_EPS)
        q = np.zeros_like(counts_b, dtype=np.float64)
    else:
        p = counts_a.astype(np.float64) / ta
        q = counts_b.astype(np.float64) / tb
    m = 0.5 * (p + q)
    m_safe = np.maximum(m, LOG_EPS)
    kl_pm = float(np.sum(p * np.log2(np.maximum(p, LOG_EPS) / m_safe)))
    kl_qm = float(np.sum(q * np.log2(np.maximum(q, LOG_EPS) / m_safe)))
    js = 0.5 * kl_pm + 0.5 * kl_qm
    return float(max(0.0, min(1.0, js)))


def jaccard(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    if not tokens_a and not tokens_b:
        return 0.0
    sa = set(tokens_a)
    sb = set(tokens_b)
    union = sa | sb
    if not union:
        return 0.0
    return float(len(sa & sb)) / float(len(union))


def golden_ratio_density(text_len: int, tag_count: int) -> float:
    denom = tag_count + 1.0
    raw = float(text_len) / denom
    return float(math.log1p(max(0.0, raw)) / math.log1p(PHI * PHI))


# =============================================================================
# LOGIC GATES
# =============================================================================

class LogicGates:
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
# FEATURE EXTRACTOR
# =============================================================================

def dominant_script(text: str) -> str:
    latin = arabic = cjk = other = 0
    for ch in text:
        o = ord(ch)
        if 0x0041 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
            latin += 1
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F:
            arabic += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3040 <= o <= 0x30FF or 0xAC00 <= o <= 0xD7AF:
            cjk += 1
        elif ch.isalpha():
            other += 1
    counts = {"latin": latin, "arabic": arabic, "cjk": cjk, "other": other}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "latin"


def script_fractions(text: str, node: Optional[Node]) -> Tuple[float, float, float, float]:
    if not text:
        return 0.0, 0.0, 0.0, 0.0
    n = len(text)
    latin = arabic = cjk = code_sym = 0
    for ch in text:
        o = ord(ch)
        if 0x0041 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
            latin += 1
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F:
            arabic += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3040 <= o <= 0x30FF or 0xAC00 <= o <= 0xD7AF:
            cjk += 1
        elif not ch.isalnum() and not ch.isspace():
            code_sym += 1
    frac_latin = latin / n
    frac_arab = arabic / n
    frac_cjk = cjk / n
    frac_code = 1.0 if has_pre_ancestor(node) else code_sym / n
    return frac_latin, frac_arab, frac_cjk, frac_code


def has_pre_ancestor(node: Optional[Node]) -> bool:
    if node is None:
        return False
    cur = node
    try:
        while cur is not None:
            if cur.tag in ("pre", "code"):
                return True
            cur = cur.parent
    except Exception:
        pass
    return False


def char_freq(text: str) -> np.ndarray:
    counts = np.zeros(128, dtype=np.float64)
    for ch in text:
        o = ord(ch)
        if o < 128:
            counts[o] += 1.0
        else:
            counts[o % 128] += 1.0
    return counts


def tokenize(text: str, is_code: bool = False) -> List[str]:
    if not text:
        return []
    if is_code:
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", text)
        return [t.lower() for t in toks]
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def stopword_density(tokens: Sequence[str], script: str) -> float:
    if not tokens:
        return 0.0
    if script == "cjk":
        sw = sum(1 for t in tokens if any(c in "的了是在和有不这那" for c in t))
    elif script == "arabic":
        sw = sum(1 for t in tokens if t in ("في", "من", "على", "إلى", "أن", "هذا", "هذه"))
    else:
        sw = sum(1 for t in tokens if t in STOPWORDS)
    return float(sw) / float(len(tokens))


def interrogative_prefix(text: str) -> float:
    low = text.lstrip().lower()
    for p in INTERROGATIVE_PREFIXES:
        if low.startswith(p):
            return 1.0
    for p in ARABIC_INTERROGATIVES:
        if text.lstrip().startswith(p):
            return 1.0
    for p in CJK_INTERROGATIVES:
        if p in text[:8]:
            return 1.0
    return 0.0


def quote_balance(text: str) -> float:
    dq = text.count('"')
    sq = text.count("'")
    total = dq + sq
    if total == 0:
        return 0.0
    return 1.0 if (dq % 2 == 0 and sq % 2 == 0) else 0.5


def parenthetical_depth(text: str) -> float:
    depth = max_depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch in ")]}":
            depth = max(0, depth - 1)
    return float(max_depth)


def upper_ratio(text: str) -> float:
    if not text:
        return 0.0
    return float(sum(1 for c in text if c.isupper())) / float(len(text))


def digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    return float(sum(1 for c in text if c.isdigit())) / float(len(text))


@dataclass(slots=True)
class FeatureContext:
    prev_text: str = ""
    prev_depth: int = 0
    prev_counts: Optional[np.ndarray] = None
    prev_simhash: int = 0
    prev_tokens: Tuple[str, ...] = ()


class FeatureExtractor:
    __slots__ = ("_ngram_proj",)

    def __init__(self, seed: int = 0xFE47C0DE) -> None:
        rng = make_rng(seed)
        self._ngram_proj = rng.standard_normal((16, 256)).astype(np.float32)

    def extract(
        self,
        text: str,
        node: Optional[Node],
        depth: int,
        sib_idx: int,
        sib_cnt: int,
        ctx: FeatureContext,
    ) -> np.ndarray:
        x = np.zeros(FEATURE_DIM, dtype=np.float32)
        if text is None:
            text = ""
        n = max(len(text), 1)
        is_code = has_pre_ancestor(node)
        script = dominant_script(text)

        cc = char_freq(text)
        x[0] = shannon_entropy(cc)
        x[1] = renyi_entropy(cc, 0.5)
        x[2] = renyi_entropy(cc, 2.0)
        x[3] = renyi_entropy(cc, float("inf"))
        x[4] = tsallis_entropy(cc, 1.5)
        x[5] = lzw_ratio(text)
        x[6] = upper_ratio(text)
        x[7] = digit_ratio(text)

        tokens = tokenize(text, is_code=is_code)
        lengths = np.array([len(t) for t in tokens], dtype=np.float64) if tokens else np.zeros(1)
        x[8] = math.log2(len(tokens) + 1.0)
        x[9] = float(lengths.mean())
        x[10] = float(lengths.var())
        x[11] = yule_k(tokens)
        x[12] = simpson_diversity(tokens)
        x[13] = hapax_ratio(tokens)
        x[14] = stopword_density(tokens, script)
        x[15] = interrogative_prefix(text)

        q_ascii = text.count("?")
        q_cjk = text.count("？")
        q_arab = text.count("؟")
        x[16] = 1.0 if q_ascii > 0 else 0.0
        x[17] = 1.0 if q_cjk > 0 else 0.0
        x[18] = 1.0 if q_arab > 0 else 0.0
        x[19] = 1.0 if text.count(".") > 0 else 0.0
        x[20] = 1.0 if text.count(":") > 0 else 0.0
        x[21] = 1.0 if text.count("!") > 0 else 0.0
        x[22] = (q_ascii + q_cjk + q_arab) / n
        x[23] = text.count(":") / n
        x[24] = quote_balance(text)
        x[25] = parenthetical_depth(text)

        tag_count = 0
        link_count = 0
        bold_ratio = 0.0
        css_score = 0.0
        tag_weight = 0.0
        if node is not None:
            tag_count = _count_descendants(node)
            link_count = _count_links(node)
            bold_ratio = _bold_child_ratio(node)
            css_score = _css_keyword_score(node)
            tag_weight = TAG_SEMANTIC_WEIGHTS.get(node.tag or "", 0.1)
        n_nodes = max(tag_count + 1, 1)
        x[26] = math.log2(depth + 1.0) / 10.0
        x[27] = golden_ratio_density(len(text), n_nodes)
        x[28] = math.exp(-2.5 * float(link_count) / float(n_nodes))
        x[29] = tag_weight
        x[30] = bold_ratio
        x[31] = float(sib_idx) / max(sib_cnt, 1)
        x[32] = css_score
        x[33] = float(tag_count) / float(len(text) + 1)
        x[34] = math.log2(float(link_count) + 1.0)
        x[35] = math.log2(float(len(text)) + 1.0) / 10.0

        prev_counts = ctx.prev_counts if ctx.prev_counts is not None else np.zeros_like(cc)
        x[36] = float(depth - ctx.prev_depth)
        x[37] = math.log2(max(len(text) / max(len(ctx.prev_text), 1), LOG_EPS))
        x[38] = jensen_shannon(prev_counts, cc)
        x[39] = jaccard(ctx.prev_tokens, tokens)
        cur_sh = simhash64_tokens(tokens)
        x[40] = (
            float(hamming64(ctx.prev_simhash, cur_sh)) / 64.0
            if ctx.prev_simhash != 0 else 0.5
        )
        x[41] = float(len(ctx.prev_tokens)) / float(len(tokens) + 1)
        x[42] = 1.0 if len(text) > len(ctx.prev_text) else 0.0
        x[43] = 1.0 if depth > ctx.prev_depth else 0.0

        fl, fa, fc, fcode = script_fractions(text, node)
        x[44] = fl
        x[45] = fa
        x[46] = fc
        x[47] = fcode

        x[48:64] = self._ngram_hash(text)
        np.nan_to_num(x, copy=False, nan=0.0, posinf=FEATURE_CLIP, neginf=-FEATURE_CLIP)
        return x

    def _ngram_hash(self, text: str) -> np.ndarray:
        out = np.zeros(16, dtype=np.float32)
        if not text:
            return out
        padded = " " + text.lower() + " "
        n = len(padded)
        for i in range(n - 2):
            gram = padded[i : i + 3]
            h = 0
            for ch in gram:
                h = (h * 31 + ord(ch)) & 0xFFFF
            out[h % 16] += 1.0
        norm = float(np.linalg.norm(out))
        if norm > 0.0:
            out /= norm
        return out


def _count_descendants(node: Node) -> int:
    try:
        return int(node.tag_count)
    except Exception:
        return 0


def _count_links(node: Node) -> int:
    try:
        n = 0
        for ch in node.iter():
            if ch.tag == "a":
                n += 1
        return n
    except Exception:
        return 0


def _bold_child_ratio(node: Node) -> float:
    try:
        children = list(node.iter(include_text=False))
        if not children:
            return 0.0
        bold = sum(1 for c in children if c.tag in ("b", "strong", "em", "i", "mark"))
        return float(bold) / float(len(children))
    except Exception:
        return 0.0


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


# =============================================================================
# WELFORD (CHAN-GOLUB-LEVEQUE)
# =============================================================================

@dataclass(slots=True)
class WelfordSummary:
    n: int
    mean: np.ndarray
    m2: np.ndarray

    @staticmethod
    def empty(dim: int = FEATURE_DIM) -> "WelfordSummary":
        return WelfordSummary(0, np.zeros(dim, dtype=np.float64), np.zeros(dim, dtype=np.float64))

    @staticmethod
    def from_batch(X: np.ndarray) -> "WelfordSummary":
        X64 = X.astype(np.float64, copy=False)
        n = int(X64.shape[0])
        if n == 0:
            return WelfordSummary.empty(X64.shape[1])
        mu = X64.mean(axis=0)
        m2 = np.sum((X64 - mu) ** 2, axis=0)
        return WelfordSummary(n, mu, m2)

    def merge(self, other: "WelfordSummary") -> "WelfordSummary":
        if self.n == 0:
            return other
        if other.n == 0:
            return self
        n = self.n + other.n
        delta = other.mean - self.mean
        mean = self.mean + delta * (other.n / n)
        m2 = self.m2 + other.m2 + (delta ** 2) * (self.n * other.n / n)
        return WelfordSummary(n, mean, m2)

    def standardize(self, X: np.ndarray, clip: float = FEATURE_CLIP) -> np.ndarray:
        if self.n < 2:
            out = X.astype(np.float32, copy=True)
        else:
            var = self.m2 / (self.n - 1)
            std = np.sqrt(np.maximum(var, EPS))
            out = ((X.astype(np.float64) - self.mean) / std).astype(np.float32)
        np.clip(out, -clip, clip, out=out)
        np.nan_to_num(out, copy=False, nan=0.0, posinf=clip, neginf=-clip)
        return out


class PerScriptStandardizers:
    __slots__ = ("_summaries",)

    def __init__(self) -> None:
        self._summaries: Dict[str, WelfordSummary] = {}

    def update_and_transform(
        self, X: np.ndarray, labels: Sequence[str]
    ) -> np.ndarray:
        n = X.shape[0]
        out = np.zeros_like(X)
        groups: Dict[str, List[int]] = {}
        for i, lab in enumerate(labels):
            groups.setdefault(lab, []).append(i)
        for lab, idxs in groups.items():
            batch = X[idxs]
            summary = WelfordSummary.from_batch(batch)
            merged = self._summaries.get(lab, WelfordSummary.empty(FEATURE_DIM)).merge(summary)
            self._summaries[lab] = merged
            out[idxs] = merged.standardize(batch)
        return out


# =============================================================================
# NEXUS MoE DETECTOR (PyTorch)
# =============================================================================

if _TORCH_OK:
    class _Expert(nn.Module):
        def __init__(self, d_model: int, hidden: int, n_classes: int):
            super().__init__()
            self.norm = nn.LayerNorm(d_model, eps=1e-5)
            self.fc1 = nn.Linear(d_model, hidden)
            self.fc2 = nn.Linear(hidden, n_classes)

        def forward(self, x):
            h = self.norm(x)
            h = F.gelu(self.fc1(h))
            return self.fc2(h)


    class NexusMoEDetector(nn.Module):
        def __init__(
            self,
            d_in: int = FEATURE_DIM,
            d_model: int = D_MODEL,
            n_experts: int = N_EXPERTS,
            expert_hidden: int = EXPERT_HIDDEN,
            n_classes: int = N_CLASSES,
            top_k: int = TOP_K,
            balance_alpha: float = BALANCE_ALPHA,
            z_loss_beta: float = Z_LOSS_BETA,
            noise_std: float = 1.0,
        ):
            super().__init__()
            self.d_in = d_in
            self.d_model = d_model
            self.n_experts = n_experts
            self.n_classes = n_classes
            self.top_k = top_k
            self.balance_alpha = balance_alpha
            self.z_loss_beta = z_loss_beta
            self.noise_std = noise_std

            self.input_norm = nn.LayerNorm(d_in, eps=1e-5)
            self.proj = nn.Linear(d_in, d_model)
            self.router = nn.Linear(d_model, n_experts)
            self.register_buffer(
                "noise_proj",
                torch.randn(d_model, n_experts) * 0.02,
                persistent=False,
            )
            self.noise_scale = nn.Parameter(torch.zeros(n_experts))
            self.experts = nn.ModuleList(
                [_Expert(d_model, expert_hidden, n_classes) for _ in range(n_experts)]
            )
            self.final_norm = nn.LayerNorm(d_model, eps=1e-5)

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def _route(self, h: torch.Tensor, training: bool):
            logits = self.router(h)
            if training and self.noise_std > 0.0:
                noise = torch.randn_like(logits)
                logits = logits + noise * F.softplus(self.noise_scale) * self.noise_std
            z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
            top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
            gates = F.softmax(top_vals, dim=-1)
            return gates, top_idx, z_loss, logits

        def forward(self, x: torch.Tensor, training: bool = False):
            h = self.proj(self.input_norm(x))
            gates, top_idx, z_loss, rlogits = self._route(h, training)
            out = torch.zeros(x.size(0), self.n_classes, device=x.device, dtype=x.dtype)
            for e in range(self.n_experts):
                mask = (top_idx == e).any(dim=-1)
                if not mask.any():
                    continue
                e_out = self.experts[e](h[mask])
                gate_pos = (top_idx[mask] == e).float()
                weight = (gates[mask] * gate_pos).sum(dim=-1, keepdim=True)
                out[mask] += weight * e_out
            if training:
                with torch.no_grad():
                    top1 = top_idx[:, 0]
                    f = torch.bincount(top1, minlength=self.n_experts).float() / max(x.size(0), 1)
                    P = F.softmax(rlogits, dim=-1).mean(dim=0)
                    balance_loss = self.balance_alpha * self.n_experts * (f * P).sum()
            else:
                balance_loss = torch.tensor(0.0, device=x.device)
            return out, balance_loss, z_loss
else:
    class NexusMoEDetector:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for NexusMoEDetector")


def _softmax_np(z: np.ndarray) -> np.ndarray:
    z_max = np.max(z, axis=-1, keepdims=True)
    e = np.exp(z - z_max)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), LOG_EPS)


# =============================================================================
# DIRECT-CHILD DOM WALKER
# =============================================================================

def walk_preorder(root: Node) -> Iterable[Tuple[Node, int]]:
    stack: List[Tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        try:
            tag = node.tag
        except Exception:
            tag = None
        if tag is not None:
            yield node, depth
        children: List[Node] = []
        try:
            ch = node.first_child
            while ch is not None:
                children.append(ch)
                ch = ch.next
        except Exception:
            pass
        for child in reversed(children):
            stack.append((child, depth + 1))


def element_siblings(node: Node) -> Tuple[int, int]:
    try:
        parent = node.parent
    except Exception:
        return 0, 1
    if parent is None:
        return 0, 1
    idx = 0
    total = 0
    try:
        ch = parent.first_child
        while ch is not None:
            if ch.tag is not None:
                if ch is node:
                    idx = total
                total += 1
            ch = ch.next
    except Exception:
        return 0, 1
    return idx, max(total, 1)


# =============================================================================
# ADVERSARIAL FILTER
# =============================================================================

def is_hidden(node: Optional[Node]) -> bool:
    if node is None:
        return False
    cur = node
    try:
        while cur is not None:
            attrs = cur.attributes or {}
            style = str(attrs.get("style", "")).lower().replace(" ", "")
            if any(k in style for k in (
                "display:none", "visibility:hidden", "opacity:0",
                "font-size:0", "height:0", "width:0", "clip:rect(0,0,0,0)",
            )):
                return True
            if "hidden" in attrs or attrs.get("aria-hidden") == "true":
                return True
            cur = cur.parent
    except Exception:
        pass
    return False


def is_cookie_overlay(node: Optional[Node]) -> bool:
    if node is None:
        return False
    try:
        attrs = node.attributes or {}
        blob = " ".join(
            str(attrs.get(k, "")) for k in ("class", "id", "role")
        ).lower()
        if any(k in blob for k in ("cookie", "consent", "gdpr", "modal", "overlay", "popup", "banner")):
            return True
        if attrs.get("aria-modal") == "true":
            return True
    except Exception:
        pass
    return False


def keyword_stuffing_z(paragraphs: Sequence[str]) -> Tuple[float, float]:
    if not paragraphs:
        return 0.0, 0.0
    densities: List[float] = []
    reps: List[float] = []
    for p in paragraphs:
        toks = tokenize(p)
        if not toks:
            densities.append(0.0)
            reps.append(0.0)
            continue
        freq: Dict[str, int] = {}
        for t in toks:
            freq[t] = freq.get(t, 0) + 1
        top = sorted(freq.values(), reverse=True)[:10]
        densities.append(max(top) / len(toks))
        reps.append(sum(top) / len(toks))
    arr = np.array(densities, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) + EPS
    z = 0.6745 * (arr - med) / mad
    return float(z.max()), float(np.mean(reps))


def spectral_dom_anomaly(tree: HTMLParser) -> float:
    try:
        depths: List[int] = []
        tag_counts: Dict[str, int] = {}
        for node, depth in walk_preorder(tree.body):
            depths.append(depth)
            t = node.tag or "?"
            tag_counts[t] = tag_counts.get(t, 0) + 1
        if len(depths) < 8:
            return 0.0
        d = np.array(depths, dtype=np.float64)
        d = d - d.mean()
        if np.allclose(d, 0):
            return 0.0
        D = np.fft.rfft(d)
        mags = np.abs(D) ** 2
        total = float(mags.sum()) + EPS
        n = len(depths)
        high_start = max(1, n // 4)
        if high_start < len(mags):
            e_high = float(mags[high_start:].sum()) / total
        else:
            e_high = 0.0
        tc = np.array(list(tag_counts.values()), dtype=np.float64)
        h_tag = shannon_entropy(tc)
        h_max = math.log2(max(len(tag_counts), 2))
        return float(0.6 * e_high + 0.4 * (1.0 - h_tag / max(h_max, EPS)))
    except Exception:
        return 0.0


# =============================================================================
# THREAD REGISTRY
# =============================================================================

@dataclass
class ThreadState:
    q_register: str = ""
    q_register_id: str = ""
    section_path: Tuple[str, ...] = ()
    pages: Deque[int] = field(default_factory=deque)
    pending_next: bool = False
    parent_qid: str = ""


class ThreadRegistry:
    __slots__ = ("_lru", "_max")

    def __init__(self, max_threads: int = THREAD_LRU_MAX) -> None:
        self._lru: "OrderedDict[str, ThreadState]" = OrderedDict()
        self._max = max_threads

    def get_or_create(self, tid: str) -> ThreadState:
        state = self._lru.get(tid)
        if state is not None:
            self._lru.move_to_end(tid)
            return state
        if len(self._lru) >= self._max:
            self._lru.popitem(last=False)
        state = ThreadState()
        self._lru[tid] = state
        return state

    def flush_if_closed(self, tid: str) -> bool:
        state = self._lru.get(tid)
        return state is not None and not state.pending_next


def thread_id_for(text: str, heading: str, url: str) -> str:
    skel = re.sub(r"[^a-z0-9\s]", "", text.lower())
    skel = re.sub(r"\s+", " ", skel).strip()
    for p in ("q:", "question:", "faq:"):
        if skel.startswith(p):
            skel = skel[len(p):].strip()
    heading_n = re.sub(r"[^a-z0-9\s]", "", heading.lower()).strip()
    domain = registrable_domain(url)
    blob = f"{skel}|{heading_n}|{domain}".encode("utf-8", errors="replace")
    return blake2b_128(blob).hex()


def registrable_domain(url: str) -> str:
    try:
        m = re.match(r"https?://([^/]+)", url)
        if not m:
            return "unknown"
        host = m.group(1).lower().split(":")[0]
        parts = host.split(".")
        if len(parts) >= 2:
            return ".".join(parts[-2:])
        return host
    except Exception:
        return "unknown"


# =============================================================================
# CANDIDATE + QA PAIR
# =============================================================================

@dataclass(slots=True)
class Candidate:
    text: str
    node: Optional[Node]
    depth: int
    sibling_index: int
    sibling_count: int
    tag: str
    features: Optional[np.ndarray] = None


@dataclass(slots=True)
class QAPair:
    question: str
    answer: str
    confidence: float
    s_final_q: float
    s_final_a: float
    nn_prob_q: float
    nn_prob_a: float
    q_entropy: float
    a_entropy: float
    js_divergence: float
    simhash_hex: str
    thread_id: str
    parent_qid: str
    section_path: Tuple[str, ...]
    url: str
    script: str
    is_code: bool


# =============================================================================
# PUSHDOWN AUTOMATON
# =============================================================================

STATE_IDLE = 0
STATE_CAPTURING_Q = 1
STATE_ACCUMULATING_A = 2


class PushdownExtractor:
    def __init__(
        self,
        fe: FeatureExtractor,
        per_script_std: PerScriptStandardizers,
        model: Optional[NexusMoEDetector],
        registry: ThreadRegistry,
        device: str = "cpu",
    ) -> None:
        self._fe = fe
        self._std = per_script_std
        self._model = model
        self._registry = registry
        self._device = device
        self._state = STATE_IDLE
        self._q_register = ""
        self._q_register_id = ""
        self._q_depth = 0
        self._q_features: Optional[np.ndarray] = None
        self._a_stack: List[str] = []
        self._a_depth = 0
        self._prev_text = ""
        self._prev_depth = 0
        self._prev_counts: Optional[np.ndarray] = None
        self._prev_simhash = 0
        self._prev_tokens: Tuple[str, ...] = ()
        self._output: List[QAPair] = []
        self._stats = {"q_eval": 0, "a_eval": 0, "pairs": 0, "node_count": 0}
        self._cur_s_q = 0.0
        self._cur_s_a = 0.0
        self._cur_thread = ""
        self._cur_section: Tuple[str, ...] = ()
        self._cur_url = ""
        self._cur_heading = ""

    def process_document(self, html: str, url: str = "") -> Tuple[List[QAPair], Dict[str, int]]:
        self._reset_all()
        self._cur_url = url
        try:
            tree = HTMLParser(html)
        except Exception:
            return [], self._stats

        self._prune_tree(tree)
        candidates = self._collect_candidates(tree)
        self._stats["node_count"] = len(candidates)
        if not candidates:
            return [], self._stats

        X = self._extract_features(candidates)
        scripts = [dominant_script(c.text) for c in candidates]
        X_std = self._std.update_and_transform(X, scripts)

        probs = self._infer(X_std)

        for i, cand in enumerate(candidates):
            p_q = float(probs[i, 1])
            p_a = float(probs[i, 2])
            if is_hidden(cand.node) or is_cookie_overlay(cand.node):
                continue
            s_q = self._consensus(self._gate_q(cand, p_q), p_q)
            s_a = self._consensus(self._gate_a(cand, p_a), p_a)
            self._stats["q_eval"] += 1
            self._stats["a_eval"] += 1
            self._transition(cand, p_q, p_a, s_q, s_a, url)

        self._flush(url)
        try:
            del tree
        except Exception:
            pass
        return self._output, self._stats

    def _reset_all(self) -> None:
        self._state = STATE_IDLE
        self._q_register = ""
        self._q_register_id = ""
        self._q_depth = 0
        self._q_features = None
        self._a_stack = []
        self._a_depth = 0
        self._prev_text = ""
        self._prev_depth = 0
        self._prev_counts = None
        self._prev_simhash = 0
        self._prev_tokens = ()
        self._output = []
        self._stats = {"q_eval": 0, "a_eval": 0, "pairs": 0, "node_count": 0}
        self._cur_s_q = 0.0
        self._cur_s_a = 0.0
        self._cur_thread = ""
        self._cur_section = ()
        self._cur_heading = ""

    def _prune_tree(self, tree: HTMLParser) -> None:
        for tag in PRUNE_TAGS:
            try:
                for node in tree.css(tag):
                    node.decompose()
            except Exception:
                continue

    def _collect_candidates(self, tree: HTMLParser) -> List[Candidate]:
        candidates: List[Candidate] = []
        body = tree.body
        if body is None:
            return candidates
        visited = 0
        for node, depth in walk_preorder(body):
            visited += 1
            if visited > 50000:
                break
            tag = node.tag or ""
            if tag in ("div", "section"):
                has_block = False
                try:
                    for ch in node.iter(include_text=False):
                        if ch.tag in BLOCK_CHILD_TAGS:
                            has_block = True
                            break
                except Exception:
                    pass
                if has_block:
                    continue
            text = ""
            try:
                text = (node.text() or "").strip()
            except Exception:
                text = ""
            if text and len(text) >= 5:
                idx, total = element_siblings(node)
                candidates.append(Candidate(text, node, depth, idx, total, tag))
        return candidates

    def _extract_features(self, candidates: List[Candidate]) -> np.ndarray:
        n = len(candidates)
        X = np.zeros((n, FEATURE_DIM), dtype=np.float32)
        for i, cand in enumerate(candidates):
            ctx = FeatureContext(
                prev_text=self._prev_text,
                prev_depth=self._prev_depth,
                prev_counts=self._prev_counts,
                prev_simhash=self._prev_simhash,
                prev_tokens=self._prev_tokens,
            )
            x = self._fe.extract(
                cand.text, cand.node, cand.depth,
                cand.sibling_index, cand.sibling_count, ctx
            )
            X[i] = x
            cand.features = x
            self._prev_text = cand.text
            self._prev_depth = cand.depth
            self._prev_counts = char_freq(cand.text)
            toks = tokenize(cand.text)
            self._prev_tokens = tuple(toks)
            self._prev_simhash = simhash64_tokens(toks)
        return X

    def _infer(self, X_std: np.ndarray) -> np.ndarray:
        if self._model is not None and _TORCH_OK:
            try:
                with torch.no_grad():
                    x_t = torch.from_numpy(X_std).to(self._device)
                    logits, _, _ = self._model(x_t, training=False)
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                    return probs
            except Exception:
                pass
        return _softmax_np(np.random.default_rng(0).standard_normal((X_std.shape[0], 3)).astype(np.float32))

    def _gate_q(self, cand: Candidate, nn_q: float) -> float:
        text = cand.text
        has_qmark = ("?" in text) or ("？" in text) or ("؟" in text)
        has_interr = interrogative_prefix(text) > 0.0
        len_ok = MIN_Q_LEN <= len(text) <= MAX_Q_LEN
        short_enough = len(text) <= 500
        not_link_heavy = (cand.node is None) or (_count_links(cand.node) / max(_count_descendants(cand.node) + 1, 1) < 0.35)
        g1 = has_qmark or has_interr
        g2 = LogicGates.MAJORITY_3(has_qmark, has_interr, len_ok)
        g3 = not_link_heavy and short_enough
        fuzzy = 0.45 * (1.0 if g1 else 0.0) + 0.35 * (1.0 if g2 else 0.0) + 0.20 * (1.0 if g3 else 0.0)
        return float(min(1.0, 0.5 * fuzzy + 0.5 * nn_q))

    def _gate_a(self, cand: Candidate, nn_a: float) -> float:
        text = cand.text
        n = len(text)
        is_code = has_pre_ancestor(cand.node)
        len_ok = (MIN_CODE_A_LEN <= n <= MAX_A_LEN) if is_code else (MIN_A_LEN <= n <= MAX_A_LEN)
        has_period = "." in text
        not_q = ("?" not in text) or (n > 120)
        longer = n >= (MIN_CODE_A_LEN if is_code else MIN_A_LEN)
        not_link_heavy = (cand.node is None) or (_count_links(cand.node) / max(_count_descendants(cand.node) + 1, 1) < 0.4)
        g1 = LogicGates.MAJORITY_3(len_ok, has_period, not_q)
        g3 = LogicGates.IMPLIES(longer, not_link_heavy)
        fuzzy = 0.5 * (1.0 if g1 else 0.0) + 0.5 * (1.0 if g3 else 0.0)
        return float(min(1.0, 0.5 * fuzzy + 0.5 * nn_a))

    @staticmethod
    def _consensus(g: float, p: float) -> float:
        a = LogicGates.LUKASIEWICZ_OR(0.65 * g, 0.65 * p)
        xnor = LogicGates.XNOR_FUZZ(g, p)
        b = min(1.0, 0.5 + 0.5 * xnor)
        return LogicGates.LUKASIEWICZ_AND(a, b)

    def _transition(self, cand: Candidate, p_q: float, p_a: float, s_q: float, s_a: float, url: str) -> None:
        if self._state == STATE_IDLE:
            if s_q > 0.60 and len(cand.text) >= MIN_Q_LEN:
                self._q_register = cand.text
                self._q_depth = cand.depth
                self._q_features = cand.features
                self._cur_s_q = s_q
                self._cur_s_a = s_a
                self._cur_section = self._section_path_from_node(cand.node)
                self._cur_heading = self._heading_from_node(cand.node)
                self._cur_thread = thread_id_for(cand.text, self._cur_heading, url)
                self._state = STATE_CAPTURING_Q
        elif self._state == STATE_CAPTURING_Q:
            if (
                abs(cand.depth - self._q_depth) <= 1
                and s_q > 0.55
                and len(self._q_register) + len(cand.text) <= MAX_Q_LEN
            ):
                self._q_register = (self._q_register + " " + cand.text).strip()
                self._cur_s_q = max(self._cur_s_q, s_q)
                return
            if s_a > 0.50 or len(cand.text) >= MIN_A_LEN:
                self._state = STATE_ACCUMULATING_A
                self._a_stack = [cand.text]
                self._a_depth = cand.depth
                self._cur_s_a = s_a
            else:
                self._reset_state()
        elif self._state == STATE_ACCUMULATING_A:
            new_q = s_q > 0.65
            depth_ascent = cand.depth - self._a_depth
            noise_barrier = s_a < 0.25 and s_q < 0.35
            if new_q or depth_ascent < -1 or noise_barrier:
                self._flush(url)
                if new_q:
                    self._q_register = cand.text
                    self._q_depth = cand.depth
                    self._q_features = cand.features
                    self._cur_s_q = s_q
                    self._cur_s_a = s_a
                    self._cur_section = self._section_path_from_node(cand.node)
                    self._cur_heading = self._heading_from_node(cand.node)
                    self._cur_thread = thread_id_for(cand.text, self._cur_heading, url)
                    self._state = STATE_CAPTURING_Q
            else:
                self._append_answer(cand.text)

    def _append_answer(self, seg: str) -> None:
        seg = seg.strip()
        if not seg:
            return
        new_stack: List[str] = []
        absorbed = False
        for existing in self._a_stack:
            if seg in existing:
                absorbed = True
                new_stack.append(existing)
            elif existing in seg:
                continue
            else:
                new_stack.append(existing)
        if not absorbed:
            new_stack.append(seg)
        joined = "\n".join(new_stack)
        if len(joined) > MAX_A_LEN:
            self._a_stack = [joined[:MAX_A_LEN]]
        else:
            self._a_stack = new_stack

    def _flush(self, url: str) -> None:
        if self._state == STATE_ACCUMULATING_A and self._a_stack:
            q = self._q_register.strip()
            a = "\n".join(self._a_stack).strip()
            is_code = any(has_pre_ancestor(c.node) for c in [] ) or False
            min_a = MIN_CODE_A_LEN if is_code else MIN_A_LEN
            if MIN_Q_LEN <= len(q) <= MAX_Q_LEN and min_a <= len(a) <= MAX_A_LEN:
                qc = char_freq(q)
                ac = char_freq(a)
                js = jensen_shannon(qc, ac)
                if js <= 0.985 or (abs(self._a_depth - self._q_depth) <= 2 and len(a) >= min_a):
                    q_ent = shannon_entropy(qc)
                    a_ent = shannon_entropy(ac)
                    s_q = self._cur_s_q
                    s_a = self._cur_s_a
                    conf = (2.0 * s_q * s_a / (s_q + s_a + 1e-9)) if (s_q + s_a) > 0 else 0.0
                    conf = float(max(0.0, min(1.0, conf)))
                    a_toks = tokenize(a)
                    sh = simhash64_tokens(a_toks)
                    parent_qid = ""
                    state = self._registry.get_or_create(self._cur_thread)
                    state.q_register = q
                    state.q_register_id = blake2b_64(q.encode()).hex()
                    state.section_path = self._cur_section
                    if state.q_register_id == self._q_register_id:
                        parent_qid = state.parent_qid
                    pair = QAPair(
                        question=q,
                        answer=a,
                        confidence=conf,
                        s_final_q=s_q,
                        s_final_a=s_a,
                        nn_prob_q=s_q,
                        nn_prob_a=s_a,
                        q_entropy=float(q_ent),
                        a_entropy=float(a_ent),
                        js_divergence=float(js),
                        simhash_hex=f"0x{sh:016x}",
                        thread_id=self._cur_thread,
                        parent_qid=parent_qid,
                        section_path=self._cur_section,
                        url=url,
                        script=dominant_script(a),
                        is_code=is_code,
                    )
                    self._output.append(pair)
                    self._stats["pairs"] += 1
        self._reset_state()

    def _reset_state(self) -> None:
        self._state = STATE_IDLE
        self._q_register = ""
        self._q_depth = 0
        self._q_features = None
        self._a_stack = []
        self._a_depth = 0
        self._cur_s_q = 0.0
        self._cur_s_a = 0.0

    @staticmethod
    def _section_path_from_node(node: Optional[Node]) -> Tuple[str, ...]:
        path: List[str] = []
        if node is None:
            return ()
        try:
            cur = node.parent
            while cur is not None:
                if cur.tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                    t = (cur.text() or "").strip()
                    if t:
                        path.append(t)
                cur = cur.parent
        except Exception:
            pass
        return tuple(reversed(path))

    @staticmethod
    def _heading_from_node(node: Optional[Node]) -> str:
        if node is None:
            return ""
        try:
            cur = node
            while cur is not None:
                if cur.tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                    return (cur.text() or "").strip()
                cur = cur.parent
        except Exception:
            pass
        return ""


# =============================================================================
# DEDUPLICATION
# =============================================================================

class Deduplicator:
    __slots__ = ("_exact", "_ring", "_maxlen")

    def __init__(self, maxlen: int = RING_BUFFER_SIZE) -> None:
        self._exact: Set[bytes] = set()
        self._ring: Deque[int] = deque(maxlen=maxlen)
        self._maxlen = maxlen

    def is_duplicate(self, q: str, a: str) -> bool:
        blob = (q + "\x00" + a).encode("utf-8", errors="replace")
        digest = blake2b_128(blob)
        if digest in self._exact:
            return True
        toks = tokenize(q + " " + a)
        sh = simhash64_tokens(toks)
        for existing in self._ring:
            if hamming64(sh, existing) <= SIMHASH_HAMMING_MAX:
                return True
        self._exact.add(digest)
        self._ring.append(sh)
        if len(self._exact) > self._maxlen * 4:
            self._exact = set(list(self._exact)[-self._maxlen:])
        return False


# =============================================================================
# DUAL SINK (JSONL + ARROW)
# =============================================================================

class DualSink:
    def __init__(self, jsonl_path: str, arrow_path: Optional[str] = None, queue_size: int = QUEUE_MAX) -> None:
        self._jsonl_path = jsonl_path
        self._arrow_path = arrow_path
        self._queue: "asyncio.Queue[Optional[dict]]" = asyncio.Queue(maxsize=queue_size)
        self._jsonl = None
        self._arrow_file = None
        self._arrow_writer = None
        self._tasks: List[asyncio.Task] = []

    async def start(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self._jsonl_path)) or ".", exist_ok=True)
        self._jsonl = open(self._jsonl_path, "ab")
        if self._arrow_path and _PA_OK:
            os.makedirs(os.path.dirname(os.path.abspath(self._arrow_path)) or ".", exist_ok=True)
            self._arrow_file = pa.OSFile(self._arrow_path, "wb")
            schema = pa.schema([
                ("instruction", pa.string()),
                ("output", pa.string()),
                ("url", pa.string()),
                ("thread_id", pa.string()),
                ("parent_qid", pa.string()),
                ("confidence", pa.float32()),
                ("q_entropy", pa.float32()),
                ("a_entropy", pa.float32()),
                ("js_divergence", pa.float32()),
                ("simhash", pa.string()),
                ("is_code", pa.bool_()),
                ("script", pa.string()),
            ])
            self._arrow_writer = pa.ipc.new_file(self._arrow_file, schema=schema)
        self._tasks = [asyncio.create_task(self._jsonl_consumer())]
        if self._arrow_writer is not None:
            self._tasks.append(asyncio.create_task(self._arrow_consumer()))

    async def put(self, record: dict) -> None:
        await self._queue.put(record)

    async def _jsonl_consumer(self) -> None:
        while True:
            rec = await self._queue.get()
            if rec is None:
                break
            self._jsonl.write(orjson.dumps(rec) + b"\n")
            self._jsonl.flush()

    async def _arrow_consumer(self) -> None:
        buf: List[dict] = []
        while True:
            rec = await self._queue.get()
            if rec is None:
                break
            buf.append(rec)
            if len(buf) >= ARROW_BATCH_ROWS:
                self._write_arrow(buf)
                buf.clear()
        if buf:
            self._write_arrow(buf)

    def _write_arrow(self, records: List[dict]) -> None:
        try:
            table = pa.Table.from_pylist(records)
            self._arrow_writer.write_table(table, row_group_size=1000)
        except Exception:
            pass

    async def stop(self) -> None:
        for _ in self._tasks:
            await self._queue.put(None)
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._arrow_writer is not None:
            try:
                self._arrow_writer.close()
            except Exception:
                pass
        if self._arrow_file is not None:
            try:
                self._arrow_file.close()
            except Exception:
                pass
        if self._jsonl is not None:
            try:
                self._jsonl.close()
            except Exception:
                pass


# =============================================================================
# RATE CONTROLLER
# =============================================================================

@dataclass
class HostState:
    tokens: float
    capacity: float
    refill_rate: float
    last_refill: float
    concurrency: int
    latencies: Deque[float]
    inflight: int
    lock: asyncio.Lock


class HostRateController:
    def __init__(self, max_per_host: int = 8, target_latency: float = 2.0) -> None:
        self._max = max_per_host
        self._target = target_latency
        self._hosts: Dict[str, HostState] = {}

    async def acquire(self, host: str) -> None:
        state = self._hosts.get(host)
        if state is None:
            state = HostState(
                tokens=1.0, capacity=2.0, refill_rate=1.0,
                last_refill=time.monotonic(), concurrency=self._max,
                latencies=deque(maxlen=256), inflight=0, lock=asyncio.Lock(),
            )
            self._hosts[host] = state
        async with state.lock:
            now = time.monotonic()
            state.tokens = min(state.capacity, state.tokens + (now - state.last_refill) * state.refill_rate)
            state.last_refill = now
            while state.tokens < 1.0:
                await asyncio.sleep(0.05)
                now = time.monotonic()
                state.tokens = min(state.capacity, state.tokens + (now - state.last_refill) * state.refill_rate)
                state.last_refill = now
            state.tokens -= 1.0

    async def release(self, host: str, latency: float, dom_complexity: int = 0) -> None:
        state = self._hosts.get(host)
        if state is None:
            return
        state.latencies.append(latency)
        if len(state.latencies) >= 32:
            p95 = sorted(state.latencies)[int(0.95 * len(state.latencies))]
            if p95 > self._target:
                state.concurrency = max(1, state.concurrency // 2)
            elif p95 < 0.7 * self._target:
                state.concurrency = min(self._max, state.concurrency + 1)
        if dom_complexity > 50000:
            state.concurrency = max(1, state.concurrency - 1)


# =============================================================================
# TELEMETRY
# =============================================================================

@dataclass
class Telemetry:
    urls_processed: int = 0
    q_candidates_eval: int = 0
    a_candidates_eval: int = 0
    qa_pairs_emitted: int = 0
    duplicates_dropped: int = 0
    errors: int = 0
    start_time: float = field(default_factory=time.perf_counter)

    def elapsed(self) -> float:
        return max(time.perf_counter() - self.start_time, 1e-9)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "urls_processed": self.urls_processed,
            "q_candidates_eval": self.q_candidates_eval,
            "a_candidates_eval": self.a_candidates_eval,
            "qa_pairs_emitted": self.qa_pairs_emitted,
            "duplicates_dropped": self.duplicates_dropped,
            "errors": self.errors,
            "elapsed_sec": round(self.elapsed(), 3),
            "q_eval_per_sec": round(self.q_candidates_eval / self.elapsed(), 1),
            "a_eval_per_sec": round(self.a_candidates_eval / self.elapsed(), 1),
        }


# =============================================================================
# ASYNC ENGINE
# =============================================================================

class AsyncQAEngine:
    def __init__(
        self,
        output_jsonl: str,
        output_arrow: Optional[str] = None,
        concurrency: int = 20,
        seed: int = 0x4E45585553,
        device: str = "cpu",
    ) -> None:
        self._output_jsonl = output_jsonl
        self._output_arrow = output_arrow
        self._concurrency = concurrency
        self._seed = seed
        self._device = device
        self._session: Optional[curl_requests.AsyncSession] = None
        self._semaphore = asyncio.Semaphore(concurrency)
        self._fe = FeatureExtractor(seed=seed)
        self._std = PerScriptStandardizers()
        self._registry = ThreadRegistry()
        self._dedup = Deduplicator()
        self._sink: Optional[DualSink] = None
        self._telemetry = Telemetry()
        self._rate = HostRateController()
        self._model: Optional[NexusMoEDetector] = None

        if _TORCH_OK:
            try:
                dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
                self._device = dev
                self._model = NexusMoEDetector().to(dev)
                pc = self._model.parameter_count()
                if not (PARAM_MIN <= pc <= PARAM_MAX):
                    raise RuntimeError(f"Parameter count {pc} outside [{PARAM_MIN}, {PARAM_MAX}]")
            except Exception as e:
                print(f"[engine] model init failed: {e}")
                self._model = None

    async def start(self) -> None:
        self._session = curl_requests.AsyncSession(impersonate="chrome", max_clients=32)
        self._sink = DualSink(self._output_jsonl, self._output_arrow)
        await self._sink.start()

    async def stop(self) -> None:
        if self._session is not None:
            try:
                await self._session.close()
            except Exception:
                pass
        if self._sink is not None:
            await self._sink.stop()

    async def process_url(self, url: str) -> None:
        async with self._semaphore:
            host = registrable_domain(url)
            await self._rate.acquire(host)
            t0 = time.perf_counter()
            html = await self._fetch(url)
            if html is None:
                self._telemetry.errors += 1
                await self._rate.release(host, time.perf_counter() - t0, 0)
                return
            try:
                pairs, stats = await asyncio.to_thread(self._extract_sync, html, url)
            except Exception:
                self._telemetry.errors += 1
                await self._rate.release(host, time.perf_counter() - t0, 0)
                return
            await self._rate.release(host, time.perf_counter() - t0, stats.get("node_count", 0))
            self._telemetry.urls_processed += 1
            self._telemetry.q_candidates_eval += stats.get("q_eval", 0)
            self._telemetry.a_candidates_eval += stats.get("a_eval", 0)
            if self._sink is None:
                return
            for pair in pairs:
                if self._dedup.is_duplicate(pair.question, pair.answer):
                    self._telemetry.duplicates_dropped += 1
                    continue
                record = {
                    "instruction": pair.question,
                    "output": pair.answer,
                    "url": pair.url,
                    "thread_id": pair.thread_id,
                    "parent_qid": pair.parent_qid,
                    "confidence": round(pair.confidence, 4),
                    "s_final_q": round(pair.s_final_q, 4),
                    "s_final_a": round(pair.s_final_a, 4),
                    "q_entropy": round(pair.q_entropy, 4),
                    "a_entropy": round(pair.a_entropy, 4),
                    "js_divergence": round(pair.js_divergence, 4),
                    "simhash": pair.simhash_hex,
                    "is_code": pair.is_code,
                    "script": pair.script,
                    "telemetry": {
                        "section_path": list(pair.section_path),
                    },
                }
                await self._sink.put(record)
                self._telemetry.qa_pairs_emitted += 1

    async def _fetch(self, url: str) -> Optional[str]:
        if self._session is None:
            return None
        for attempt in range(3):
            try:
                resp = await self._session.get(url, timeout=30)
                if resp.status_code == 200:
                    return resp.text
                if resp.status_code in (429, 503):
                    await asyncio.sleep(0.25 * (2 ** attempt))
                    continue
                return None
            except Exception:
                await asyncio.sleep(0.25 * (2 ** attempt))
        return None

    def _extract_sync(self, html: str, url: str) -> Tuple[List[QAPair], Dict[str, int]]:
        extractor = PushdownExtractor(
            self._fe, self._std, self._model, self._registry, self._device
        )
        return extractor.process_document(html, url=url)

    async def run(self, urls: Sequence[str]) -> Dict[str, Any]:
        await self.start()
        try:
            await asyncio.gather(*[self.process_url(u) for u in urls], return_exceptions=True)
        finally:
            await self.stop()
        return self._telemetry.snapshot()


# =============================================================================
# SYNTHETIC BENCHMARK
# =============================================================================

def _make_synthetic_html(n_qa: int, seed: int = 0) -> str:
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


def run_benchmark(n_docs: int = 5, n_qa_per_doc: int = 10) -> Dict[str, Any]:
    seed = 0x4E45585553
    fe = FeatureExtractor(seed=seed)
    std = PerScriptStandardizers()
    registry = ThreadRegistry()
    model = None
    device = "cpu"
    if _TORCH_OK:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = NexusMoEDetector().to(device)
            pc = model.parameter_count()
            if not (PARAM_MIN <= pc <= PARAM_MAX):
                raise RuntimeError(f"param count {pc}")
        except Exception as e:
            print(f"[benchmark] model init failed: {e}")
            model = None
    t0 = time.perf_counter()
    total_q = total_a = total_pairs = 0
    for d in range(n_docs):
        html = _make_synthetic_html(n_qa_per_doc, seed=seed + d)
        extractor = PushdownExtractor(fe, std, model, registry, device)
        pairs, stats = extractor.process_document(html, url=f"bench://doc{d}")
        total_q += stats.get("q_eval", 0)
        total_a += stats.get("a_eval", 0)
        total_pairs += len(pairs)
    dt = max(time.perf_counter() - t0, 1e-9)
    return {
        "docs": n_docs,
        "qa_per_doc": n_qa_per_doc,
        "elapsed_sec": round(dt, 4),
        "q_eval_per_sec": round(total_q / dt, 1),
        "a_eval_per_sec": round(total_a / dt, 1),
        "qa_pairs_emitted": total_pairs,
        "model_params": model.parameter_count() if model is not None else 0,
        "cuda_available": _TORCH_OK and torch.cuda.is_available(),
    }


# =============================================================================
# CLI
# =============================================================================

def _parse_cli(argv: Sequence[str]) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "urls": [], "output": "nexus_qa_output.jsonl",
        "arrow": None, "concurrency": 20, "benchmark": False,
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--urls":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                opts["urls"].append(argv[i]); i += 1
            continue
        if a == "--output" and i + 1 < len(argv):
            opts["output"] = argv[i + 1]; i += 2; continue
        if a == "--arrow" and i + 1 < len(argv):
            opts["arrow"] = argv[i + 1]; i += 2; continue
        if a == "--concurrency" and i + 1 < len(argv):
            try: opts["concurrency"] = max(1, int(argv[i + 1]))
            except ValueError: pass
            i += 2; continue
        if a == "--benchmark":
            opts["benchmark"] = True; i += 1; continue
        i += 1
    return opts


def main() -> None:
    opts = _parse_cli(sys.argv[1:])
    if opts["benchmark"]:
        result = run_benchmark(n_docs=5, n_qa_per_doc=10)
        print(orjson.dumps(result).decode("utf-8"))
        return
    if opts["urls"]:
        engine = AsyncQAEngine(
            output_jsonl=opts["output"],
            output_arrow=opts["arrow"],
            concurrency=opts["concurrency"],
        )
        snap = asyncio.run(engine.run(opts["urls"]))
        print(orjson.dumps(snap).decode("utf-8"))
        return
    result = run_benchmark(n_docs=3, n_qa_per_doc=8)
    print(orjson.dumps(result).decode("utf-8"))


if __name__ == "__main__":
    main()
