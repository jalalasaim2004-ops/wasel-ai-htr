"""Wasel AI Phase 2 — Arabic-Aware Candidate Generation Engine.

Pure Python Standard Library implementation providing:
  - Strict separation of surface Arabic text and retrieval-only lookup keys
  - Trie-based vocabulary indexing for fast prefix / exact key lookup
  - Confusion-weighted edit distance (dot confusion, shape confusion, hamza, transposition)
  - Character-level n-gram similarity blending
  - Top-K candidate ranking with confidence-based Abstention
  - Zero-retraining vocabulary expansion (add_entry / reload)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

APPROVED_INVISIBLE_RE = re.compile(r"[\uFEFF\u200B-\u200F\u061C\u202A-\u202E\u2066-\u2069]")
WHITESPACE_RE = re.compile(r"\s+")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
LOOKUP_TRANSLATION = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ة": "ه",
    "ى": "ي",
})

# Low substitution costs for realistic Arabic Air-Writing / Handwriting confusions.
DOT_CONFUSION_GROUPS = [
    {"ب", "ت", "ث", "ن", "ي"},
    {"ج", "ح", "خ"},
    {"د", "ذ"},
    {"ر", "ز"},
    {"س", "ش"},
    {"ص", "ض"},
    {"ط", "ظ"},
    {"ع", "غ"},
    {"ف", "ق"},
    {"ه", "ة"},
]

SHAPE_CONFUSION_PAIRS = [
    ("ا", "ل"),
    ("د", "ر"),
    ("د", "و"),
    ("ر", "و"),
    ("م", "ه"),
    ("ح", "ع"),
    ("س", "ص"),
    ("ب", "ي"),
    ("ك", "ل"),
    ("ط", "ص"),
]

HAMZA_GROUP = {"ء", "أ", "إ", "آ", "ٱ", "ؤ", "ئ", "ا"}


def preserve_surface(text: str) -> str:
    """Clean approved invisible characters and extra spaces while preserving Arabic orthography."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return WHITESPACE_RE.sub(" ", APPROVED_INVISIBLE_RE.sub("", text)).strip()


def make_lookup_key(text: str) -> str:
    """Produce a retrieval-only normalized key (NEVER returned as final corrected text)."""
    surf = preserve_surface(text)
    if not surf:
        return ""
    return DIACRITICS_RE.sub("", surf.replace("\u0640", "")).translate(LOOKUP_TRANSLATION)


def _build_confusion_costs() -> Dict[Tuple[str, str], float]:
    costs: Dict[Tuple[str, str], float] = {}
    for grp in DOT_CONFUSION_GROUPS:
        for a in grp:
            for b in grp:
                if a != b:
                    costs[(a, b)] = 0.35
    for a, b in SHAPE_CONFUSION_PAIRS:
        costs[(a, b)] = min(costs.get((a, b), 1.0), 0.50)
        costs[(b, a)] = min(costs.get((b, a), 1.0), 0.50)
    for a in HAMZA_GROUP:
        for b in HAMZA_GROUP:
            if a != b:
                costs[(a, b)] = min(costs.get((a, b), 1.0), 0.25)
    return costs


CONFUSION_COSTS: Dict[Tuple[str, str], float] = _build_confusion_costs()


def substitution_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return CONFUSION_COSTS.get((a, b), 1.0)


def confusion_weighted_edit_distance(source: str, target: str) -> float:
    """Damerau-Levenshtein style distance weighted by Arabic dot/shape confusion costs."""
    if source == target:
        return 0.0
    n, m = len(source), len(target)
    if n == 0:
        return float(m)
    if m == 0:
        return float(n)

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
    for j in range(1, m + 1):
        dp[0][j] = float(j)

    for i in range(1, n + 1):
        sc = source[i - 1]
        for j in range(1, m + 1):
            tc = target[j - 1]
            sub = dp[i - 1][j - 1] + substitution_cost(sc, tc)
            ins = dp[i][j - 1] + 1.0
            dele = dp[i - 1][j] + 1.0
            best = min(sub, ins, dele)
            # Adjacent transposition cost (common in handwriting / sensor ordering)
            if i > 1 and j > 1 and sc == target[j - 2] and source[i - 2] == tc:
                best = min(best, dp[i - 2][j - 2] + 0.60)
            dp[i][j] = best

    return round(dp[n][m], 4)


def char_bigram_similarity(a: str, b: str) -> float:
    """Jaccard similarity over character bigrams (handles short Arabic words gracefully)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) < 2 or len(b) < 2:
        return 1.0 if a == b else 0.0
    ga = {a[i:i + 2] for i in range(len(a) - 1)}
    gb = {b[i:i + 2] for i in range(len(b) - 1)}
    inter = len(ga & gb)
    union = len(ga | gb)
    return inter / union if union else 0.0


class _TrieNode:
    __slots__ = ("children", "entry_indices")

    def __init__(self) -> None:
        self.children: Dict[str, _TrieNode] = {}
        self.entry_indices: List[int] = []


class VocabTrie:
    """Compact Trie indexed by Arabic retrieval keys for fast exact and prefix search."""

    def __init__(self) -> None:
        self.root = _TrieNode()

    def insert(self, key: str, entry_index: int) -> None:
        node = self.root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        node.entry_indices.append(entry_index)

    def search_exact(self, key: str) -> List[int]:
        node = self.root
        for ch in key:
            node = node.children.get(ch)
            if node is None:
                return []
        return list(node.entry_indices)

    def search_prefix(self, prefix: str, limit: int = 50) -> List[int]:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return []
        out: List[int] = []
        stack = [node]
        while stack and len(out) < limit:
            curr = stack.pop()
            out.extend(curr.entry_indices)
            for child in curr.children.values():
                stack.append(child)
        return out[:limit]


class ArabicCandidateGenerator:
    """Closed-vocabulary Top-K Arabic candidate generator with Abstention."""

    def __init__(
        self,
        entries: Optional[List[Dict[str, object]]] = None,
        source_path: Optional[Path] = None,
        abstain_threshold: float = 0.50,
    ) -> None:
        self.source_path = Path(source_path) if source_path is not None else None
        self.abstain_threshold = abstain_threshold
        self.entries: List[Dict[str, object]] = []
        self.keys: List[str] = []
        self.trie = VocabTrie()
        if entries:
            for e in entries:
                self.add_entry(e)

    def add_entry(self, entry: Dict[str, object]) -> None:
        expr = preserve_surface(str(entry.get("expression", "")))
        if not expr:
            return
        idx = len(self.entries)
        key = make_lookup_key(expr)
        normalized_entry = {
            "id": str(entry.get("id", f"v_{idx:04d}")),
            "expression": expr,
            "dialect": str(entry.get("dialect", "MSA")),
            "category": str(entry.get("category", "general")),
            "priority": float(entry.get("priority", 1.0)),
            "verified_by_native": bool(entry.get("verified_by_native", True)),
        }
        self.entries.append(normalized_entry)
        self.keys.append(key)
        self.trie.insert(key, idx)

    @classmethod
    def from_json(cls, path: Path, abstain_threshold: float = 0.50) -> "ArabicCandidateGenerator":
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        entries = payload.get("entries", [])
        return cls(entries=entries, source_path=p, abstain_threshold=abstain_threshold)

    def reload(self) -> None:
        if self.source_path is None or not self.source_path.exists():
            return
        fresh = self.from_json(self.source_path, abstain_threshold=self.abstain_threshold)
        self.entries = fresh.entries
        self.keys = fresh.keys
        self.trie = fresh.trie

    def generate(self, raw_text: str, k: int = 3, max_distance: float = 3.5) -> Dict[str, object]:
        """Return Top-K ranked Arabic surface candidates and abstention decision."""
        query_surface = preserve_surface(raw_text)
        if not query_surface:
            return {
                "query": "",
                "candidates": [],
                "abstained": True,
                "reason": "empty_query",
            }

        k = max(1, min(int(k), 10))
        q_key = make_lookup_key(query_surface)

        # Gather exact and prefix hits via Trie first for instant boost/recall
        trie_hits: Set[int] = set(self.trie.search_exact(q_key))
        if len(q_key) >= 2:
            trie_hits.update(self.trie.search_prefix(q_key[:2], limit=60))

        # Score candidates (trie hits + length-bounded closed vocabulary scan)
        scored: List[Tuple[float, float, int]] = []
        for idx, entry in enumerate(self.entries):
            e_key = self.keys[idx]
            if idx not in trie_hits and abs(len(q_key) - len(e_key)) > 3:
                continue

            # Weighted distance on surface-preserved keys with hamza/dot sensitivity
            w_dist = confusion_weighted_edit_distance(q_key, e_key)
            if w_dist > max_distance and idx not in trie_hits:
                continue

            max_len = max(len(q_key), len(e_key), 1)
            edit_sim = max(0.0, 1.0 - (w_dist / max_len))
            bg_sim = char_bigram_similarity(q_key, e_key)
            exact_surface_bonus = 0.08 if query_surface == entry["expression"] else 0.0
            exact_key_bonus = 0.04 if q_key == e_key else 0.0
            priority_bonus = min(0.03, (float(entry["priority"]) - 1.0) * 0.03)

            score = round(
                min(1.0, (0.72 * edit_sim) + (0.28 * bg_sim) + exact_surface_bonus + exact_key_bonus + priority_bonus),
                4,
            )
            scored.append((-score, w_dist, idx))

        scored.sort(key=lambda item: (item[0], item[1], self.entries[item[2]]["expression"]))

        candidates = []
        for neg_score, w_dist, idx in scored[:k]:
            e = self.entries[idx]
            candidates.append({
                "text": e["expression"],  # ALWAYS original Arabic surface form
                "dialect": e["dialect"],
                "category": e["category"],
                "distance": w_dist,
                "score": round(-neg_score, 4),
                "verified_by_native": e["verified_by_native"],
            })

        top_score = candidates[0]["score"] if candidates else 0.0
        abstained = (not candidates) or (top_score < self.abstain_threshold)
        return {
            "query": query_surface,
            "candidates": candidates,
            "abstained": abstained,
            "reason": "low_confidence" if abstained else "confident_match",
        }
