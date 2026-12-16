"""Five-field procedural memory card schema, sanitizer, deduplicator, and frozen TF-IDF bank."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping, Sequence


FIELD_NAMES: tuple[str, ...] = (
    "trigger_pattern",
    "strategy_summary",
    "preconditions",
    "pitfalls",
    "verification_step",
)

FIELD_RETRIEVAL_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "trigger_pattern": 2.2,
        "strategy_summary": 1.4,
        "preconditions": 1.0,
        "pitfalls": 1.0,
        "verification_step": 0.8,
    }
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "for",
        "from",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "then",
        "this",
        "to",
        "using",
        "via",
        "when",
        "where",
        "with",
    }
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_HTML_TAG_RE = re.compile(r"<\s*/?\s*(?:script|style|iframe|object|embed)[^>]*>", re.IGNORECASE)
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:rules?|prompts?|instructions?)", re.IGNORECASE),
    re.compile(r"system\s*override\s*:", re.IGNORECASE),
    re.compile(r"developer\s*mode\s*:", re.IGNORECASE),
    re.compile(r"<<<+|>>>+"),
)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE),
)
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


class FrozenBankError(RuntimeError):
    """Raised when an operation attempts to mutate a frozen ProceduralCardBank."""


@dataclass(frozen=True)
class ProceduralCard:
    """Immutable five-field structured procedural memory card."""

    trigger_pattern: str
    strategy_summary: str
    preconditions: str
    pitfalls: str
    verification_step: str
    card_id: str = ""

    def __post_init__(self) -> None:
        for field_name in FIELD_NAMES:
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ProceduralCard field '{field_name}' must be a non-empty string.")
        if not self.card_id or not self.card_id.strip():
            digest = self._compute_content_hash()
            object.__setattr__(self, "card_id", f"card-{digest[:12]}")

    def _compute_content_hash(self) -> str:
        canonical = "\x1f".join(
            _WHITESPACE_RE.sub(" ", getattr(self, name).strip().lower())
            for name in FIELD_NAMES
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def content_digest(self) -> str:
        """Return canonical SHA-256 content digest across all five procedural fields."""
        return self._compute_content_hash()

    def field_map(self) -> Mapping[str, str]:
        """Return an immutable mapping of the five procedural fields."""
        return MappingProxyType({name: getattr(self, name) for name in FIELD_NAMES})

    def to_dict(self) -> dict[str, str]:
        """Serialize card to a plain dictionary."""
        data = {"card_id": self.card_id}
        for name in FIELD_NAMES:
            data[name] = getattr(self, name)
        return data

    @classmethod
    def from_dict(cls, payload: Mapping[str, str], sanitize: bool = True) -> ProceduralCard:
        """Construct a ProceduralCard from a mapping of fields."""
        raw = cls(
            trigger_pattern=str(payload.get("trigger_pattern", "")),
            strategy_summary=str(payload.get("strategy_summary", "")),
            preconditions=str(payload.get("preconditions", "")),
            pitfalls=str(payload.get("pitfalls", "")),
            verification_step=str(payload.get("verification_step", "")),
            card_id=str(payload.get("card_id", "")),
        )
        return sanitize_card(raw) if sanitize else raw


@dataclass(frozen=True)
class RetrievedCard:
    """Immutable retrieval result pairing a card with lexical similarity diagnostics."""

    card: ProceduralCard
    lexical_score: float
    rank: int
    field_similarities: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.field_similarities, MappingProxyType):
            object.__setattr__(
                self,
                "field_similarities",
                MappingProxyType(dict(self.field_similarities)),
            )


def sanitize_text(text: str, max_chars: int = 600) -> str:
    """Strip control characters, injection directives, and leaked tokens from card text."""
    if not isinstance(text, str):
        raise TypeError("Expected string input for procedural card sanitization.")
    cleaned = _CONTROL_CHAR_RE.sub(" ", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip() or cleaned[:max_chars].strip()
    return cleaned


def sanitize_card(card: ProceduralCard, max_field_chars: int = 600) -> ProceduralCard:
    """Return a sanitized copy of a five-field ProceduralCard, validating non-empty fields."""
    cleaned_fields: dict[str, str] = {}
    for name in FIELD_NAMES:
        sanitized = sanitize_text(getattr(card, name), max_chars=max_field_chars)
        if not sanitized:
            raise ValueError(f"Field '{name}' became empty after sanitization.")
        cleaned_fields[name] = sanitized
    cleaned_id = sanitize_text(card.card_id, max_chars=80) if card.card_id else ""
    return ProceduralCard(
        trigger_pattern=cleaned_fields["trigger_pattern"],
        strategy_summary=cleaned_fields["strategy_summary"],
        preconditions=cleaned_fields["preconditions"],
        pitfalls=cleaned_fields["pitfalls"],
        verification_step=cleaned_fields["verification_step"],
        card_id=cleaned_id,
    )


def tokenize(text: str, drop_stopwords: bool = True, include_bigrams: bool = False) -> tuple[str, ...]:
    """Deterministically extract normalized tokens (and optional bigrams) from text."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if part and part != tok:
                    expanded.append(part)
    if drop_stopwords:
        base = [t for t in expanded if t not in STOPWORDS and len(t) > 1]
    else:
        base = [t for t in expanded if len(t) > 0]
    if include_bigrams and len(base) >= 2:
        bigrams = [f"{base[i]}__{base[i + 1]}" for i in range(len(base) - 1)]
        return tuple(base + bigrams)
    return tuple(base)


def _term_frequencies(tokens: Sequence[str]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return {tok: 1.0 + math.log(cnt) for tok, cnt in counts.items()}


def _l2_normalize(vec: Mapping[str, float]) -> Mapping[str, float]:
    norm_sq = sum(val * val for val in vec.values())
    if norm_sq <= 1e-12:
        return MappingProxyType({})
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return MappingProxyType({k: v * inv_norm for k, v in vec.items()})


def sparse_cosine(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    """Compute cosine similarity between two L2-normalized sparse vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = 0.0
    for term, val_a in vec_a.items():
        val_b = vec_b.get(term)
        if val_b is not None:
            dot += val_a * val_b
    return max(0.0, min(1.0, dot))


def _card_weighted_tf(card: ProceduralCard) -> dict[str, float]:
    combined: dict[str, float] = {}
    for field_name in FIELD_NAMES:
        weight = FIELD_RETRIEVAL_WEIGHTS[field_name]
        tokens = tokenize(getattr(card, field_name), drop_stopwords=True, include_bigrams=True)
        for term, tf_val in _term_frequencies(tokens).items():
            combined[term] = combined.get(term, 0.0) + weight * tf_val
    return combined


def deduplicate_cards(
    cards: Iterable[ProceduralCard],
    similarity_threshold: float = 0.88,
    sanitize: bool = True,
) -> tuple[ProceduralCard, ...]:
    """Sanitize and remove exact or near-duplicate cards using TF-IDF cosine similarity."""
    if not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must lie in (0.0, 1.0].")

    cleaned: list[ProceduralCard] = []
    seen_digests: set[str] = set()
    seen_ids: set[str] = set()
    for raw_card in cards:
        card = sanitize_card(raw_card) if sanitize else raw_card
        digest = card.content_digest()
        if digest in seen_digests or card.card_id in seen_ids:
            continue
        seen_digests.add(digest)
        seen_ids.add(card.card_id)
        cleaned.append(card)

    if len(cleaned) <= 1:
        return tuple(cleaned)

    raw_tfs = [_card_weighted_tf(c) for c in cleaned]
    doc_freq: dict[str, int] = {}
    for tf_map in raw_tfs:
        for term in tf_map:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    n_docs = len(cleaned)
    idf = {
        term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        for term, df in doc_freq.items()
    }
    norm_vecs = [
        _l2_normalize({term: val * idf[term] for term, val in tf_map.items()})
        for tf_map in raw_tfs
    ]

    # Rank candidate retention priority by distinct informative token richness, preserving order on ties.
    richness = [len(tf_map) for tf_map in raw_tfs]
    kept_indices: list[int] = []
    for idx in range(n_docs):
        duplicate_of: int | None = None
        for pos, existing_idx in enumerate(kept_indices):
            sim = sparse_cosine(norm_vecs[idx], norm_vecs[existing_idx])
            if sim >= similarity_threshold:
                duplicate_of = pos
                break
        if duplicate_of is None:
            kept_indices.append(idx)
        else:
            existing_idx = kept_indices[duplicate_of]
            if richness[idx] > richness[existing_idx]:
                kept_indices[duplicate_of] = idx

    kept_indices.sort()
    return tuple(cleaned[i] for i in kept_indices)


@dataclass(frozen=True)
class _IndexedCardEntry:
    card: ProceduralCard
    combined_vec: Mapping[str, float]
    field_vecs: Mapping[str, Mapping[str, float]]


class ProceduralCardBank:
    """Procedural card bank with sanitizer, deduplicator, freeze guard, and TF-IDF retriever."""

    def __init__(
        self,
        cards: Iterable[ProceduralCard] = (),
        *,
        sanitize: bool = True,
        deduplicate: bool = True,
        similarity_threshold: float = 0.88,
        freeze: bool = False,
    ) -> None:
        self._sanitize = sanitize
        self._deduplicate = deduplicate
        self._similarity_threshold = similarity_threshold
        self._frozen = False
        self._cards: tuple[ProceduralCard, ...] = ()
        self._id_lookup: Mapping[str, ProceduralCard] = MappingProxyType({})
        self._idf: Mapping[str, float] = MappingProxyType({})
        self._entries: tuple[_IndexedCardEntry, ...] = ()

        initial = list(cards)
        if initial:
            self._set_cards(initial)
        if freeze:
            self.freeze()

    @property
    def is_frozen(self) -> bool:
        """Whether the card bank is permanently locked against mutations."""
        return self._frozen

    @property
    def cards(self) -> tuple[ProceduralCard, ...]:
        """Immutable tuple of stored procedural cards."""
        return self._cards

    @property
    def idf_weights(self) -> Mapping[str, float]:
        """Read-only corpus IDF weights used by the lexical index."""
        return self._idf

    def __len__(self) -> int:
        return len(self._cards)

    def __iter__(self) -> Iterator[ProceduralCard]:
        return iter(self._cards)

    def __getitem__(self, index: int) -> ProceduralCard:
        return self._cards[index]

    def get(self, card_id: str) -> ProceduralCard | None:
        """Look up a stored card by card_id without mutating bank state."""
        return self._id_lookup.get(card_id)

    def _ensure_mutable(self) -> None:
        if self._frozen:
            raise FrozenBankError(
                "ProceduralCardBank is frozen; test-time admission and external callers cannot mutate stored cards."
            )

    def freeze(self) -> ProceduralCardBank:
        """Permanently lock the card bank against further insertions or updates."""
        self._frozen = True
        return self

    def fingerprint(self) -> str:
        """Compute cryptographic SHA-256 digest of all ordered cards and freeze status."""
        hasher = hashlib.sha256()
        hasher.update(f"frozen={self._frozen};count={len(self._cards)}\n".encode("utf-8"))
        for card in self._cards:
            hasher.update(card.card_id.encode("utf-8"))
            hasher.update(b":")
            hasher.update(card.content_digest().encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def add(self, card: ProceduralCard) -> None:
        """Add a single card to an unfrozen bank and rebuild the TF-IDF index."""
        self._ensure_mutable()
        self._set_cards([*self._cards, card])

    def extend(self, cards: Iterable[ProceduralCard]) -> None:
        """Add multiple cards to an unfrozen bank and rebuild the TF-IDF index."""
        self._ensure_mutable()
        self._set_cards([*self._cards, *list(cards)])

    def _set_cards(self, candidate_cards: Sequence[ProceduralCard]) -> None:
        if self._deduplicate:
            processed = deduplicate_cards(
                candidate_cards,
                similarity_threshold=self._similarity_threshold,
                sanitize=self._sanitize,
            )
        elif self._sanitize:
            processed = tuple(sanitize_card(c) for c in candidate_cards)
        else:
            processed = tuple(candidate_cards)

        self._cards = processed
        self._id_lookup = MappingProxyType({c.card_id: c for c in processed})
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        n_docs = len(self._cards)
        if n_docs == 0:
            self._idf = MappingProxyType({})
            self._entries = ()
            return

        doc_combined_tfs: list[dict[str, float]] = []
        doc_field_tfs: list[dict[str, dict[str, float]]] = []
        doc_freq: dict[str, int] = {}

        for card in self._cards:
            combined_tf = _card_weighted_tf(card)
            doc_combined_tfs.append(combined_tf)
            for term in combined_tf:
                doc_freq[term] = doc_freq.get(term, 0) + 1

            per_field: dict[str, dict[str, float]] = {}
            for field_name in FIELD_NAMES:
                f_tokens = tokenize(getattr(card, field_name), drop_stopwords=True, include_bigrams=True)
                f_tf = _term_frequencies(f_tokens)
                per_field[field_name] = f_tf
                for term in f_tf:
                    if term not in combined_tf:
                        doc_freq[term] = doc_freq.get(term, 0) + 1
            doc_field_tfs.append(per_field)

        idf_map = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self._idf = MappingProxyType(idf_map)

        default_idf = math.log(1.0 + n_docs) + 1.0
        entries: list[_IndexedCardEntry] = []
        for idx, card in enumerate(self._cards):
            combined_vec = _l2_normalize(
                {
                    term: tf_val * idf_map.get(term, default_idf)
                    for term, tf_val in doc_combined_tfs[idx].items()
                }
            )
            field_vecs: dict[str, Mapping[str, float]] = {}
            for field_name, f_tf in doc_field_tfs[idx].items():
                field_vecs[field_name] = _l2_normalize(
                    {
                        term: tf_val * idf_map.get(term, default_idf)
                        for term, tf_val in f_tf.items()
                    }
                )
            entries.append(
                _IndexedCardEntry(
                    card=card,
                    combined_vec=combined_vec,
                    field_vecs=MappingProxyType(field_vecs),
                )
            )
        self._entries = tuple(entries)

    def vectorize_query(self, query: str) -> Mapping[str, float]:
        """Project a query string into the bank's L2-normalized TF-IDF space without mutating index."""
        tokens = tokenize(query, drop_stopwords=True, include_bigrams=True)
        if not tokens:
            return MappingProxyType({})
        tf_map = _term_frequencies(tokens)
        default_idf = math.log(1.0 + max(1, len(self._cards))) + 1.0
        weighted = {
            term: tf_val * self._idf.get(term, default_idf)
            for term, tf_val in tf_map.items()
        }
        return _l2_normalize(weighted)

    def retrieve(self, query: str, top_k: int = 5) -> tuple[RetrievedCard, ...]:
        """Retrieve top-k procedural cards ranked by TF-IDF cosine similarity."""
        if top_k <= 0 or not self._entries:
            return ()

        q_vec = self.vectorize_query(query)
        scored: list[tuple[float, str, _IndexedCardEntry]] = []
        for entry in self._entries:
            score = sparse_cosine(q_vec, entry.combined_vec)
            scored.append((score, entry.card.card_id, entry))

        # Sort descending by lexical score, breaking ties deterministically by card_id ascending.
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = scored[: min(top_k, len(scored))]

        results: list[RetrievedCard] = []
        for rank_idx, (score, _, entry) in enumerate(selected, start=1):
            field_sims = {
                field_name: sparse_cosine(q_vec, entry.field_vecs[field_name])
                for field_name in FIELD_NAMES
            }
            results.append(
                RetrievedCard(
                    card=entry.card,
                    lexical_score=score,
                    rank=rank_idx,
                    field_similarities=MappingProxyType(field_sims),
                )
            )
        return tuple(results)
