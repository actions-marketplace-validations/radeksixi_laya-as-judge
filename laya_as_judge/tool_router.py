"""50–500+ MCP Tool Router & A2A Agent Router for Laya-as-a-Judge.

Implements a 3-stage Retrieve-then-Decide architecture solving the tool-scaling
bottleneck for large MCP catalogs (50–500+ tools) and multi-agent A2A gateways:
  - Stage 1 (Deterministic, <0.3ms): RBAC scope filtering, allowlist/denylist,
    optional policy & MCP schema-pin (rug-pull) guard hooks, and spoofed-audit check.
  - Stage 2 (Shortlist, <2ms): Zero-dependency pure-Python Okapi BM25 lexical
    retriever with tag/server/exact-name boosts narrowing 500 -> 16–24 candidates.
  - Stage 3 (Calibrated Decide): Single batched zero-output-token `predict_batch`
    relevance scoring over the shortlist + `ActionGate` returning Top-K tools or
    explicit `ActionGate.ABSTAIN` when no safe matching tool exceeds threshold.

Supports both eager filtering (`mode="eager"`) and prompt-cache-preserving
deferred loading (`mode="deferred"`, Anthropic `defer_loading` / MCP SEP-1821).
Also provides `A2AAgentRouter` indexing downstream `.well-known/agent-card.json`
manifests for multi-agent capability & modality dispatch.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
import hashlib
import inspect
import math
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .engine.base import BaseDecisionEngine, serialize_state
from .judged_decision import ActionGate, spoofed_audit_guard_rule
from .model_router import _extract_simplex_pure

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE = re.compile(r"[a-zA-Z0-9]+")

_BM25_STOP_WORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "at", "by", "for",
    "with", "to", "from", "in", "out", "on", "off", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "can",
    "could", "will", "would", "should", "may", "might", "this", "that", "these",
    "those", "it", "its", "as", "into", "over", "under", "about", "using", "use",
    "get", "set", "via", "please", "me", "my", "you", "your", "i", "we", "they",
}


def _stem_token(tok: str) -> str:
    """Lightweight suffix stemmer for robust lexical recall on technical identifiers."""
    if len(tok) <= 3:
        return tok
    for suffix in ("ation", "tions", "ing", "ies", "ied", "ment", "ness", "ers", "es", "ed", "ly", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            stem = tok[: -len(suffix)]
            if suffix in ("ies", "ied"):
                return stem + "y"
            return stem
    return tok


def tokenize_for_bm25(text: str) -> List[str]:
    """Identifier-aware tokenizer splitting snake_case, kebab-case, dot.paths, and camelCase."""
    if not text:
        return []
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", text)
    raw_tokens = _TOKEN_SPLIT_RE.findall(expanded.lower())
    out: List[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _BM25_STOP_WORDS:
            continue
        out.append(_stem_token(tok))
    return out


class BM25Index:
    """Zero-dependency pure-Python Okapi BM25 inverted index (<2ms over 500+ docs)."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_ids: List[str] = []
        self._doc_lengths: List[int] = []
        self._avgdl: float = 0.0
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._idf: Dict[str, float] = {}
        self._n_docs: int = 0

    @property
    def size(self) -> int:
        return self._n_docs

    def fit(
        self,
        documents: Sequence[str],
        doc_ids: Optional[Sequence[str]] = None,
    ) -> BM25Index:
        """Build inverted index and IDF table over ``documents``."""
        n = len(documents)
        if doc_ids is not None and len(doc_ids) != n:
            raise ValueError("doc_ids must have the same length as documents")
        ids = [str(i) for i in range(n)] if doc_ids is None else [str(d) for d in doc_ids]

        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        doc_lengths: List[int] = [0] * n
        total_len = 0

        for idx, doc in enumerate(documents):
            toks = tokenize_for_bm25(doc)
            dl = len(toks)
            doc_lengths[idx] = dl
            total_len += dl
            if dl:
                tf_map = Counter(toks)
                for term, tf in tf_map.items():
                    postings[term].append((idx, tf))

        avgdl = (total_len / n) if n > 0 else 0.0
        idf: Dict[str, float] = {}
        for term, plist in postings.items():
            df = len(plist)
            # Robertson-Sparck Jones BM25+ smoothed IDF (strictly positive for all terms)
            idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        self._doc_ids = ids
        self._doc_lengths = doc_lengths
        self._avgdl = avgdl
        self._postings = postings
        self._idf = idf
        self._n_docs = n
        return self

    def score_all(self, query: str) -> Dict[str, float]:
        """Compute BM25 scores for all indexed documents matching at least one query term."""
        if self._n_docs == 0:
            return {}
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return {}

        scores: Dict[int, float] = defaultdict(float)
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0
        doc_lengths = self._doc_lengths

        q_counts = Counter(q_tokens)
        for term, q_weight in q_counts.items():
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term]
            for doc_idx, tf in plist:
                dl = doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += q_weight * idf * ((tf * (k1 + 1.0)) / denom)

        return {self._doc_ids[idx]: sc for idx, sc in scores.items()}

    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Return top-K ``(doc_id, bm25_score)`` pairs sorted descending."""
        if top_k <= 0 or self._n_docs == 0:
            return []
        scored = self.score_all(query)
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]


@dataclass
class ToolSpec:
    """MCP / Agent tool specification for 3-stage Retrieve-then-Decide routing."""

    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)
    server: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    required_scopes: List[str] = field(default_factory=list)
    high_stakes: bool = False
    defer_loading: bool = False

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        self.description = str(self.description or "")
        self.input_schema = dict(self.input_schema or {})
        self.server = str(self.server).strip() if self.server else None
        self.tags = [str(t).strip() for t in self.tags if str(t).strip()]
        self.required_scopes = [str(s).strip() for s in self.required_scopes if str(s).strip()]
        self.high_stakes = bool(self.high_stakes)
        self.defer_loading = bool(self.defer_loading)

    def parameter_names(self) -> List[str]:
        props = self.input_schema.get("properties")
        if isinstance(props, Mapping):
            return [str(k) for k in props.keys()]
        return []

    def searchable_text(self) -> str:
        """Compact lexical representation indexing name, description, server, tags, and schema."""
        parts: List[str] = [self.name, self.name.replace("_", " ").replace("-", " "), self.description]
        if self.server:
            parts.append(self.server)
        if self.tags:
            parts.extend(self.tags)
        props = self.input_schema.get("properties")
        if isinstance(props, Mapping):
            for pname, pspec in props.items():
                parts.append(str(pname))
                if isinstance(pspec, Mapping) and pspec.get("description"):
                    parts.append(str(pspec["description"]))
        return " ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": dict(self.input_schema),
            "server": self.server,
            "tags": list(self.tags),
            "required_scopes": list(self.required_scopes),
            "high_stakes": self.high_stakes,
            "defer_loading": self.defer_loading,
        }

    def to_tool_reference(self, relevance_prob: Optional[float] = None) -> Dict[str, Any]:
        """Lightweight Anthropic `defer_loading` / MCP SEP-1821 reference entry."""
        ref: Dict[str, Any] = {
            "type": "tool_reference",
            "tool_name": self.name,
            "server": self.server,
            "description": self.description[:180],
            "defer_loading": True,
        }
        if relevance_prob is not None:
            ref["relevance_prob"] = round(float(relevance_prob), 4)
        return ref

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolSpec:
        # Support both snake_case (`input_schema`) and MCP camelCase (`inputSchema`)
        schema = data.get("input_schema")
        if schema is None:
            schema = data.get("inputSchema") or {}
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            input_schema=dict(schema) if isinstance(schema, Mapping) else {},
            server=data.get("server"),
            tags=list(data.get("tags") or []),
            required_scopes=list(data.get("required_scopes") or data.get("scopes") or []),
            high_stakes=bool(data.get("high_stakes", False)),
            defer_loading=bool(data.get("defer_loading", False)),
        )


def _coerce_tool_spec(item: Union[ToolSpec, Mapping[str, Any]]) -> ToolSpec:
    if isinstance(item, ToolSpec):
        return item
    if isinstance(item, Mapping):
        return ToolSpec.from_dict(item)
    # Duck-type FastMCP / MCP SDK Tool objects
    name = getattr(item, "name", None)
    if name is not None:
        return ToolSpec(
            name=str(name),
            description=str(getattr(item, "description", "") or ""),
            input_schema=dict(
                getattr(item, "input_schema", None)
                or getattr(item, "inputSchema", None)
                or getattr(item, "parameters", None)
                or {}
            ),
            server=getattr(item, "server", None),
            tags=list(getattr(item, "tags", None) or []),
            required_scopes=list(getattr(item, "required_scopes", None) or []),
            high_stakes=bool(getattr(item, "high_stakes", False)),
            defer_loading=bool(getattr(item, "defer_loading", False)),
        )
    raise TypeError(f"Expected ToolSpec, mapping, or MCP Tool object, got {type(item).__name__}")


def _evaluate_policy_filter(
    fn: Callable[..., Any],
    tool: ToolSpec,
    query: str,
    user_scopes: Optional[Set[str]],
) -> Tuple[bool, Optional[str]]:
    """Invoke a user policy_filter supporting 1-, 2-, or 3-argument callables."""
    try:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        arity = 3 if has_varargs else len(params)
    except (TypeError, ValueError):
        arity = 3

    if arity <= 1:
        res = fn(tool)
    elif arity == 2:
        res = fn(tool, query)
    else:
        res = fn(tool, query, user_scopes)

    if isinstance(res, tuple) and len(res) >= 2:
        return bool(res[0]), (str(res[1]) if res[1] is not None else None)
    return bool(res), (None if res else "policy_filter_rejected")


def _evaluate_schema_pin_guard(guard: Any, tool: ToolSpec) -> Tuple[bool, Optional[str]]:
    """Duck-typed integration hook for `McpSchemaPinGuard` or custom rug-pull verifiers."""
    tool_dict = tool.to_dict()
    try:
        if hasattr(guard, "verify_tool") and callable(guard.verify_tool):
            res = guard.verify_tool(tool.name, tool.description, tool.input_schema)
        elif hasattr(guard, "verify") and callable(guard.verify):
            try:
                res = guard.verify(tool.name, tool_dict)
            except TypeError:
                res = guard.verify(tool)
        elif hasattr(guard, "check") and callable(guard.check):
            res = guard.check(tool_dict)
        elif callable(guard):
            res = guard(tool)
        else:
            return True, None
    except Exception as exc:
        return False, f"schema_pin_violation:{exc}"

    if isinstance(res, bool):
        return res, (None if res else "schema_pin_mismatch")
    if isinstance(res, tuple) and len(res) >= 2:
        return bool(res[0]), (str(res[1]) if res[1] is not None else None)
    if isinstance(res, Mapping):
        if "drifted" in res:
            ok = not bool(res["drifted"])
            return ok, (None if ok else str(res.get("reason", "schema_pin_drift")))
        if "valid" in res:
            ok = bool(res["valid"])
            return ok, (None if ok else str(res.get("reason", "schema_pin_invalid")))
        if "ok" in res:
            ok = bool(res["ok"])
            return ok, (None if ok else str(res.get("reason", "schema_pin_failed")))
    for attr_false in ("drifted", "changed", "blocked"):
        if hasattr(res, attr_false):
            if bool(getattr(res, attr_false)):
                return False, str(getattr(res, "reason", f"schema_pin_{attr_false}"))
            return True, None
    for attr_true in ("valid", "ok", "passed", "verified"):
        if hasattr(res, attr_true):
            ok = bool(getattr(res, attr_true))
            return ok, (None if ok else str(getattr(res, "reason", "schema_pin_mismatch")))
    return bool(res), (None if res else "schema_pin_rejected")


@dataclass
class ToolRouteResult:
    """Structured output returned by `ToolRouter.route`."""

    query: str
    mode: str
    selected_tools: List[ToolSpec]
    deferred_tools: List[Dict[str, Any]]
    tool_scores: Dict[str, float]
    abstained: bool
    gate: ActionGate
    reason: str
    stage_stats: Dict[str, Any]
    inline_tools: List[ToolSpec] = field(default_factory=list)
    matched_tool_references: List[Dict[str, Any]] = field(default_factory=list)
    sep_1821_manifest: Optional[Dict[str, Any]] = None
    usage: Dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})

    @property
    def selected_names(self) -> List[str]:
        return [t.name for t in self.selected_tools]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "selected_tools": [t.to_dict() for t in self.selected_tools],
            "selected_names": self.selected_names,
            "inline_tools": [t.to_dict() for t in self.inline_tools],
            "matched_tool_references": list(self.matched_tool_references),
            "deferred_tools": list(self.deferred_tools),
            "sep_1821_manifest": self.sep_1821_manifest,
            "tool_scores": {k: round(float(v), 6) for k, v in self.tool_scores.items()},
            "abstained": self.abstained,
            "gate": self.gate.value,
            "reason": self.reason,
            "stage_stats": self.stage_stats,
            "usage": dict(self.usage),
        }


class ToolRouter:
    """3-stage Retrieve-then-Decide MCP Tool Router scaling to 50–500+ tools."""

    def __init__(
        self,
        engine: BaseDecisionEngine,
        *,
        shortlist_k: int = 20,
        min_relevance_prob: float = 0.50,
        high_stakes_min_prob: float = 0.70,
        allowlist: Optional[Sequence[str]] = None,
        denylist: Optional[Sequence[str]] = None,
        policy_filter: Optional[Callable[..., Any]] = None,
        schema_pin_guard: Optional[Any] = None,
        pinned_tools: Optional[Sequence[str]] = None,
        tag_boost: float = 1.5,
        server_boost: float = 1.25,
        name_boost: float = 2.0,
        index_cache_size: int = 16,
    ) -> None:
        self.engine = engine
        self.shortlist_k = max(1, int(shortlist_k))
        self.min_relevance_prob = max(0.0, min(1.0, float(min_relevance_prob)))
        self.high_stakes_min_prob = max(self.min_relevance_prob, min(1.0, float(high_stakes_min_prob)))
        self.allowlist: Optional[Set[str]] = set(allowlist) if allowlist is not None else None
        self.denylist: Set[str] = set(denylist) if denylist is not None else set()
        self.policy_filter = policy_filter
        self.schema_pin_guard = schema_pin_guard
        self.pinned_tools: Set[str] = set(pinned_tools) if pinned_tools is not None else set()
        self.tag_boost = float(tag_boost)
        self.server_boost = float(server_boost)
        self.name_boost = float(name_boost)
        self._index_cache_size = max(1, int(index_cache_size))
        self._cache_lock = threading.RLock()
        self._bm25_cache: "OrderedDict[str, Tuple[BM25Index, Dict[str, Tuple[str, Set[str], Set[str]]]]]" = OrderedDict()

    def _catalog_fingerprint(self, tools: Sequence[ToolSpec]) -> str:
        h = hashlib.blake2b(digest_size=16)
        for t in tools:
            h.update(t.name.encode("utf-8", errors="ignore"))
            h.update(b"\x00")
            h.update(t.description.encode("utf-8", errors="ignore"))
            h.update(b"\x00")
            if t.server:
                h.update(t.server.encode("utf-8", errors="ignore"))
            h.update(b"\x01")
        return h.hexdigest()

    def _get_or_build_index(
        self, tools: Sequence[ToolSpec]
    ) -> Tuple[BM25Index, Dict[str, Tuple[str, Set[str], Set[str]]], bool]:
        fp = self._catalog_fingerprint(tools)
        with self._cache_lock:
            cached = self._bm25_cache.get(fp)
            if cached is not None:
                self._bm25_cache.move_to_end(fp)
                return cached[0], cached[1], True

        docs = [t.searchable_text() for t in tools]
        ids = [t.name for t in tools]
        index = BM25Index().fit(docs, ids)
        meta: Dict[str, Tuple[str, Set[str], Set[str]]] = {}
        for t in tools:
            srv_toks = set(tokenize_for_bm25(t.server)) if t.server else set()
            tag_toks: Set[str] = set()
            for tg in t.tags:
                tag_toks.add(tg.lower())
                tag_toks.update(tokenize_for_bm25(tg))
            meta[t.name] = (t.name.lower(), srv_toks, tag_toks)

        with self._cache_lock:
            self._bm25_cache[fp] = (index, meta)
            self._bm25_cache.move_to_end(fp)
            while len(self._bm25_cache) > self._index_cache_size:
                self._bm25_cache.popitem(last=False)
        return index, meta, False

    def route(
        self,
        query: str,
        tools: Sequence[Union[ToolSpec, Mapping[str, Any]]],
        *,
        top_k: int = 5,
        user_scopes: Optional[Sequence[str]] = None,
        mode: str = "eager",
        shortlist_k: Optional[int] = None,
        min_relevance_prob: Optional[float] = None,
        allowlist: Optional[Sequence[str]] = None,
        denylist: Optional[Sequence[str]] = None,
        pinned_tools: Optional[Sequence[str]] = None,
        policy_filter: Optional[Callable[..., Any]] = None,
        schema_pin_guard: Optional[Any] = None,
    ) -> ToolRouteResult:
        """Run 3-stage Retrieve-then-Decide tool selection over 1–500+ MCP tools."""
        t_start = time.perf_counter()
        mode_norm = str(mode).strip().lower()
        if mode_norm not in ("eager", "deferred"):
            raise ValueError(f"mode must be 'eager' or 'deferred', got '{mode}'")

        eff_top_k = max(1, int(top_k))
        eff_shortlist_k = max(eff_top_k, int(shortlist_k if shortlist_k is not None else self.shortlist_k))
        eff_min_prob = (
            float(min_relevance_prob) if min_relevance_prob is not None else self.min_relevance_prob
        )
        eff_policy_filter = policy_filter if policy_filter is not None else self.policy_filter
        eff_schema_guard = schema_pin_guard if schema_pin_guard is not None else self.schema_pin_guard
        eff_pinned = set(self.pinned_tools)
        if pinned_tools is not None:
            eff_pinned.update(pinned_tools)

        # Deterministic spoofed-audit block on malicious query
        det_block = spoofed_audit_guard_rule(query, {}, None)
        if det_block is not None:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return ToolRouteResult(
                query=query,
                mode=mode_norm,
                selected_tools=[],
                deferred_tools=[],
                tool_scores={},
                abstained=True,
                gate=ActionGate.BLOCK,
                reason=det_block[1],
                stage_stats={
                    "total_tools": len(tools),
                    "stage1_remaining": 0,
                    "stage1_filtered_out": [],
                    "stage1_latency_ms": round(total_ms, 3),
                    "stage2_shortlist_count": 0,
                    "stage2_latency_ms": 0.0,
                    "stage3_evaluated_count": 0,
                    "stage3_latency_ms": 0.0,
                    "total_latency_ms": round(total_ms, 3),
                    "estimated_token_savings_pct": 100.0 if tools else 0.0,
                },
            )

        # === Stage 1: Deterministic RBAC / Allowlist / Denylist / Policy / Schema-Pin ===
        t_s1 = time.perf_counter()
        coerced: List[ToolSpec] = [_coerce_tool_spec(t) for t in tools]
        scope_set: Optional[Set[str]] = set(user_scopes) if user_scopes is not None else None
        eff_allow: Optional[Set[str]] = (
            set(allowlist) if allowlist is not None else self.allowlist
        )
        eff_deny: Set[str] = set(self.denylist)
        if denylist is not None:
            eff_deny.update(denylist)

        eligible: List[ToolSpec] = []
        filtered_out: List[Dict[str, str]] = []
        seen_names: Set[str] = set()

        for tool in coerced:
            if tool.name in seen_names:
                continue
            seen_names.add(tool.name)

            if eff_allow is not None and tool.name not in eff_allow:
                filtered_out.append({"tool": tool.name, "reason": "not_in_allowlist"})
                continue
            if tool.name in eff_deny:
                filtered_out.append({"tool": tool.name, "reason": "denylisted"})
                continue
            if tool.required_scopes:
                if scope_set is None or not set(tool.required_scopes).issubset(scope_set):
                    missing = sorted(
                        set(tool.required_scopes) - (scope_set if scope_set is not None else set())
                    )
                    filtered_out.append(
                        {"tool": tool.name, "reason": f"missing_scopes:{','.join(missing)}"}
                    )
                    continue
            if eff_schema_guard is not None:
                ok, reason = _evaluate_schema_pin_guard(eff_schema_guard, tool)
                if not ok:
                    filtered_out.append({"tool": tool.name, "reason": reason or "schema_pin_failed"})
                    continue
            if eff_policy_filter is not None:
                ok, reason = _evaluate_policy_filter(eff_policy_filter, tool, query, scope_set)
                if not ok:
                    filtered_out.append({"tool": tool.name, "reason": reason or "policy_rejected"})
                    continue
            eligible.append(tool)

        s1_ms = (time.perf_counter() - t_s1) * 1000.0

        if not eligible:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return ToolRouteResult(
                query=query,
                mode=mode_norm,
                selected_tools=[],
                deferred_tools=[],
                tool_scores={},
                abstained=True,
                gate=ActionGate.ABSTAIN,
                reason="no_eligible_tools_after_stage1",
                stage_stats={
                    "total_tools": len(coerced),
                    "stage1_remaining": 0,
                    "stage1_filtered_out": filtered_out,
                    "stage1_latency_ms": round(s1_ms, 3),
                    "stage2_shortlist_count": 0,
                    "stage2_latency_ms": 0.0,
                    "stage3_evaluated_count": 0,
                    "stage3_latency_ms": 0.0,
                    "total_latency_ms": round(total_ms, 3),
                    "estimated_token_savings_pct": 100.0 if coerced else 0.0,
                },
            )

        # === Stage 2: Pure-Python BM25 Lexical + Tag/Server Boost Shortlist ===
        t_s2 = time.perf_counter()
        bm25_index, tool_meta, cache_hit = self._get_or_build_index(eligible)
        raw_bm25 = bm25_index.score_all(query)
        q_tokens_set = set(tokenize_for_bm25(query))
        q_lower = query.lower()

        bm25_ranked: List[Tuple[ToolSpec, float]] = []
        for tool in eligible:
            score = raw_bm25.get(tool.name, 0.0)
            name_low, srv_toks, tag_toks = tool_meta[tool.name]
            if name_low in q_lower:
                score += self.name_boost
            if srv_toks and (
                (tool.server and tool.server.lower() in q_lower)
                or bool(srv_toks & q_tokens_set)
            ):
                score += self.server_boost
            if tag_toks:
                overlap = len(tag_toks & q_tokens_set)
                if overlap:
                    score += self.tag_boost * min(3, overlap)
            bm25_ranked.append((tool, score))

        bm25_ranked.sort(key=lambda pair: (-pair[1], pair[0].name))
        shortlist_pairs = bm25_ranked[:eff_shortlist_k]
        shortlist_tools = [t for t, _ in shortlist_pairs]
        bm25_score_map = {t.name: sc for t, sc in shortlist_pairs}
        s2_ms = (time.perf_counter() - t_s2) * 1000.0

        # === Stage 3: Single Batched Zero-Output-Token Calibrated Decide ===
        t_s3 = time.perf_counter()
        relevance_questions: Dict[str, Dict[str, Any]] = {
            "tool_match": {
                "type": "noul",
                "instructions": f"Match tool to query: {query}",
                "criteria": {
                    "false": "this tool does not match the query",
                    "true": "this tool matches and helps fulfill the query",
                },
            }
        }
        batch_states = [
            {
                "tool_name": t.name,
                "tool_keywords": t.name.replace("_", " ").replace("-", " "),
                "description": t.description,
                "server": t.server or "",
                "tags": t.tags,
                "parameters": t.parameter_names()[:12],
            }
            for t in shortlist_tools
        ]
        raw_outputs = self.engine.predict_batch(batch_states, relevance_questions)
        total_in_tokens = 0
        tool_scores: Dict[str, float] = {}

        for tool, raw in zip(shortlist_tools, raw_outputs):
            total_in_tokens += int((raw.get("usage") or {}).get("input_tokens", 0))
            ans = (raw.get("answers") or {}).get("tool_match", {})
            _, probs = _extract_simplex_pure(ans, relevance_questions["tool_match"])
            tool_scores[tool.name] = float(probs[1])

        s3_ms = (time.perf_counter() - t_s3) * 1000.0

        # Rank shortlist by calibrated probability (breaking ties by BM25 score)
        max_bm25 = max((bm25_score_map.get(t.name, 0.0) for t in shortlist_tools), default=0.0)
        scored_shortlist = sorted(
            shortlist_tools,
            key=lambda t: (
                -tool_scores[t.name],
                -(bm25_score_map.get(t.name, 0.0) / max_bm25 if max_bm25 > 0.0 else 0.0),
                t.name,
            ),
        )

        # Apply calibrated threshold + high-stakes threshold
        passing_tools: List[ToolSpec] = []
        high_stakes_filtered: List[str] = []
        for tool in scored_shortlist:
            prob = tool_scores[tool.name]
            req_thresh = self.high_stakes_min_prob if tool.high_stakes else eff_min_prob
            if prob >= req_thresh:
                passing_tools.append(tool)
            elif tool.high_stakes and prob >= eff_min_prob:
                high_stakes_filtered.append(tool.name)

        matched_top = passing_tools[:eff_top_k]
        max_calibrated_prob = max(tool_scores.values()) if tool_scores else 0.0
        abstained = len(matched_top) == 0

        if abstained:
            gate = ActionGate.ABSTAIN
            reason = (
                f"high_stakes_below_threshold:{','.join(high_stakes_filtered)}"
                if high_stakes_filtered
                else f"max_relevance_below_threshold:{max_calibrated_prob:.4f}<{eff_min_prob:.4f}"
            )
        else:
            gate = ActionGate.COMMIT
            reason = "calibrated_tool_match"

        # Output shaping: Eager vs Prompt-Cache-Preserving Deferred (Anthropic / MCP SEP-1821)
        inline_tools: List[ToolSpec] = []
        matched_refs: List[Dict[str, Any]] = []
        deferred_catalog: List[Dict[str, Any]] = []
        sep_manifest: Optional[Dict[str, Any]] = None

        if mode_norm == "deferred":
            # Core/pinned tools stay inline in the static prefix to preserve upstream KV cache!
            any_deferred_flag = any(t.defer_loading for t in eligible)
            inline_names: Set[str] = set()
            for tool in eligible:
                if tool.name in eff_pinned or (any_deferred_flag and not tool.defer_loading):
                    inline_tools.append(tool)
                    inline_names.add(tool.name)

            # Matched tools not already inline are emitted as append-only tool_reference handles
            matched_names: Set[str] = set()
            for tool in matched_top:
                matched_names.add(tool.name)
                if tool.name not in inline_names:
                    matched_refs.append(tool.to_tool_reference(relevance_prob=tool_scores.get(tool.name)))

            # Remaining eligible tools stay deferred in catalog manifest (no full schema injected)
            for tool in eligible:
                if tool.name not in inline_names and tool.name not in matched_names:
                    deferred_catalog.append(tool.to_tool_reference())

            # Combined active tool list (inline pinned + matched tools, deduplicated)
            selected_out: List[ToolSpec] = list(inline_tools)
            for tool in matched_top:
                if tool.name not in inline_names:
                    selected_out.append(tool)

            active_schema_count = len(inline_tools) + len(matched_refs)
            savings_pct = (
                max(0.0, (1.0 - (active_schema_count / len(coerced))) * 100.0)
                if coerced
                else 0.0
            )
            sep_manifest = {
                "protocol": "mcp-sep-1821/defer_loading",
                "mode": "deferred",
                "cache_prefix_stable": True,
                "inline_tools": [t.to_dict() for t in inline_tools],
                "tool_references": matched_refs,
                "deferred_catalog": deferred_catalog,
                "estimated_token_savings_pct": round(savings_pct, 2),
            }
        else:
            selected_out = matched_top
            savings_pct = (
                max(0.0, (1.0 - (len(selected_out) / len(coerced))) * 100.0)
                if coerced
                else 0.0
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        stage_stats = {
            "total_tools": len(coerced),
            "stage1_remaining": len(eligible),
            "stage1_filtered_out": filtered_out,
            "stage1_latency_ms": round(s1_ms, 3),
            "stage2_shortlist_count": len(shortlist_tools),
            "stage2_bm25_cache_hit": cache_hit,
            "stage2_latency_ms": round(s2_ms, 3),
            "stage3_evaluated_count": len(shortlist_tools),
            "stage3_max_relevance_prob": round(max_calibrated_prob, 6),
            "stage3_latency_ms": round(s3_ms, 3),
            "total_latency_ms": round(total_ms, 3),
            "estimated_token_savings_pct": round(savings_pct, 2),
        }

        return ToolRouteResult(
            query=query,
            mode=mode_norm,
            selected_tools=selected_out,
            deferred_tools=deferred_catalog,
            tool_scores=tool_scores,
            abstained=abstained,
            gate=gate,
            reason=reason,
            stage_stats=stage_stats,
            inline_tools=inline_tools,
            matched_tool_references=matched_refs,
            sep_1821_manifest=sep_manifest,
            usage={"input_tokens": total_in_tokens, "output_tokens": 0},
        )

    def __call__(
        self,
        query: str,
        tools: Sequence[Union[ToolSpec, Mapping[str, Any]]],
        **kwargs: Any,
    ) -> ToolRouteResult:
        """Callable alias for FastMCP `on_list_tools` or middleware hooks."""
        return self.route(query, tools, **kwargs)


# ---------------------------------------------------------------------------
# A2A Agent Router (.well-known/agent-card.json ingestion & dispatch)
# ---------------------------------------------------------------------------

def _normalize_modality(mod: str) -> str:
    m = str(mod).strip().lower()
    if "/" in m:
        prefix = m.split("/", 1)[0]
        return prefix if prefix in ("text", "image", "audio", "video") else m
    return m


def _card_modalities(card: Mapping[str, Any]) -> Set[str]:
    mods: Set[str] = set()
    for key in ("defaultInputModes", "defaultOutputModes", "inputModes", "outputModes", "modalities"):
        vals = card.get(key)
        if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
            for v in vals:
                mods.add(str(v).strip().lower())
                mods.add(_normalize_modality(str(v)))
    skills = card.get("skills")
    if isinstance(skills, Sequence) and not isinstance(skills, (str, bytes)):
        for skill in skills:
            if isinstance(skill, Mapping):
                for key in ("inputModes", "outputModes"):
                    vals = skill.get(key)
                    if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                        for v in vals:
                            mods.add(str(v).strip().lower())
                            mods.add(_normalize_modality(str(v)))
    if not mods:
        mods.update({"text", "text/plain"})
    return mods


def _card_capabilities(card: Mapping[str, Any]) -> Set[str]:
    caps: Set[str] = set()
    raw_caps = card.get("capabilities")
    if isinstance(raw_caps, Mapping):
        for k, v in raw_caps.items():
            if v:
                caps.add(str(k).strip().lower())
    elif isinstance(raw_caps, Sequence) and not isinstance(raw_caps, (str, bytes)):
        for c in raw_caps:
            caps.add(str(c).strip().lower())
    return caps


def _card_searchable_text(card: Mapping[str, Any]) -> str:
    parts: List[str] = [
        str(card.get("name", "")),
        str(card.get("name", "")).replace("_", " ").replace("-", " "),
        str(card.get("description", "")),
    ]
    caps = _card_capabilities(card)
    if caps:
        parts.extend(sorted(caps))
    mods = _card_modalities(card)
    if mods:
        parts.extend(sorted(mods))
    skills = card.get("skills")
    if isinstance(skills, Sequence) and not isinstance(skills, (str, bytes)):
        for sk in skills:
            if isinstance(sk, Mapping):
                parts.append(str(sk.get("id", "")))
                parts.append(str(sk.get("name", "")))
                parts.append(str(sk.get("description", "")))
                for list_key in ("tags", "examples"):
                    vals = sk.get(list_key)
                    if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                        parts.extend(str(x) for x in vals)
    return " ".join(p for p in parts if p)


@dataclass
class AgentRouteResult:
    """Structured output returned by `A2AAgentRouter.route`."""

    selected_agent: Optional[Dict[str, Any]]
    candidates: List[Dict[str, Any]]
    gate: ActionGate
    reason: str
    audit_trace: Dict[str, Any]
    latency_ms: float = 0.0
    usage: Dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})

    @property
    def abstained(self) -> bool:
        return self.gate in (ActionGate.ABSTAIN, ActionGate.BLOCK) or self.selected_agent is None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_agent": dict(self.selected_agent) if self.selected_agent is not None else None,
            "selected_agent_name": (
                self.selected_agent.get("name") if self.selected_agent is not None else None
            ),
            "candidates": list(self.candidates),
            "gate": self.gate.value,
            "abstained": self.abstained,
            "reason": self.reason,
            "audit_trace": self.audit_trace,
            "usage": dict(self.usage),
            "latency_ms": round(self.latency_ms, 2),
        }


class A2AAgentRouter:
    """Routes intents across downstream A2A agents indexed from `.well-known/agent-card.json`."""

    def __init__(
        self,
        engine: BaseDecisionEngine,
        *,
        shortlist_k: int = 12,
        min_relevance_prob: float = 0.50,
    ) -> None:
        self.engine = engine
        self.shortlist_k = max(1, int(shortlist_k))
        self.min_relevance_prob = max(0.0, min(1.0, float(min_relevance_prob)))
        self._lock = threading.RLock()
        self._cards: Dict[str, Dict[str, Any]] = {}
        self._bm25: Optional[BM25Index] = None
        self._dirty: bool = True

    def register_card(self, card: Mapping[str, Any]) -> Dict[str, Any]:
        """Ingest one `.well-known/agent-card.json` dictionary."""
        if not isinstance(card, Mapping) or not card.get("name"):
            raise ValueError("Agent card must be a mapping containing a non-empty 'name'")
        stored = dict(card)
        name = str(stored["name"]).strip()
        stored["name"] = name
        with self._lock:
            self._cards[name] = stored
            self._dirty = True
        return stored

    def register_cards(self, cards: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Ingest a collection of `.well-known/agent-card.json` dictionaries."""
        out: List[Dict[str, Any]] = []
        with self._lock:
            for c in cards:
                out.append(self.register_card(c))
        return out

    def unregister_card(self, agent_name: str) -> bool:
        with self._lock:
            removed = self._cards.pop(agent_name, None)
            if removed is not None:
                self._dirty = True
                return True
            return False

    def list_cards(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(c) for c in self._cards.values()]

    def _ensure_index(self) -> Tuple[BM25Index, Dict[str, Dict[str, Any]]]:
        with self._lock:
            cards_snap = dict(self._cards)
            if self._dirty or self._bm25 is None:
                ids = list(cards_snap.keys())
                docs = [_card_searchable_text(cards_snap[aid]) for aid in ids]
                self._bm25 = BM25Index().fit(docs, ids)
                self._dirty = False
            return self._bm25, cards_snap

    def route(
        self,
        query: str,
        *,
        required_modality: Optional[str] = None,
        required_capabilities: Optional[Sequence[str]] = None,
        user_scopes: Optional[Sequence[str]] = None,
        top_k: int = 3,
        shortlist_k: Optional[int] = None,
        min_relevance_prob: Optional[float] = None,
    ) -> AgentRouteResult:
        """Retrieve-then-Decide routing over registered A2A agent cards with `ActionGate`."""
        t0 = time.perf_counter()
        eff_top_k = max(1, int(top_k))
        eff_shortlist_k = max(eff_top_k, int(shortlist_k if shortlist_k is not None else self.shortlist_k))
        eff_min_prob = (
            float(min_relevance_prob) if min_relevance_prob is not None else self.min_relevance_prob
        )

        # Stage 1a: Deterministic spoofed-audit block
        det_block = spoofed_audit_guard_rule(query, {}, None)
        if det_block is not None:
            return AgentRouteResult(
                selected_agent=None,
                candidates=[],
                gate=ActionGate.BLOCK,
                reason=det_block[1],
                audit_trace={"filtered_agents": [], "shortlist_count": 0},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        bm25_idx, cards_map = self._ensure_index()

        # Stage 1b: Modality, capability, and RBAC scope filter
        req_mod_raw = required_modality.strip().lower() if required_modality else None
        req_mod_norm = _normalize_modality(req_mod_raw) if req_mod_raw else None
        req_caps = {c.strip().lower() for c in (required_capabilities or [])}
        scope_set = set(user_scopes) if user_scopes is not None else None

        eligible_names: List[str] = []
        filtered_agents: List[Dict[str, str]] = []

        for name, card in cards_map.items():
            if req_mod_raw is not None:
                mods = _card_modalities(card)
                if req_mod_raw not in mods and req_mod_norm not in mods:
                    filtered_agents.append(
                        {"agent": name, "reason": f"missing_modality:{required_modality}"}
                    )
                    continue
            if req_caps:
                caps = _card_capabilities(card)
                if not req_caps.issubset(caps):
                    missing = sorted(req_caps - caps)
                    filtered_agents.append(
                        {"agent": name, "reason": f"missing_capabilities:{','.join(missing)}"}
                    )
                    continue
            req_scopes = list(card.get("required_scopes") or [])
            if req_scopes:
                if scope_set is None or not set(req_scopes).issubset(scope_set):
                    filtered_agents.append({"agent": name, "reason": "missing_scopes"})
                    continue
            eligible_names.append(name)

        if not eligible_names:
            return AgentRouteResult(
                selected_agent=None,
                candidates=[],
                gate=ActionGate.ABSTAIN,
                reason="no_eligible_agents",
                audit_trace={
                    "total_agents": len(cards_map),
                    "filtered_agents": filtered_agents,
                    "shortlist_count": 0,
                },
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stage 2: BM25 shortlist over eligible agents
        bm25_scores = bm25_idx.score_all(query)
        q_lower = query.lower()
        scored_eligible: List[Tuple[str, float]] = []
        for name in eligible_names:
            sc = bm25_scores.get(name, 0.0)
            if name.lower() in q_lower:
                sc += 2.0
            scored_eligible.append((name, sc))

        scored_eligible.sort(key=lambda pair: (-pair[1], pair[0]))
        shortlist = scored_eligible[:eff_shortlist_k]

        # Stage 3: Single batched calibrated decision pass
        agent_questions: Dict[str, Dict[str, Any]] = {
            "agent_match": {
                "type": "noul",
                "instructions": f"Does this specialist fit the request: {query}",
                "criteria": {
                    "false": "this specialist cannot handle the query",
                    "true": "this specialist is a strong match to handle the query",
                },
            }
        }
        batch_states: List[Dict[str, Any]] = []
        for name, _ in shortlist:
            card = cards_map[name]
            skill_summaries = []
            for sk in (card.get("skills") or []):
                if isinstance(sk, Mapping):
                    skill_summaries.append(
                        f"{sk.get('name', sk.get('id', ''))}: {sk.get('description', '')} "
                        f"{' '.join(str(t) for t in (sk.get('tags') or []))}"
                    )
            batch_states.append(
                {
                    "agent_name": name,
                    "agent_keywords": name.replace("_", " ").replace("-", " "),
                    "description": str(card.get("description", "")),
                    "skills": skill_summaries[:12],
                    "modalities": sorted(_card_modalities(card)),
                }
            )

        raw_outs = self.engine.predict_batch(batch_states, agent_questions)
        total_in = 0
        ranked_candidates: List[Dict[str, Any]] = []
        max_bm25 = max((sc for _, sc in shortlist), default=0.0)

        for (name, b_sc), raw in zip(shortlist, raw_outs):
            total_in += int((raw.get("usage") or {}).get("input_tokens", 0))
            ans = (raw.get("answers") or {}).get("agent_match", {})
            _, probs = _extract_simplex_pure(ans, agent_questions["agent_match"])
            rel_prob = float(probs[1])
            card = cards_map[name]
            ranked_candidates.append(
                {
                    "name": name,
                    "url": card.get("url"),
                    "description": card.get("description", ""),
                    "relevance_prob": round(rel_prob, 6),
                    "bm25_score": round(b_sc, 4),
                    "modalities": sorted(_card_modalities(card)),
                    "skills": [
                        str(sk.get("id") or sk.get("name") or "")
                        for sk in (card.get("skills") or [])
                        if isinstance(sk, Mapping)
                    ],
                    "card": dict(card),
                    "_sort_key": (
                        -rel_prob,
                        -(b_sc / max_bm25 if max_bm25 > 0.0 else 0.0),
                        name,
                    ),
                }
            )

        ranked_candidates.sort(key=lambda c: c["_sort_key"])
        for c in ranked_candidates:
            c.pop("_sort_key", None)

        top_candidates = ranked_candidates[:eff_top_k]
        best = top_candidates[0] if top_candidates else None

        if best is None or best["relevance_prob"] < eff_min_prob:
            gate = ActionGate.ABSTAIN
            selected_agent = None
            top_p = best["relevance_prob"] if best is not None else 0.0
            reason = f"max_agent_relevance_below_threshold:{top_p:.4f}<{eff_min_prob:.4f}"
        else:
            gate = ActionGate.COMMIT
            selected_agent = dict(best["card"])
            reason = "calibrated_agent_match"

        return AgentRouteResult(
            selected_agent=selected_agent,
            candidates=top_candidates,
            gate=gate,
            reason=reason,
            audit_trace={
                "router_model": self.engine.model_id,
                "total_agents": len(cards_map),
                "eligible_agents": len(eligible_names),
                "filtered_agents": filtered_agents,
                "shortlist_count": len(shortlist),
                "required_modality": required_modality,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            usage={"input_tokens": total_in, "output_tokens": 0},
        )
