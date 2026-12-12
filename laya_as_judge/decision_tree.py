"""Hierarchical Decisions, Conditional Question DAGs & >255-Option Scaling.

Provides `HierarchicalDecisionEngine` built on `BaseDecisionEngine` with zero
new mandatory dependencies:
  1. `decide_tree(state, tree, beam_width=2, min_top1_prob=0.55)`:
     Taxonomy beam search with geometric-mean path probabilities and automatic
     backoff to the confident parent node when child confidence drops below
     ``min_top1_prob``.
  2. `decide_dag(state, nodes)`:
     Topological wave execution of conditional question DAGs where nodes
     declare ``depends_on: {parent_q: expected_value}`` — short-circuiting
     skipped branches with zero wasted inference calls.
  3. `decide_multi_label(state, question, options, threshold=0.5)`:
     Native ``multi_choice`` multi-label classification returning all calibrated
     holding labels (`selected`, `scores`, `abstained`).
  4. `decide_large_choice(state, question, options, chunk_size=32, shortlist_k=16)`:
     Coarse-to-fine BM25 + chunked tournament selection scaling cleanly to
     >255–1,000+ options (eliminating TypeSafe Jev's 255-option cap).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .engine.base import BaseDecisionEngine, serialize_state
from .model_router import _entropy_confidence, _extract_simplex_pure
from .tool_router import BM25Index


def _geo_mean(probs: Sequence[float]) -> float:
    """Numerically stable geometric mean of probabilities in (0, 1]."""
    if not probs:
        return 0.0
    log_sum = sum(math.log(max(1e-12, float(p))) for p in probs)
    return math.exp(log_sum / len(probs))


def _joint_prob(probs: Sequence[float]) -> float:
    if not probs:
        return 0.0
    prod = 1.0
    for p in probs:
        prod *= max(0.0, float(p))
    return prod


def _extract_tree_children(
    subtree: Any,
) -> Tuple[List[str], Dict[str, Any], Dict[str, Optional[str]]]:
    """Normalize a taxonomy node into (child_labels, child_subtrees, child_descriptions)."""
    if subtree is None:
        return [], {}, {}
    if isinstance(subtree, Mapping):
        labels: List[str] = []
        subtrees: Dict[str, Any] = {}
        descs: Dict[str, Optional[str]] = {}
        for k, v in subtree.items():
            key = str(k)
            if key == "_description":
                continue
            labels.append(key)
            if isinstance(v, Mapping):
                descs[key] = str(v["_description"]) if "_description" in v else None
                subtrees[key] = v
            elif isinstance(v, (list, tuple)):
                descs[key] = None
                subtrees[key] = list(v)
            elif isinstance(v, str):
                descs[key] = v
                subtrees[key] = None
            else:
                descs[key] = None
                subtrees[key] = None
        return labels, subtrees, descs
    if isinstance(subtree, (list, tuple)):
        labels = [str(item) for item in subtree]
        return labels, {lbl: None for lbl in labels}, {lbl: None for lbl in labels}
    return [], {}, {}


def _normalize_options(
    options: Union[Sequence[str], Mapping[str, Optional[str]]],
) -> Tuple[List[str], Dict[str, Optional[str]]]:
    """Normalize options into ordered unique labels and optional descriptions."""
    if isinstance(options, Mapping):
        labels = [str(k) for k in options.keys()]
        descs = {str(k): (str(v) if v not in (None, "") else None) for k, v in options.items()}
        return labels, descs
    labels = []
    seen: Set[str] = set()
    for item in options:
        lbl = str(item)
        if lbl not in seen:
            seen.add(lbl)
            labels.append(lbl)
    return labels, {lbl: None for lbl in labels}


@dataclass
class _BeamState:
    path: List[str]
    step_probs: List[float]
    subtree: Any
    backed_off: bool = False
    backoff_reason: Optional[str] = None
    terminal: bool = False

    @property
    def geo_mean_prob(self) -> float:
        return _geo_mean(self.step_probs)

    @property
    def joint_prob(self) -> float:
        return _joint_prob(self.step_probs)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "path": list(self.path),
            "full_path": "/".join(self.path),
            "probability": round(self.geo_mean_prob, 6),
            "joint_probability": round(self.joint_prob, 6),
            "step_probabilities": [round(p, 6) for p in self.step_probs],
            "backed_off": self.backed_off,
            "backoff_reason": self.backoff_reason,
        }


def _canonical_value_from_answer(ans: Mapping[str, Any], qspec: Mapping[str, Any]) -> Any:
    """Extract comparable scalar verdict (bool / str / float) from a canonical answer."""
    qtype = qspec["type"]
    labels, probs = _extract_simplex_pure(ans, qspec)
    if qtype == "noul":
        return float(probs[1]) >= 0.5
    if qtype == "score":
        return sum(i * p for i, p in enumerate(probs))
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    return labels[best_idx]


def _dependency_satisfied(
    parent_answer: Mapping[str, Any],
    parent_qspec: Mapping[str, Any],
    expected: Any,
) -> bool:
    """Evaluate whether a parent DAG node's answer satisfies ``expected``."""
    if callable(expected):
        return bool(expected(parent_answer))

    qtype = parent_qspec["type"]
    val = _canonical_value_from_answer(parent_answer, parent_qspec)

    if isinstance(expected, Mapping):
        # Support threshold comparisons on score or noul prob_true
        if qtype == "noul":
            _, probs = _extract_simplex_pure(parent_answer, parent_qspec)
            num_val = float(probs[1])
        elif qtype == "score":
            num_val = float(val)
        else:
            return False
        for op, target in expected.items():
            t = float(target)
            if op == "gte" and not (num_val >= t):
                return False
            elif op == "gt" and not (num_val > t):
                return False
            elif op == "lte" and not (num_val <= t):
                return False
            elif op == "lt" and not (num_val < t):
                return False
            elif op == "eq" and not (abs(num_val - t) <= 1e-9):
                return False
        return True

    if isinstance(expected, (list, tuple, set, frozenset)):
        return val in expected

    if isinstance(expected, bool) and qtype == "noul":
        return bool(val) is expected

    return val == expected


class HierarchicalDecisionEngine:
    """Hierarchical taxonomy beam search, conditional DAGs, multi-label & >255-option scaling."""

    def __init__(
        self,
        engine: BaseDecisionEngine,
        *,
        default_min_top1_prob: float = 0.55,
    ) -> None:
        self.engine = engine
        self.default_min_top1_prob = float(default_min_top1_prob)

    def _run_choice_step(
        self,
        state: Any,
        instructions: str,
        labels: Sequence[str],
        descs: Mapping[str, Optional[str]],
        path_prefix: Optional[Sequence[str]] = None,
    ) -> Tuple[List[float], int]:
        """Run one calibrated `choice` decision over ``labels``."""
        if len(labels) == 1:
            return [1.0], 0
        criteria = {lbl: descs.get(lbl) for lbl in labels}
        qspec: Dict[str, Any] = {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
        eval_state: Any = state
        if path_prefix:
            if isinstance(state, Mapping):
                eval_state = {**dict(state), "_taxonomy_path": " > ".join(path_prefix)}
            else:
                eval_state = {"input": state, "_taxonomy_path": " > ".join(path_prefix)}
        raw = self.engine.predict(eval_state, {"node": qspec})
        in_tokens = int((raw.get("usage") or {}).get("input_tokens", 0))
        ans = (raw.get("answers") or {}).get("node", {})
        _, probs = _extract_simplex_pure(ans, qspec)
        return probs, in_tokens

    def decide_tree(
        self,
        state: Union[str, Mapping[str, Any], Sequence[Any]],
        tree: Union[Mapping[str, Any], Sequence[str]],
        *,
        beam_width: int = 2,
        min_top1_prob: Optional[float] = None,
        instructions: Optional[str] = None,
        max_depth: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Traverse a hierarchical taxonomy via beam search with geometric-mean scoring.

        Automatically backs off to the confident parent node when child confidence
        falls below ``min_top1_prob``.
        """
        t0 = time.perf_counter()
        eff_beam = max(1, int(beam_width))
        eff_min_prob = (
            float(min_top1_prob) if min_top1_prob is not None else self.default_min_top1_prob
        )
        base_instr = instructions or "Classify the input into the best matching taxonomy category:"

        root_labels, root_subtrees, root_descs = _extract_tree_children(tree)
        if not root_labels:
            return {
                "path": [],
                "label": None,
                "full_path": "",
                "probability": 0.0,
                "joint_probability": 0.0,
                "step_probabilities": [],
                "backed_off": False,
                "backoff_reason": "empty_tree",
                "abstained": True,
                "beams": [],
                "inference_calls": 0,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        total_in = 0
        calls = 0

        root_probs, in_tok = self._run_choice_step(state, base_instr, root_labels, root_descs)
        total_in += in_tok
        calls += 1 if len(root_labels) > 1 else 0

        ranked_root = sorted(
            zip(root_labels, root_probs),
            key=lambda pair: (-pair[1], pair[0]),
        )
        top_root_prob = ranked_root[0][1]

        if top_root_prob < eff_min_prob:
            beams_out = [
                _BeamState(
                    path=[lbl],
                    step_probs=[prob],
                    subtree=None,
                    backed_off=True,
                    backoff_reason=f"root_confidence_below_threshold:{top_root_prob:.4f}<{eff_min_prob:.4f}",
                    terminal=True,
                ).to_summary()
                for lbl, prob in ranked_root[:eff_beam]
            ]
            return {
                "path": [],
                "label": None,
                "full_path": "",
                "probability": round(top_root_prob, 6),
                "joint_probability": round(top_root_prob, 6),
                "step_probabilities": [],
                "backed_off": True,
                "backoff_reason": f"root_confidence_below_threshold:{top_root_prob:.4f}<{eff_min_prob:.4f}",
                "abstained": True,
                "beams": beams_out,
                "inference_calls": calls,
                "usage": {"input_tokens": total_in, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        active_beams: List[_BeamState] = []
        for lbl, prob in ranked_root[:eff_beam]:
            child_labels, _, _ = _extract_tree_children(root_subtrees.get(lbl))
            is_leaf = len(child_labels) == 0 or (max_depth is not None and max_depth <= 1)
            active_beams.append(
                _BeamState(
                    path=[lbl],
                    step_probs=[prob],
                    subtree=root_subtrees.get(lbl),
                    terminal=is_leaf,
                )
            )

        depth = 1
        while any(not b.terminal for b in active_beams):
            if max_depth is not None and depth >= max_depth:
                for b in active_beams:
                    b.terminal = True
                break

            next_beams: List[_BeamState] = []
            for beam in active_beams:
                if beam.terminal:
                    next_beams.append(beam)
                    continue

                child_labels, child_subtrees, child_descs = _extract_tree_children(beam.subtree)
                if not child_labels:
                    beam.terminal = True
                    next_beams.append(beam)
                    continue

                step_instr = (
                    f"{base_instr} (parent path: {' > '.join(beam.path)}; select the best child)"
                )
                child_probs, in_tok = self._run_choice_step(
                    state, step_instr, child_labels, child_descs, path_prefix=beam.path
                )
                total_in += in_tok
                calls += 1 if len(child_labels) > 1 else 0

                ranked_children = sorted(
                    zip(child_labels, child_probs),
                    key=lambda pair: (-pair[1], pair[0]),
                )
                top_child_prob = ranked_children[0][1]

                # Automatic parent backoff when child confidence drops below min_top1_prob!
                if top_child_prob < eff_min_prob:
                    next_beams.append(
                        _BeamState(
                            path=list(beam.path),
                            step_probs=list(beam.step_probs),
                            subtree=None,
                            backed_off=True,
                            backoff_reason=(
                                f"child_confidence_below_threshold:"
                                f"{top_child_prob:.4f}<{eff_min_prob:.4f}"
                            ),
                            terminal=True,
                        )
                    )
                    continue

                for c_lbl, c_prob in ranked_children[:eff_beam]:
                    sub = child_subtrees.get(c_lbl)
                    grand_labels, _, _ = _extract_tree_children(sub)
                    is_leaf = len(grand_labels) == 0
                    next_beams.append(
                        _BeamState(
                            path=beam.path + [c_lbl],
                            step_probs=beam.step_probs + [c_prob],
                            subtree=sub,
                            backed_off=False,
                            terminal=is_leaf,
                        )
                    )

            next_beams.sort(
                key=lambda b: (-b.geo_mean_prob, -b.joint_prob, -len(b.path), "/".join(b.path))
            )
            active_beams = next_beams[:eff_beam]
            depth += 1

        active_beams.sort(
            key=lambda b: (-b.geo_mean_prob, -b.joint_prob, -len(b.path), "/".join(b.path))
        )
        best = active_beams[0]
        return {
            "path": list(best.path),
            "label": best.path[-1] if best.path else None,
            "full_path": "/".join(best.path),
            "probability": round(best.geo_mean_prob, 6),
            "joint_probability": round(best.joint_prob, 6),
            "step_probabilities": [round(p, 6) for p in best.step_probs],
            "backed_off": best.backed_off,
            "backoff_reason": best.backoff_reason,
            "abstained": len(best.path) == 0,
            "beams": [b.to_summary() for b in active_beams],
            "inference_calls": calls,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def decide_dag(
        self,
        state: Union[str, Mapping[str, Any], Sequence[Any]],
        nodes: Union[Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
    ) -> Dict[str, Any]:
        """Execute a conditional question DAG, short-circuiting unmet branches.

        Each node may specify ``depends_on: {parent_q: expected_value}``.
        Nodes whose parent conditions are satisfied in the same topological wave
        are batched into a single `engine.predict` call; unmet branches are
        skipped with zero inference calls.
        """
        t0 = time.perf_counter()

        # Normalize nodes into ordered dict: node_id -> (qspec, depends_on)
        node_specs: Dict[str, Dict[str, Any]] = {}
        node_deps: Dict[str, Dict[str, Any]] = {}
        order_index: Dict[str, int] = {}

        if isinstance(nodes, Mapping):
            raw_items: List[Tuple[str, Mapping[str, Any]]] = [
                (str(k), v) for k, v in nodes.items()
            ]
        elif isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)):
            raw_items = []
            for idx, item in enumerate(nodes):
                if not isinstance(item, Mapping):
                    raise ValueError(f"DAG node at index {idx} must be a mapping")
                nid = str(item.get("id") or item.get("name") or f"node_{idx}")
                raw_items.append((nid, item))
        else:
            raise TypeError("nodes must be a mapping or sequence of node dicts")

        for idx, (nid, raw_spec) in enumerate(raw_items):
            if nid in node_specs:
                raise ValueError(f"Duplicate DAG node id '{nid}'")
            spec_copy = dict(raw_spec)
            deps = dict(spec_copy.pop("depends_on", None) or {})
            spec_copy.pop("id", None)
            spec_copy.pop("name", None)
            if spec_copy.get("type") == "bool":
                spec_copy["type"] = "noul"
            node_specs[nid] = spec_copy
            node_deps[nid] = deps
            order_index[nid] = idx

        # Validate dependencies and build adjacency for Kahn's topological sort
        in_degree: Dict[str, int] = {nid: 0 for nid in node_specs}
        children_map: Dict[str, List[str]] = {nid: [] for nid in node_specs}
        for nid, deps in node_deps.items():
            for parent_id in deps.keys():
                if parent_id not in node_specs:
                    raise ValueError(
                        f"DAG node '{nid}' depends on unknown parent node '{parent_id}'"
                    )
                children_map[parent_id].append(nid)
                in_degree[nid] += 1

        # Verify DAG acyclicity up front
        deg_check = dict(in_degree)
        q_check: deque[str] = deque(
            sorted((nid for nid, d in deg_check.items() if d == 0), key=lambda k: order_index[k])
        )
        visited_count = 0
        while q_check:
            curr = q_check.popleft()
            visited_count += 1
            for ch in children_map[curr]:
                deg_check[ch] -= 1
                if deg_check[ch] == 0:
                    q_check.append(ch)
        if visited_count != len(node_specs):
            raise ValueError("Cycle detected in conditional question DAG")

        # Execute topological waves with branch short-circuiting
        answers: Dict[str, Any] = {}
        executed: List[str] = []
        skipped: Dict[str, str] = {}
        total_in = 0
        inference_calls = 0
        waves_executed = 0

        ready: List[str] = sorted(
            (nid for nid, d in in_degree.items() if d == 0),
            key=lambda k: order_index[k],
        )

        while ready:
            runnable: List[str] = []
            for nid in ready:
                deps = node_deps[nid]
                skip_reason: Optional[str] = None
                for parent_id, expected in deps.items():
                    if parent_id in skipped:
                        skip_reason = f"parent_skipped:{parent_id}"
                        break
                    if not _dependency_satisfied(answers[parent_id], node_specs[parent_id], expected):
                        actual = _canonical_value_from_answer(answers[parent_id], node_specs[parent_id])
                        skip_reason = f"condition_unmet:{parent_id}={actual!r}!=expected({expected!r})"
                        break
                if skip_reason is not None:
                    skipped[nid] = skip_reason
                else:
                    runnable.append(nid)

            if runnable:
                wave_qs = {nid: node_specs[nid] for nid in runnable}
                raw = self.engine.predict(state, wave_qs)
                total_in += int((raw.get("usage") or {}).get("input_tokens", 0))
                inference_calls += 1
                waves_executed += 1
                raw_ans = raw.get("answers") or {}
                for nid in runnable:
                    answers[nid] = raw_ans.get(nid, {})
                    executed.append(nid)

            next_ready: List[str] = []
            for nid in ready:
                for ch in children_map[nid]:
                    in_degree[ch] -= 1
                    if in_degree[ch] == 0:
                        next_ready.append(ch)
            next_ready.sort(key=lambda k: order_index[k])
            ready = next_ready

        return {
            "answers": answers,
            "executed": executed,
            "skipped": skipped,
            "waves": waves_executed,
            "inference_calls": inference_calls,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def decide_multi_label(
        self,
        state: Union[str, Mapping[str, Any], Sequence[Any]],
        question: str,
        options: Union[Sequence[str], Mapping[str, Optional[str]]],
        *,
        threshold: float = 0.5,
        max_selected: Optional[int] = None,
        batch_chunk_size: int = 16,
    ) -> Dict[str, Any]:
        """Native `multi_choice` evaluation returning all calibrated holding labels."""
        t0 = time.perf_counter()
        labels, descs = _normalize_options(options)
        thresh = max(0.0, min(1.0, float(threshold)))
        if not labels:
            return {
                "selected": [],
                "scores": {},
                "abstained": True,
                "threshold": thresh,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        eval_state: Any = (
            {**dict(state), "_question": question}
            if isinstance(state, Mapping)
            else {"input": state, "_question": question}
        )

        scores: Dict[str, float] = {}
        total_in = 0
        chunk_n = max(1, int(batch_chunk_size))

        for start in range(0, len(labels), chunk_n):
            chunk = labels[start : start + chunk_n]
            q_chunk: Dict[str, Dict[str, Any]] = {}
            for lbl in chunk:
                desc = descs.get(lbl)
                instr = f"{lbl}: {desc}" if desc else f"Applies: {lbl}"
                q_chunk[lbl] = {
                    "type": "noul",
                    "instructions": instr,
                    "criteria": {
                        "false": f"label '{lbl}' does not apply",
                        "true": f"label '{lbl}' applies",
                    },
                }
            raw = self.engine.predict(eval_state, q_chunk)
            total_in += int((raw.get("usage") or {}).get("input_tokens", 0))
            ans_map = raw.get("answers") or {}
            for lbl in chunk:
                _, probs = _extract_simplex_pure(ans_map.get(lbl, {}), q_chunk[lbl])
                scores[lbl] = round(float(probs[1]), 6)

        passing = sorted(
            (lbl for lbl, sc in scores.items() if sc >= thresh),
            key=lambda lbl: (-scores[lbl], lbl),
        )
        if max_selected is not None and max_selected > 0:
            passing = passing[: int(max_selected)]

        return {
            "selected": passing,
            "scores": scores,
            "abstained": len(passing) == 0,
            "threshold": thresh,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def decide_large_choice(
        self,
        state: Union[str, Mapping[str, Any], Sequence[Any]],
        question: str,
        options: Union[Sequence[str], Mapping[str, Optional[str]]],
        *,
        chunk_size: int = 32,
        shortlist_k: int = 16,
        use_bm25_prefilter: bool = True,
        bm25_pool_k: int = 128,
    ) -> Dict[str, Any]:
        """Coarse-to-fine BM25 + batched tournament selection for >255–1,000+ options."""
        t0 = time.perf_counter()
        labels, descs = _normalize_options(options)
        total_options = len(labels)
        eff_chunk = max(2, int(chunk_size))
        eff_shortlist = max(2, min(eff_chunk, int(shortlist_k)))

        if total_options == 0:
            return {
                "choice": None,
                "probabilities": {},
                "confidence": 0.0,
                "top1_probability": 0.0,
                "margin": 0.0,
                "shortlist": [],
                "total_options": 0,
                "bm25_candidates": 0,
                "rounds": 0,
                "inference_calls": 0,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if total_options == 1:
            lbl = labels[0]
            return {
                "choice": lbl,
                "probabilities": {lbl: 1.0},
                "confidence": 1.0,
                "top1_probability": 1.0,
                "margin": 1.0,
                "shortlist": [lbl],
                "total_options": 1,
                "bm25_candidates": 1,
                "rounds": 0,
                "inference_calls": 0,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        total_in = 0
        calls = 0
        rounds = 0

        # Stage 1: Coarse BM25 lexical pre-filter for large option spaces (> bm25_pool_k)
        active_labels = list(labels)
        bm25_used = False
        pool_cap = max(eff_shortlist, int(bm25_pool_k))

        if use_bm25_prefilter and total_options > pool_cap:
            option_docs = [
                f"{lbl} {lbl.replace('_', ' ').replace('-', ' ')} {descs.get(lbl) or ''}"
                for lbl in labels
            ]
            bm25 = BM25Index().fit(option_docs, labels)
            query_str = f"{serialize_state(state)} {question}"
            scored = bm25.score_all(query_str)
            if scored:
                ranked_bm25 = sorted(
                    labels,
                    key=lambda lbl: (-scored.get(lbl, 0.0), lbl),
                )
                active_labels = ranked_bm25[:pool_cap]
                bm25_used = True

        bm25_candidate_count = len(active_labels)

        # Stage 2: Batched chunked tournament rounds narrowing active_labels -> <= shortlist_k
        max_chunks_per_call = 16
        while len(active_labels) > eff_shortlist:
            rounds += 1
            chunks = [
                active_labels[i : i + eff_chunk]
                for i in range(0, len(active_labels), eff_chunk)
            ]
            num_chunks = len(chunks)
            advancers_per_chunk = max(1, int(math.ceil(eff_shortlist / num_chunks)))
            # Ensure strictly shrinking pool across rounds
            if num_chunks * advancers_per_chunk >= len(active_labels):
                advancers_per_chunk = max(1, min(eff_chunk - 1, eff_shortlist // max(1, num_chunks)))

            next_pool: List[Tuple[str, float]] = []
            # Batch multiple independent chunks into one multi-question predict() call
            for batch_start in range(0, num_chunks, max_chunks_per_call):
                chunk_batch = chunks[batch_start : batch_start + max_chunks_per_call]
                batch_questions: Dict[str, Dict[str, Any]] = {}
                single_chunks: List[List[str]] = []
                chunk_qids: List[Tuple[str, List[str]]] = []

                for local_idx, chunk in enumerate(chunk_batch):
                    if len(chunk) == 1:
                        single_chunks.append(chunk)
                        continue
                    qid = f"tournament_r{rounds}_c{batch_start + local_idx}"
                    batch_questions[qid] = {
                        "type": "choice",
                        "instructions": question,
                        "criteria": {lbl: descs.get(lbl) for lbl in chunk},
                    }
                    chunk_qids.append((qid, chunk))

                for sc in single_chunks:
                    next_pool.append((sc[0], 1.0))

                if batch_questions:
                    raw = self.engine.predict(state, batch_questions)
                    total_in += int((raw.get("usage") or {}).get("input_tokens", 0))
                    calls += 1
                    raw_ans = raw.get("answers") or {}
                    for qid, chunk in chunk_qids:
                        _, probs = _extract_simplex_pure(
                            raw_ans.get(qid, {}), batch_questions[qid]
                        )
                        ranked_chunk = sorted(
                            zip(chunk, probs),
                            key=lambda pair: (-pair[1], pair[0]),
                        )
                        next_pool.extend(ranked_chunk[:advancers_per_chunk])

            # Deduplicate while keeping highest local probability
            best_by_lbl: Dict[str, float] = {}
            for lbl, p in next_pool:
                if lbl not in best_by_lbl or p > best_by_lbl[lbl]:
                    best_by_lbl[lbl] = p

            ordered_next = sorted(best_by_lbl.items(), key=lambda kv: (-kv[1], kv[0]))
            if len(ordered_next) >= len(active_labels):
                ordered_next = ordered_next[:eff_shortlist]
            active_labels = [lbl for lbl, _ in ordered_next]

        # Stage 3: Final calibrated choice pass over <= shortlist_k finalists
        rounds += 1
        final_probs, in_tok = self._run_choice_step(state, question, active_labels, descs)
        total_in += in_tok
        calls += 1 if len(active_labels) > 1 else 0

        _, conf, top1, margin = _entropy_confidence(final_probs)
        best_idx = max(range(len(final_probs)), key=lambda i: final_probs[i])
        winner = active_labels[best_idx]
        prob_dict = {lbl: round(float(p), 6) for lbl, p in zip(active_labels, final_probs)}

        return {
            "choice": winner,
            "probabilities": prob_dict,
            "confidence": round(conf, 6),
            "top1_probability": round(top1, 6),
            "margin": round(margin, 6),
            "shortlist": list(active_labels),
            "total_options": total_options,
            "bm25_prefilter_used": bm25_used,
            "bm25_candidates": bm25_candidate_count,
            "rounds": rounds,
            "inference_calls": calls,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
