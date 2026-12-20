"""
campy-benchmarks / provenance_recall / external_runner.py
Thin external-memory adapters (Mem0, Zep, and an offline stub) that run the
exact same `provenance_recall` scenarios, scorer, and aggregator as Campy.

Usage:
    python -m provenance_recall.external_runner --adapter stub --smoke
    python -m provenance_recall.external_runner --adapter mem0 --out results/mem0_provenance.json
    python -m provenance_recall.external_runner --adapter zep --out results/zep_provenance.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from provenance_recall.dataset import ProvenanceScenario, get_provenance_scenarios
from provenance_recall.runner import aggregate, score_probe
from provenance_recall.scoring import PROVENANCE_SCORER_VERSION, run_date_anchors


class ExternalMemoryAdapter(ABC):
    """Minimal adapter contract for running provenance_recall against non-Campy memory systems."""

    name: str = "external"

    @abstractmethod
    def reset(self, scenario_id: str) -> None:
        """Start a fresh isolated store/namespace for one scenario."""

    @abstractmethod
    def ingest_turn(
        self,
        *,
        role: str,
        content: str,
        session_id: str,
        occurred_at: Optional[str] = None,
        source_app: Optional[str] = None,
        source_title: Optional[str] = None,
    ) -> None:
        """Write one conversational turn into the external memory system."""

    @abstractmethod
    def answer(self, question: str, *, session_id: str) -> str:
        """Retrieve memory for `question` and produce a natural-language answer."""

    def certify_fact(self, query: str, certified_by: str = "operator") -> bool:
        """Optional #610 hook: most external memory systems lack certified-node locks."""
        return False

    def pending_conflicts(self) -> int:
        """Optional #610 hook: count of pending certified-fact conflicts."""
        return 0


class StubBaselineAdapter(ExternalMemoryAdapter):
    """Deterministic offline stub (plain concatenation, no provenance/staleness/certification).

    Useful for verifying the external runner pipeline end-to-end without API keys.
    """

    name = "stub"

    def __init__(self) -> None:
        self._turns: List[str] = []

    def reset(self, scenario_id: str) -> None:
        self._turns = []

    def ingest_turn(self, *, role: str, content: str, session_id: str,
                    occurred_at: Optional[str] = None, source_app: Optional[str] = None,
                    source_title: Optional[str] = None) -> None:
        if role == "user":
            self._turns.append(content)

    def answer(self, question: str, *, session_id: str) -> str:
        return " ".join(self._turns[-3:]) if self._turns else "I don't know."


class Mem0Adapter(ExternalMemoryAdapter):
    """Thin adapter for Mem0 (`pip install mem0ai`).

    Supports either OpenAI (default when `OPENAI_API_KEY` is set) or 100% local Ollama
    via `--ollama-model llama3.1:8b` (using Ollama for LLM + embeddings and an isolated
    per-scenario temporary Qdrant store).
    """

    name = "mem0"

    def __init__(self, model: str = "gpt-4o-mini", *, ollama_model: Optional[str] = None,
                 ollama_url: str = "http://127.0.0.1:11434") -> None:
        try:
            from mem0 import Memory  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Mem0Adapter requires `pip install mem0ai`.") from exc
        self._memory_cls = Memory
        self._model = ollama_model or model
        self._ollama_model = ollama_model
        self._ollama_url = ollama_url.rstrip("/")
        self._mem: Any = None
        self._user_id: str = ""
        self._tmp_dir: Any = None

    def reset(self, scenario_id: str) -> None:
        import tempfile
        if self._mem is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="mem0_prov_")
            if self._ollama_model:
                cfg = {
                    "llm": {
                        "provider": "ollama",
                        "config": {
                            "model": self._ollama_model,
                            "temperature": 0.0,
                            "ollama_base_url": self._ollama_url,
                        },
                    },
                    "embedder": {
                        "provider": "huggingface",
                        "config": {
                            "model": "sentence-transformers/all-MiniLM-L6-v2",
                        },
                    },
                    "vector_store": {
                        "provider": "qdrant",
                        "config": {
                            "collection_name": "provenance_recall",
                            "path": self._tmp_dir.name,
                            "embedding_model_dims": 384,
                        },
                    },
                }
                self._mem = self._memory_cls.from_config(cfg)
            else:
                self._mem = self._memory_cls()
        self._user_id = f"prov_{scenario_id}_{uuid.uuid4().hex[:8]}"

    def ingest_turn(self, *, role: str, content: str, session_id: str,
                    occurred_at: Optional[str] = None, source_app: Optional[str] = None,
                    source_title: Optional[str] = None) -> None:
        metadata: Dict[str, Any] = {"session_id": session_id}
        if occurred_at:
            metadata["occurred_at"] = occurred_at
        if source_app:
            metadata["source_app"] = source_app
        if source_title:
            metadata["source_title"] = source_title
        self._mem.add([{"role": role, "content": content}], user_id=self._user_id, metadata=metadata)

    def answer(self, question: str, *, session_id: str) -> str:
        try:
            hits = self._mem.search(question, filters={"user_id": self._user_id}, limit=8)
        except TypeError:
            hits = self._mem.search(question, user_id=self._user_id, limit=8)
        items = hits.get("results", hits) if isinstance(hits, dict) else hits
        context = "\n".join(f"- {h.get('memory', h)}" for h in (items or []))
        return _synthesize_answer(
            question, context, model=self._model,
            base_url=f"{self._ollama_url}/v1" if self._ollama_model else None,
            api_key="ollama" if self._ollama_model else None,
        )


class ZepAdapter(ExternalMemoryAdapter):
    """Thin adapter for Zep (`pip install zep-cloud`, requires `ZEP_API_KEY`)."""

    name = "zep"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        try:
            from zep_cloud.client import Zep  # type: ignore
            from zep_cloud.types import Message as ZepMessage  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ZepAdapter requires `pip install zep-cloud`.") from exc
        api_key = os.environ.get("ZEP_API_KEY")
        if not api_key:
            raise RuntimeError("ZepAdapter requires ZEP_API_KEY in the environment.")
        self._client = Zep(api_key=api_key)
        self._msg_cls = ZepMessage
        self._model = model
        self._user_id = ""

    def reset(self, scenario_id: str) -> None:
        self._user_id = f"prov_{scenario_id}_{uuid.uuid4().hex[:8]}"
        self._client.user.add(user_id=self._user_id)

    def ingest_turn(self, *, role: str, content: str, session_id: str,
                    occurred_at: Optional[str] = None, source_app: Optional[str] = None,
                    source_title: Optional[str] = None) -> None:
        sid = f"{self._user_id}_{session_id}"
        try:
            self._client.memory.add_session(session_id=sid, user_id=self._user_id)
        except Exception:
            pass  # session may already exist
        self._client.memory.add(
            session_id=sid,
            messages=[self._msg_cls(role_type=role, content=content)],
        )

    def answer(self, question: str, *, session_id: str) -> str:
        res = self._client.graph.search(user_id=self._user_id, query=question, limit=8)
        edges = getattr(res, "edges", None) or []
        context = "\n".join(f"- {getattr(e, 'fact', str(e))}" for e in edges)
        return _synthesize_answer(question, context, model=self._model)


def _synthesize_answer(question: str, context: str, *, model: str = "gpt-4o-mini",
                       base_url: Optional[str] = None, api_key: Optional[str] = None) -> str:
    """Shared lightweight answer synthesizer for external memory backends."""
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("External synthesis requires `pip install openai`.") from exc
    kwargs: Dict[str, Any] = {}
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    client = OpenAI(**kwargs)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": "Answer concisely using ONLY the retrieved memory below. If unknown, say so."},
            {"role": "user", "content": f"Retrieved memory:\n{context or '(none)'}\n\nQuestion: {question}"},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def run_external_provenance(
    adapter: ExternalMemoryAdapter,
    *,
    smoke: bool = False,
    log=print,
) -> Dict[str, Any]:
    scenarios: List[ProvenanceScenario] = get_provenance_scenarios(smoke=smoke)
    details: List[Dict[str, Any]] = []
    for sc in scenarios:
        log(f"  [{adapter.name}] {sc.id} ({len(sc.probes)} probes)")
        adapter.reset(sc.id)
        cert_hook = sc.certify_after_session
        for sess in sc.sessions:
            for t in sess.turns:
                adapter.ingest_turn(
                    role=t.role, content=t.content, session_id=sess.id,
                    occurred_at=t.occurred_at, source_app=sess.source_app,
                    source_title=sess.source_title,
                )
            if cert_hook and sess.id == cert_hook.get("session_id"):
                adapter.certify_fact(cert_hook.get("query") or "", cert_hook.get("certified_by") or "operator")

        anchors_now = run_date_anchors(datetime.now(timezone.utc).date()) if sc.undated else []
        for p in sc.probes:
            t0 = time.perf_counter()
            if p.kind == "certified_conflict":
                count = adapter.pending_conflicts()
                scored = {
                    "passed": count >= 1,
                    "reason": "conflict_flagged" if count >= 1 else "no_conflict_flagged",
                }
                ans = f"{count} pending conflict(s) flagged"
            else:
                ans = adapter.answer(p.question, session_id=f"{sc.id}_{p.id}_eval")
                scored = score_probe(p, ans, p.anchors or anchors_now, sc.undated)
            lat = (time.perf_counter() - t0) * 1000.0
            details.append({
                "id": p.id, "scenario": sc.id, "bucket": p.bucket, "kind": p.kind,
                "failure_mode": p.failure_mode, "undated": sc.undated,
                "question": p.question, "expected": p.expected, "rubric": p.rubric,
                "answer": ans, **scored, "latency_ms": round(lat, 1),
            })

    lat = [d["latency_ms"] for d in details if d.get("latency_ms") is not None]
    return {
        "suite": "provenance_recall",
        "adapter": adapter.name,
        "scorer_version": PROVENANCE_SCORER_VERSION,
        "scenarios": len(scenarios),
        "probes": len(details),
        **aggregate(details),
        "avg_latency_ms": round(sum(lat) / len(lat), 2) if lat else None,
        "details": details,
    }


def _build_adapter(name: str, model: str, ollama_model: Optional[str] = None) -> ExternalMemoryAdapter:
    if name == "stub":
        return StubBaselineAdapter()
    if name == "mem0":
        return Mem0Adapter(model=model, ollama_model=ollama_model)
    if name == "zep":
        return ZepAdapter(model=model)
    raise ValueError(f"Unknown adapter: {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run provenance_recall against an external memory adapter.")
    ap.add_argument("--adapter", choices=["stub", "mem0", "zep"], required=True)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--ollama-model", default=None, help="Run Mem0 fully locally via Ollama (e.g. llama3.1:8b).")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = run_external_provenance(_build_adapter(args.adapter, args.model, args.ollama_model), smoke=args.smoke)
    summary = {k: v for k, v in res.items() if k != "details"}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
