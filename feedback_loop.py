# feedback_loop.py
# All feedback, logging, scoring, auto-fix logic
# Imported by rag_mcp_server.py
# ─────────────────────────────────────────────

import json
import logging
import os
import re
import time
import arxiv
import fitz
import chromadb

from datetime import datetime
from dataclasses import dataclass, field
from llama_index.core import (
    VectorStoreIndex, Document, StorageContext, Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

# When imported by rag_mcp_server, the root logger already has
# a file handler configured — this logger inherits it automatically.
log = logging.getLogger("feedback_loop")

# ─────────────────────────────────────────────
# CONFIG — imported by both files
# ─────────────────────────────────────────────
CHROMA_PATH  = "D:\\chroma_db"
FEEDBACK_DIR = "D:\\feedback"
FEEDBACK_LOG = f"{FEEDBACK_DIR}/query_log.jsonl"
PAPERS_META  = "D:\\papers\\metadata.json"

THRESHOLDS = {
    "context_relevance":   0.45,
    "context_sufficiency": 0.40,
    "faithfulness":        0.60,
    "answer_relevance":    0.50,
    "min_chunks":          2,
    "auto_rechunk_below":  0.30,
    "auto_download_below": 0.20,
    "failures_before_fix": 3,
}

SHARD_ARXIV_QUERY = {
    "shard_rag":           "retrieval augmented generation RAG",
    "shard_hallucination": "hallucination LLM detection mitigation",
    "shard_vector_db":     "vector database embedding search",
    "shard_llm":           "large language model transformer",
    "shard_observability": "LLM observability monitoring evaluation",
    "shard_harness":       "LLM evaluation harness benchmark",
}

os.makedirs(FEEDBACK_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────
@dataclass
class ChunkScore:
    text:      str
    source:    str
    authors:   str
    published: str
    relevance: float
    passed:    bool


@dataclass
class RAGEvaluation:
    question:            str
    shard:               str
    chunks:              list
    context_relevance:   float
    context_sufficiency: float
    faithfulness:        float
    answer_relevance:    float
    overall_score:       float
    gate_passed:         bool
    gate_decision:       str
    warnings:            list = field(default_factory=list)
    answer:              str  = ""
    auto_fix_triggered:  bool = False
    auto_fix_result:     str  = ""


# ─────────────────────────────────────────────
# RAG SCORER
# ─────────────────────────────────────────────
class RAGScorer:

    def __init__(self, embed_model=None):
        # embed_model is an OpenAIEmbedding pointing at LM Studio.
        # We use cosine similarity over its embeddings as a drop-in
        # replacement for the old HuggingFace cross-encoder, so no
        # network traffic leaves LM Studio.
        self.embed_model = embed_model

    @staticmethod
    def _cosine_sim(a, b) -> float:
        import numpy as np
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        return float(np.dot(a, b) / denom)

    def _embed_pairs(self, question: str, texts: list):
        """Return (q_emb, [chunk_embs]) via LM Studio, or (None, [None,...]) on failure."""
        if not self.embed_model:
            return None, [None] * len(texts)
        try:
            q_emb = self.embed_model.get_text_embedding(question)
            chunk_embs = self.embed_model.get_text_embedding_batch(texts)
            return q_emb, chunk_embs
        except Exception as e:
            log.warning("LM Studio embedding call failed: %s — using retriever score", e)
            return None, [None] * len(texts)

    def score_context_relevance(
        self,
        question: str,
        chunks: list
    ) -> list[ChunkScore]:
        texts = [node.text[:512] for node in chunks]
        q_emb, chunk_embs = self._embed_pairs(question, texts)

        scored = []
        for node, text, t_emb in zip(chunks, texts, chunk_embs):
            if q_emb is not None and t_emb is not None:
                score = max(0.0, min(1.0, self._cosine_sim(q_emb, t_emb)))
            else:
                # Fallback: retriever's fused score (RRF, not normalised)
                score = float(node.score or 0)

            scored.append(ChunkScore(
                text      = text,
                source    = node.metadata.get("title",    "?"),
                authors   = node.metadata.get("authors",  "?"),
                published = node.metadata.get("published","?"),
                relevance = round(score, 4),
                passed    = score >= THRESHOLDS["context_relevance"]
            ))
        return scored

    def score_context_sufficiency(
        self,
        question: str,
        chunks: list[ChunkScore]
    ) -> float:
        good = [c for c in chunks if c.passed]
        if not good:
            return 0.0
        context = "\n\n".join(
            f"[{i+1}]: {c.text[:300]}"
            for i, c in enumerate(good[:4])
        )
        prompt = (
            f"Rate 0.0-1.0: does this context sufficiently "
            f"answer the question?\n"
            f"Question: {question}\n"
            f"Context: {context}\n"
            f"Reply with ONLY a number."
        )
        try:
            r = Settings.llm.complete(prompt)
            m = re.search(r"0?\.\d+|[01]\.0*", r.text)
            return float(m.group()) if m else 0.5
        except Exception:
            return 0.5

    def score_faithfulness(
        self,
        answer: str,
        chunks: list[ChunkScore]
    ) -> float:
        if not chunks or not answer:
            return 0.0
        context = "\n\n".join(
            f"[{i+1}]: {c.text[:300]}"
            for i, c in enumerate(chunks[:4])
        )
        prompt = (
            f"Rate 0.0-1.0: is this answer faithful "
            f"to the sources?\n"
            f"Sources: {context}\n"
            f"Answer: {answer[:600]}\n"
            f"Reply with ONLY a number."
        )
        try:
            r = Settings.llm.complete(prompt)
            m = re.search(r"0?\.\d+|[01]\.0*", r.text)
            return float(m.group()) if m else 0.5
        except Exception:
            return 0.5

    def score_answer_relevance(
        self,
        question: str,
        answer:   str
    ) -> float:
        if not answer:
            return 0.0
        if not self.embed_model:
            return 0.5
        try:
            q_emb = self.embed_model.get_text_embedding(question)
            a_emb = self.embed_model.get_text_embedding(answer[:512])
            sim = self._cosine_sim(q_emb, a_emb)
            return round(max(0.0, min(1.0, sim)), 4)
        except Exception as e:
            log.warning("LM Studio embedding for answer relevance failed: %s", e)
            return 0.5

    def evaluate(
        self,
        question: str,
        shard:    str,
        chunks:   list,
        answer:   str
    ) -> RAGEvaluation:
        scored  = self.score_context_relevance(question, chunks)
        suff    = self.score_context_sufficiency(question, scored)
        faith   = self.score_faithfulness(answer, scored)
        ans_rel = self.score_answer_relevance(question, answer)
        avg_rel = round(
            sum(c.relevance for c in scored) /
            max(len(scored), 1), 4
        )
        overall = round(
            avg_rel * 0.15 + suff    * 0.25 +
            faith   * 0.40 + ans_rel * 0.20, 4
        )

        warnings = []
        t = THRESHOLDS
        if avg_rel < t["context_relevance"]:
            warnings.append(
                f"⚠️ Low context relevance ({avg_rel:.2f})"
            )
        if suff < t["context_sufficiency"]:
            warnings.append(
                f"⚠️ Low sufficiency ({suff:.2f})"
            )
        if faith < t["faithfulness"]:
            warnings.append(
                f"🚨 Low faithfulness ({faith:.2f}) "
                f"— possible hallucination"
            )
        if ans_rel < t["answer_relevance"]:
            warnings.append(
                f"⚠️ Low answer relevance ({ans_rel:.2f})"
            )

        decision = (
            "BLOCK" if (
                faith   < t["faithfulness"] or
                avg_rel < 0.20
            )
            else "WARN" if warnings
            else "PASS"
        )

        return RAGEvaluation(
            question            = question,
            shard               = shard,
            chunks              = scored,
            context_relevance   = avg_rel,
            context_sufficiency = suff,
            faithfulness        = faith,
            answer_relevance    = ans_rel,
            overall_score       = overall,
            gate_passed         = decision != "BLOCK",
            gate_decision       = decision,
            warnings            = warnings,
            answer              = answer
        )


# ─────────────────────────────────────────────
# FEEDBACK LOOP
# ─────────────────────────────────────────────
class FeedbackLoop:

    def __init__(self, indices: dict):
        self.indices = indices

    def process(self, eval: RAGEvaluation) -> RAGEvaluation:
        self._log(eval)

        needs_fix, reason = self._needs_fix(eval)
        if needs_fix:
            fail_count = self._recent_failures(eval.shard)
            log.warning(
                "shard=%s failed %d times, reason=%s",
                eval.shard, fail_count, reason
            )
            if fail_count >= THRESHOLDS["failures_before_fix"]:
                log.warning("auto-fix triggered: %s", eval.shard)
                fix_result = self._auto_fix(eval, reason)
                self._reload_shard(eval.shard)
                eval.auto_fix_triggered = True
                eval.auto_fix_result    = fix_result

        return eval

    def _log(self, eval: RAGEvaluation):
        entry = {
            "timestamp":           datetime.now().isoformat(),
            "question":            eval.question,
            "shard":               eval.shard,
            "gate_decision":       eval.gate_decision,
            "context_relevance":   eval.context_relevance,
            "context_sufficiency": eval.context_sufficiency,
            "faithfulness":        eval.faithfulness,
            "answer_relevance":    eval.answer_relevance,
            "overall_score":       eval.overall_score,
            "chunks_total":        len(eval.chunks),
            "chunks_passed":       sum(
                1 for c in eval.chunks if c.passed
            ),
            "best_chunk_score":    max(
                (c.relevance for c in eval.chunks), default=0
            ),
            "failed_sources": [
                {"title": c.source, "relevance": c.relevance}
                for c in eval.chunks if not c.passed
            ]
        }
        with open(FEEDBACK_LOG, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _needs_fix(
        self, eval: RAGEvaluation
    ) -> tuple[bool, str]:
        best = max(
            (c.relevance for c in eval.chunks), default=0
        )
        avg  = eval.context_relevance

        if not eval.chunks:
            return True, "no_chunks"
        if (best < THRESHOLDS["auto_rechunk_below"]
                and eval.gate_decision == "BLOCK"):
            return True, "rechunk"
        if (avg < THRESHOLDS["auto_download_below"]
                and eval.gate_decision == "BLOCK"):
            return True, "download"
        if (eval.faithfulness < 0.30
                and eval.gate_decision == "BLOCK"):
            return True, "low_faithfulness"

        return False, ""

    def _recent_failures(
        self,
        shard:  str,
        window: int = 10
    ) -> int:
        if not os.path.exists(FEEDBACK_LOG):
            return 0
        entries = []
        with open(FEEDBACK_LOG) as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue
        recent = [
            e for e in entries
            if e.get("shard") == shard
        ][-window:]
        return sum(
            1 for e in recent
            if e.get("gate_decision") == "BLOCK"
        )

    def _auto_fix(
        self,
        eval:   RAGEvaluation,
        reason: str
    ) -> str:
        if reason == "rechunk":
            failed = [
                c.source for c in eval.chunks
                if not c.passed
            ]
            return "\n".join(
                self._rechunk_paper(src, eval.shard)
                for src in failed[:2]
            )
        elif reason in ("download", "no_chunks"):
            base  = SHARD_ARXIV_QUERY.get(
                eval.shard, eval.shard
            )
            query = f"{base} {eval.question[:50]}"
            return self._download_papers(
                query, eval.shard, n=15
            )
        elif reason == "low_faithfulness":
            return (
                f"⚠️ Low faithfulness on {eval.shard} — "
                f"LLM temperature issue, not data issue. "
                f"Lower temperature in LM Studio."
            )
        return f"No fix for reason: {reason}"

    def _rechunk_paper(
        self,
        source_title:       str,
        shard:              str,
        current_chunk_size: int = 512
    ) -> str:
        if not os.path.exists(PAPERS_META):
            return f"❌ No metadata at {PAPERS_META}"

        with open(PAPERS_META) as f:
            metadata = json.load(f)

        paper = next(
            (p for p in metadata
             if source_title.lower()
             in p.get("title", "").lower()),
            None
        )
        if not paper:
            return f"❌ Not found: {source_title[:40]}"

        pdf_path = paper.get("pdf_path", "")
        if not os.path.exists(pdf_path):
            return f"❌ PDF missing: {pdf_path}"

        new_size = max(current_chunk_size // 2, 128)

        try:
            doc  = fitz.open(pdf_path)
            text = " ".join(p.get_text() for p in doc)
            doc.close()
        except Exception as e:
            return f"❌ PDF read failed: {e}"

        client = chromadb.PersistentClient(path=CHROMA_PATH)
        try:
            col     = client.get_collection(shard)
            before  = col.count()
            results = col.get(where={"title": source_title})
            if results["ids"]:
                col.delete(ids=results["ids"])
        except Exception as e:
            log.warning("delete old chunks failed: %s", e)

        col = client.get_or_create_collection(shard)
        vs  = ChromaVectorStore(chroma_collection=col)
        ctx = StorageContext.from_defaults(vector_store=vs)

        VectorStoreIndex.from_documents(
            [Document(
                text=text,
                metadata={**paper, "chunk_size": new_size}
            )],
            storage_context=ctx,
            transformations=[SentenceSplitter(
                chunk_size=new_size,
                chunk_overlap=new_size // 10
            )]
        )

        after = col.count()
        return (
            f"✅ Re-chunked: {source_title[:40]}\n"
            f"   {current_chunk_size}→{new_size} tokens | "
            f"Chunks: {before}→{after} (+{after-before})"
        )

    def _download_papers(
        self,
        topic_query: str,
        shard:       str,
        n:           int = 15
    ) -> str:
        download_dir = "./papers/auto_downloaded"
        os.makedirs(download_dir, exist_ok=True)

        search   = arxiv.Search(
            query=topic_query,
            max_results=n,
            sort_by=arxiv.SortCriterion.Relevance
        )
        new_docs = []
        for paper in search.results():
            try:
                pid      = paper.entry_id.split("/")[-1]
                pdf_path = f"{download_dir}/{pid}.pdf"
                if not os.path.exists(pdf_path):
                    paper.download_pdf(filename=pdf_path)
                    time.sleep(0.5)
                doc  = fitz.open(pdf_path)
                text = " ".join(p.get_text() for p in doc)
                doc.close()
                if len(text) < 200:
                    continue
                new_docs.append(Document(
                    text=text,
                    metadata={
                        "paper_id":  pid,
                        "title":     paper.title,
                        "authors":   ", ".join(
                            a.name for a in
                            paper.authors[:3]
                        ),
                        "published": str(
                            paper.published
                        )[:10],
                        "topic":     shard,
                        "shard":     shard,
                        "source":    "auto_downloaded"
                    }
                ))
            except Exception:
                continue

        if not new_docs:
            return "❌ No papers downloaded"

        client = chromadb.PersistentClient(path=CHROMA_PATH)
        col    = client.get_or_create_collection(shard)
        vs     = ChromaVectorStore(chroma_collection=col)
        ctx    = StorageContext.from_defaults(vector_store=vs)
        before = col.count()

        VectorStoreIndex.from_documents(
            new_docs,
            storage_context=ctx,
            transformations=[SentenceSplitter(
                chunk_size=256, chunk_overlap=25
            )]
        )

        after = col.count()
        return (
            f"✅ Downloaded {len(new_docs)} papers → {shard}\n"
            f"   Chunks: {before:,}→{after:,} "
            f"(+{after-before:,})"
        )

    def _reload_shard(self, shard: str):
        try:
            client = chromadb.PersistentClient(path=CHROMA_PATH)
            col    = client.get_collection(shard)
            vs     = ChromaVectorStore(chroma_collection=col)
            self.indices[shard] = VectorStoreIndex.from_vector_store(vs)
            log.info("reloaded %s: %s chunks", shard, f"{col.count():,}")
        except Exception as e:
            log.error("reload failed %s: %s", shard, e)

    def analyse(self) -> dict:
        if not os.path.exists(FEEDBACK_LOG):
            return {"message": "No queries logged yet"}

        entries = []
        with open(FEEDBACK_LOG) as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue

        if not entries:
            return {"message": "Log is empty"}

        blocked = [e for e in entries if e.get("gate_decision") == "BLOCK"]
        warned  = [e for e in entries if e.get("gate_decision") == "WARN"]
        passed  = [e for e in entries if e.get("gate_decision") == "PASS"]

        shard_stats = {}
        for e in entries:
            s = e.get("shard", "unknown")
            if s not in shard_stats:
                shard_stats[s] = {"queries": 0, "blocks": 0, "scores": []}
            shard_stats[s]["queries"] += 1
            shard_stats[s]["scores"].append(e.get("overall_score", 0))
            if e.get("gate_decision") == "BLOCK":
                shard_stats[s]["blocks"] += 1

        shard_summary = {}
        for s, stats in shard_stats.items():
            avg = (
                sum(stats["scores"]) / len(stats["scores"])
                if stats["scores"] else 0
            )
            shard_summary[s] = {
                "queries":   stats["queries"],
                "blocks":    stats["blocks"],
                "avg_score": round(avg, 3),
                "health": (
                    "🟢 Good"            if avg >= 0.6
                    else "🟡 Needs work" if avg >= 0.4
                    else "🔴 Fix needed"
                )
            }

        return {
            "total_queries": len(entries),
            "passed":        len(passed),
            "warned":        len(warned),
            "blocked":       len(blocked),
            "pass_rate":     f"{len(passed)/len(entries)*100:.1f}%",
            "shard_health":  shard_summary,
            "recent_blocks": [
                {
                    "question": e["question"][:80],
                    "shard":    e.get("shard"),
                    "score":    e.get("overall_score")
                }
                for e in blocked[-5:]
            ]
        }

    def analyse_failures(self, min_entries: int = 5) -> dict:
        if not os.path.exists(FEEDBACK_LOG):
            return {"error": "No log file yet — run some queries first"}

        entries = []
        with open(FEEDBACK_LOG) as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue

        if len(entries) < min_entries:
            return {
                "message": (
                    f"Need at least {min_entries} queries. "
                    f"Currently have {len(entries)}."
                )
            }

        failures = [e for e in entries if e.get("gate_decision") == "BLOCK"]

        if not failures:
            return {"message": "✅ No failures found in log"}

        shard_scores = {}
        for e in entries:
            s = e.get("shard", "unknown")
            if s not in shard_scores:
                shard_scores[s] = []
            shard_scores[s].append(e.get("context_relevance", 0))

        shard_averages = {
            s: round(sum(v) / len(v), 3)
            for s, v in shard_scores.items()
        }

        weak_shards = {
            s: avg for s, avg in shard_averages.items()
            if avg < THRESHOLDS["context_relevance"]
        }

        failed_sources = {}
        for e in failures:
            for src in e.get("failed_sources", []):
                title = src.get("title", "unknown")
                if title not in failed_sources:
                    failed_sources[title] = {
                        "fail_count": 0,
                        "avg_score":  [],
                        "shard":      e.get("shard")
                    }
                failed_sources[title]["fail_count"] += 1
                failed_sources[title]["avg_score"].append(
                    src.get("relevance", 0)
                )

        problem_papers = []
        for title, stats in failed_sources.items():
            avg = round(
                sum(stats["avg_score"]) / len(stats["avg_score"]), 3
            )
            problem_papers.append({
                "title":      title[:60],
                "fail_count": stats["fail_count"],
                "avg_score":  avg,
                "shard":      stats["shard"],
                "action": (
                    "rechunk_paper" if avg > 0.20
                    else "low quality — consider removing"
                )
            })

        problem_papers.sort(key=lambda x: x["fail_count"], reverse=True)

        recommendations = []
        for s, avg in weak_shards.items():
            topic = s.replace("shard_", "").replace("_", " ")
            recommendations.append(
                f"📥 Download more '{topic}' papers "
                f"(avg relevance: {avg:.3f})"
            )
        for p in problem_papers[:3]:
            recommendations.append(
                f"🔄 Rechunk '{p['title'][:40]}' "
                f"(failed {p['fail_count']}x, "
                f"score: {p['avg_score']:.3f})"
            )

        return {
            "total_queries":    len(entries),
            "total_failures":   len(failures),
            "failure_rate":     f"{len(failures)/len(entries)*100:.1f}%",
            "shard_averages":   shard_averages,
            "weak_shards":      weak_shards,
            "problem_papers":   problem_papers[:10],
            "failed_questions": [e["question"] for e in failures[-10:]],
            "recommendations":  recommendations
        }


# ─────────────────────────────────────────────
# STANDALONE TEST — python feedback_loop.py
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s: %(message)s")
    print("── RAGScorer (no embed_model) ──")
    s = RAGScorer()
    print(f"  instantiated OK  embed_model={s.embed_model}")

    print("\n── FeedbackLoop.analyse() ──")
    fl = FeedbackLoop(indices={})
    result = fl.analyse()
    print(json.dumps(result, indent=2))

    print("\n── FeedbackLoop.analyse_failures() ──")
    result2 = fl.analyse_failures(min_entries=1)
    print(json.dumps(result2, indent=2))

    print("\nfeedback_loop.py OK")
