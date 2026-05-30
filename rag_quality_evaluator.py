"""
RAG Quality Evaluator — validates retrieved content before sending to LLM
Scores based on:
  - Relevance (semantic similarity to query)
  - Coherence (text quality + completeness)
  - Source reliability (metadata validation)
  - Redundancy (diversity of sources)
"""

import json
from typing import List, Dict, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger("rag_mcp.quality")


@dataclass
class QualityScore:
    """Quality metrics for a single source."""
    relevance: float       # 0-1: How relevant is this to the query?
    coherence: float       # 0-1: Is the text well-formed and complete?
    reliability: float     # 0-1: Is the source credible?
    confidence: float      # 0-1: Overall confidence in this source
    pass_filter: bool      # Should this be sent to LLM?
    reasons: List[str]     # Why it passed/failed


class RAGQualityEvaluator:
    """
    Evaluate RAG output quality before sending to LLM.
    """
    
    def __init__(
        self,
        relevance_threshold: float = 0.5,
        coherence_threshold: float = 0.6,
        min_reliable_sources: int = 1,
        max_redundancy: float = 0.85,
    ):
        """
        Args:
            relevance_threshold: Min semantic similarity to query
            coherence_threshold: Min text quality score
            min_reliable_sources: Require at least this many good sources
            max_redundancy: If sources are >85% similar, filter duplicates
        """
        self.relevance_threshold = relevance_threshold
        self.coherence_threshold = coherence_threshold
        self.min_reliable_sources = min_reliable_sources
        self.max_redundancy = max_redundancy
    
    def score_relevance(self, reranker_score: float) -> float:
        """Use reranker score as relevance proxy."""
        # Scale reranker output (typically 0-1)
        return min(1.0, max(0.0, reranker_score))
    
    def score_coherence(self, text: str) -> float:
        """Score text quality: length, sentence structure, completeness."""
        if not text or len(text.strip()) < 10:
            return 0.0
        
        score = 0.0
        
        # 1. Length (should have substance)
        if len(text) >= 100:
            score += 0.3
        elif len(text) >= 50:
            score += 0.15
        
        # 2. Sentence count (multiple coherent sentences)
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) >= 2:
            score += 0.3
        elif len(sentences) == 1:
            score += 0.15
        
        # 3. Completeness (ends with period, not cut off)
        if text.rstrip().endswith(('.', '!', '?')):
            score += 0.2
        
        # 4. No obvious truncation
        if not text.endswith('...') and not text.endswith('…'):
            score += 0.2
        
        return min(1.0, score)
    
    def score_reliability(self, metadata: Dict) -> float:
        """Score source metadata quality."""
        score = 0.0
        
        # Title present and reasonable length
        title = metadata.get('title', '')
        if title and len(title) > 3:
            score += 0.25
        
        # Authors present
        authors = metadata.get('authors', '')
        if authors and authors != '?':
            score += 0.25
        
        # Published date present and reasonable
        published = metadata.get('published', '')
        if published and published != '?' and len(published) > 3:
            score += 0.25
        
        # No "unknown" placeholders
        unknown_count = sum(1 for v in metadata.values() if v == '?')
        if unknown_count == 0:
            score += 0.25
        elif unknown_count == 1:
            score += 0.15
        
        return min(1.0, score)
    
    def calculate_redundancy(self, texts: List[str]) -> Tuple[Dict[int, float], float]:
        """
        Simple redundancy check: if texts are very similar, they're redundant.
        Returns per-source redundancy score and average.
        """
        if len(texts) <= 1:
            return {0: 0.0}, 0.0
        
        # Simple: compare text overlap (words in common / total unique words)
        redundancy_scores = {}
        
        for i, text_i in enumerate(texts):
            max_overlap = 0.0
            words_i = set(text_i.lower().split())
            
            for j, text_j in enumerate(texts):
                if i == j:
                    continue
                words_j = set(text_j.lower().split())
                
                if not words_i or not words_j:
                    overlap = 0.0
                else:
                    overlap = len(words_i & words_j) / len(words_i | words_j)
                
                max_overlap = max(max_overlap, overlap)
            
            redundancy_scores[i] = max_overlap
        
        avg_redundancy = sum(redundancy_scores.values()) / len(redundancy_scores)
        return redundancy_scores, avg_redundancy
    
    def evaluate_source(
        self,
        text: str,
        metadata: Dict,
        reranker_score: float,
    ) -> QualityScore:
        """Evaluate a single source document."""
        
        relevance = self.score_relevance(reranker_score)
        coherence = self.score_coherence(text)
        reliability = self.score_reliability(metadata)
        
        # Overall confidence: weighted average
        confidence = (
            relevance * 0.4 +      # Most important: is it relevant?
            coherence * 0.35 +     # Is it well-written?
            reliability * 0.25     # Is source credible?
        )
        
        # Determine if it passes
        pass_filter = (
            relevance >= self.relevance_threshold and
            coherence >= self.coherence_threshold
        )
        
        # Reasons
        reasons = []
        if relevance < self.relevance_threshold:
            reasons.append(f"Low relevance: {relevance:.2f} < {self.relevance_threshold}")
        if coherence < self.coherence_threshold:
            reasons.append(f"Poor text quality: {coherence:.2f} < {self.coherence_threshold}")
        if not reasons:
            reasons.append(f"Good source: relevance={relevance:.2f}, coherence={coherence:.2f}")
        
        return QualityScore(
            relevance=round(relevance, 3),
            coherence=round(coherence, 3),
            reliability=round(reliability, 3),
            confidence=round(confidence, 3),
            pass_filter=pass_filter,
            reasons=reasons,
        )
    
    def evaluate_results(
        self,
        question: str,
        sources: List[Dict],  # Each has: title, authors, published, score, preview, text
        shard: str,
    ) -> Dict:
        """
        Evaluate all sources from one shard query.
        
        Returns dict with:
          - passed: List of good sources
          - filtered: List of bad sources with reasons
          - avg_confidence: Overall quality confidence
          - quality_report: Detailed metrics
        """
        if not sources:
            return {
                "passed": [],
                "filtered": [],
                "avg_confidence": 0.0,
                "quality_report": {
                    "total_sources": 0,
                    "passed_count": 0,
                    "passed_percentage": 0.0,
                    "avg_relevance": 0.0,
                    "avg_coherence": 0.0,
                    "avg_reliability": 0.0,
                    "redundancy_warning": False,
                }
            }
        
        # Score each source
        scores = []
        passed_sources = []
        filtered_sources = []
        
        for i, source in enumerate(sources):
            score = self.evaluate_source(
                text=source.get('preview', '')[:500],  # Use preview
                metadata={
                    'title': source.get('title', '?'),
                    'authors': source.get('authors', '?'),
                    'published': source.get('published', '?'),
                },
                reranker_score=source.get('score', 0.0),
            )
            scores.append(score)
            
            result = {
                **source,
                'quality': {
                    'relevance': score.relevance,
                    'coherence': score.coherence,
                    'reliability': score.reliability,
                    'confidence': score.confidence,
                    'reasons': score.reasons,
                }
            }
            
            if score.pass_filter:
                passed_sources.append(result)
            else:
                filtered_sources.append(result)
        
        # Check redundancy
        texts = [s.get('preview', '') for s in sources]
        redundancy_scores, avg_redundancy = self.calculate_redundancy(texts)
        redundancy_warning = avg_redundancy > self.max_redundancy
        
        if redundancy_warning:
            logger.warning(
                f"HIGH REDUNDANCY in {shard}: "
                f"avg={avg_redundancy:.2f}, "
                f"query='{question[:50]}...'"
            )
        
        # Summary stats
        avg_confidence = sum(s.confidence for s in scores) / len(scores) if scores else 0.0
        passed_count = len(passed_sources)
        
        quality_report = {
            "total_sources": len(sources),
            "passed_count": passed_count,
            "passed_percentage": round(100 * passed_count / len(sources), 1),
            "avg_relevance": round(sum(s.relevance for s in scores) / len(scores), 3),
            "avg_coherence": round(sum(s.coherence for s in scores) / len(scores), 3),
            "avg_reliability": round(sum(s.reliability for s in scores) / len(scores), 3),
            "avg_confidence": round(avg_confidence, 3),
            "redundancy_score": round(avg_redundancy, 3),
            "redundancy_warning": redundancy_warning,
        }
        
        logger.info(
            f"Quality eval [{shard}]: "
            f"{passed_count}/{len(sources)} passed, "
            f"confidence={avg_confidence:.2f}, "
            f"redundancy={avg_redundancy:.2f}"
        )
        
        return {
            "passed": passed_sources,
            "filtered": filtered_sources,
            "avg_confidence": round(avg_confidence, 3),
            "quality_report": quality_report,
        }


if __name__ == "__main__":
    # Example usage
    evaluator = RAGQualityEvaluator(
        relevance_threshold=0.5,
        coherence_threshold=0.6,
    )
    
    # Mock sources
    sources = [
        {
            "title": "RAG: The New Frontier",
            "authors": "Smith et al.",
            "published": "2024",
            "score": 0.92,
            "preview": "Retrieval augmented generation (RAG) combines..." + " word" * 30,
        },
        {
            "title": "?",
            "authors": "?",
            "published": "?",
            "score": 0.45,
            "preview": "Lorem ipsum dolor...",
        },
    ]
    
    result = evaluator.evaluate_results(
        question="What is RAG?",
        sources=sources,
        shard="shard_rag",
    )
    
    print(json.dumps(result, indent=2, default=str))
