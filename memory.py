"""
memory.py
=========
LangChain 기반 메모리 시스템.

기존 프로젝트의 AssociativeMemory(CSV 기반) + Scratch(JSON 기반)을
LangChain의 FAISS VectorStore와 TimeWeightedVectorStoreRetriever로 대체합니다.

핵심 구조:
  - GenerativeAgentMemory: 장기 메모리 (이벤트, 생각, 대화)
  - ScratchMemory: 단기 메모리 (현재 상태, 일일 계획, 현재 행동)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

from langchain_prototype.config import get_llm, get_embeddings


# ═══════════════════════════════════════════════════════════════════════════
#  GenerativeAgentMemory – 장기 기억 (연관 메모리)
# ═══════════════════════════════════════════════════════════════════════════
class GenerativeAgentMemory:
    """
    기존 AssociativeMemory를 LangChain FAISS VectorStore로 대체한 장기 메모리.
    
    기능:
      - add_memory(): 새로운 기억(이벤트/생각/대화) 저장
      - fetch_memories(): recency + relevance + importance 기반 검색
      - get_recent_memories(): 최근 N개 기억 조회
    
    기존 프로젝트 매핑:
      - seq_event, seq_thought, seq_chat → self.memories 리스트
      - embeddings → FAISS VectorStore 내부
      - recency/importance/relevance 가중 검색 → fetch_memories()
    """

    def __init__(self, embeddings=None, decay_rate: float = 0.01):
        self._embeddings = embeddings or get_embeddings()
        self.decay_rate = decay_rate
        
        # FAISS VectorStore - 첫 번째 문서 추가 시 초기화 (lazy init)
        self.vectorstore = None
        
        # 메모리 시퀀스 관리 (기존 seq_event, seq_thought, seq_chat에 대응)
        self.memories: List[Document] = []
        self.importance_sum: float = 0.0
        self.importance_count: int = 0

    def add_memory(
        self,
        content: str,
        memory_type: str = "event",  # "event", "thought", "chat"
        importance: float = 5.0,
        created_at: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """
        새로운 기억을 추가합니다.
        
        기존 프로젝트에서:
          - AssociativeMemory.add_event()
          - AssociativeMemory.add_thought()
          - AssociativeMemory.add_chat()
        에 대응합니다.
        """
        now = created_at or datetime.now()
        doc_metadata = {
            "memory_type": memory_type,
            "importance": importance,
            "created_at": now.isoformat(),
            "last_accessed": now.isoformat(),
            **(metadata or {}),
        }
        doc = Document(page_content=content, metadata=doc_metadata)
        
        # FAISS에 추가 (lazy initialization)
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents([doc], self._embeddings)
        else:
            self.vectorstore.add_documents([doc])
        
        # 시퀀스에 추가
        self.memories.append(doc)
        self.importance_sum += importance
        self.importance_count += 1
        
        return doc

    def fetch_memories(
        self,
        query: str,
        k: int = 10,
        now: Optional[datetime] = None,
    ) -> List[Document]:
        """
        recency + relevance + importance 가중 방식으로 관련 기억을 검색합니다.
        
        기존 프로젝트에서:
          - retrieve.py의 new_retrieve()
          - extract_recency() + extract_importance() + extract_relevance()
        에 대응합니다.
        """
        if not self.memories:
            return []
        
        now = now or datetime.now()
        
        # 1) FAISS에서 유사도 기반 검색 (relevance)
        search_k = min(len(self.memories), k * 3)
        try:
            results_with_scores = self.vectorstore.similarity_search_with_score(
                query, k=search_k
            )
        except Exception:
            return []
        
        if not results_with_scores:
            return []
        
        # 2) recency + importance + relevance 종합 점수 계산
        scored_results = []
        for doc, similarity_score in results_with_scores:
            # Relevance: FAISS L2 거리의 역수 (작을수록 관련성 높음)
            relevance = 1.0 / (1.0 + similarity_score)
            
            # Recency: 시간 경과에 따른 감쇠
            created_str = doc.metadata.get("created_at", now.isoformat())
            try:
                created = datetime.fromisoformat(created_str)
                hours_passed = (now - created).total_seconds() / 3600.0
                recency = math.exp(-self.decay_rate * hours_passed)
            except (ValueError, TypeError):
                recency = 0.5
            
            # Importance: 메타데이터에서 가져옴 (1~10 스케일)
            importance = doc.metadata.get("importance", 5.0) / 10.0
            
            # 종합 점수 (가중 합)
            combined = relevance * 1.0 + recency * 1.0 + importance * 1.0
            scored_results.append((doc, combined))
        
        # 3) 점수 기준 정렬 후 상위 k개 반환
        scored_results.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_results[:k]]

    def get_recent_memories(self, n: int = 10) -> List[Document]:
        """최근 n개 기억을 반환합니다."""
        return self.memories[-n:]

    def get_memories_summary(self, n: int = 5) -> str:
        """최근 n개 기억의 요약 문자열을 반환합니다."""
        recent = self.get_recent_memories(n)
        if not recent:
            return "아직 기억이 없습니다."
        
        lines = []
        for doc in recent:
            mem_type = doc.metadata.get("memory_type", "unknown")
            lines.append(f"  [{mem_type}] {doc.page_content}")
        return "\n".join(lines)

    @property
    def should_reflect(self) -> bool:
        """
        리플렉션이 필요한지 판단합니다.
        기존 프로젝트의 reflection_trigger()에 대응합니다.
        (중요도 합이 임계치를 초과하면 리플렉션 트리거)
        """
        return self.importance_sum >= 100.0

    def reset_reflection_counter(self):
        """리플렉션 후 카운터를 초기화합니다."""
        self.importance_sum = 0.0
        self.importance_count = 0


# ═══════════════════════════════════════════════════════════════════════════
#  ScratchMemory – 단기 메모리 (현재 상태)
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class ScratchMemory:
    """
    기존 Scratch 클래스를 단순화한 단기 메모리.
    
    기존 프로젝트의 scratch.py에서 관리하던 항목들:
      - 현재 시간, 위치
      - 일일 계획
      - 현재 행동 정보
      - 주의 대역폭, 시야 범위 등
    """
    # 기본 정보
    curr_time: Optional[datetime] = None
    curr_location: str = "town center"
    
    # 일일 계획
    daily_plan: List[str] = field(default_factory=list)
    daily_plan_str: str = ""
    
    # 현재 행동
    act_description: str = "idle"
    act_emoji: str = "😐"
    act_duration: int = 30  # 분 단위
    act_start_time: Optional[datetime] = None
    
    # 인지 파라미터 (기존 scratch.py의 hyper-parameters)
    vision_r: int = 4
    att_bandwidth: int = 3
    retention: int = 5
    
    # 반성 트리거
    importance_trigger_curr: float = 150.0
    importance_trigger_max: float = 150.0
    importance_ele_n: int = 0

    def get_status_str(self) -> str:
        """현재 상태를 문자열로 반환합니다."""
        time_str = (
            self.curr_time.strftime("%Y-%m-%d %H:%M")
            if self.curr_time
            else "unknown"
        )
        return (
            f"시간: {time_str}\n"
            f"위치: {self.curr_location}\n"
            f"행동: {self.act_emoji} {self.act_description}\n"
            f"일일 계획: {self.daily_plan_str or '없음'}"
        )
