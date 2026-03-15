"""
agent.py
========
LangChain 기반 GenerativeAgent 클래스.

기존 프로젝트의 Persona 클래스에 대응합니다.
인지 사이클: perceive → retrieve → plan → reflect → execute

기존 프로젝트의 Persona 구조와의 매핑:
  - Persona.s_mem (MemoryTree)  → 사용안함 (TextWorld로 대체)
  - Persona.a_mem (AssociativeMemory) → self.memory (GenerativeAgentMemory)
  - Persona.scratch (Scratch) → self.scratch (ScratchMemory)
  - Persona.move() → self.move()
  - Persona.open_convo_session() → self.converse()
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Dict, Optional, Any

from langchain_prototype.memory import GenerativeAgentMemory, ScratchMemory
from langchain_prototype.cognitive import (
    perceive,
    retrieve,
    plan,
    execute,
    reflect,
    generate_conversation,
)


class GenerativeAgent:
    """
    LangChain 기반 생성형 에이전트.

    기존 프로젝트의 Persona 클래스에 대응합니다.

    구조:
      - name, age, traits: 에이전트 기본 프로필
      - memory: GenerativeAgentMemory (장기 기억 – FAISS)
      - scratch: ScratchMemory (단기 기억/상태)
      - move(): 메인 인지 사이클 (perceive → retrieve → plan → reflect → execute)
      - converse(): 다른 에이전트와 대화

    기존 Persona 필드 매핑:
      - persona.name → self.name
      - persona.scratch.age → self.age
      - persona.scratch.innate → self.traits
      - persona.scratch.currently → self.status
      - persona.scratch.lifestyle → self.lifestyle
      - persona.a_mem → self.memory
      - persona.scratch → self.scratch
      - persona.scratch.f_daily_schedule → self.scratch.f_daily_schedule
      - persona.scratch.chatting_with → self.scratch.chatting_with
      - persona.scratch.chatting_with_buffer → self.scratch.chatting_with_buffer
    """

    def __init__(
        self,
        name: str,
        age: int = 25,
        traits: str = "",
        status: str = "idle",
        lifestyle: str = "",
        initial_memories: Optional[List[str]] = None,
        curr_location: str = "town center",
    ):
        """
        Args:
            name: 에이전트 이름 (고유 식별자)
            age: 나이
            traits: 성격 특성 설명
            status: 초기 상태 설명
            lifestyle: 생활 방식 설명
            initial_memories: 초기 기억 리스트
            curr_location: 초기 위치
        """
        self.name = name
        self.age = age
        self.traits = traits
        self.status = status
        self.lifestyle = lifestyle

        # 메모리 시스템 초기화
        self.memory = GenerativeAgentMemory()
        self.scratch = ScratchMemory(curr_location=curr_location)

        # 기존 Persona.scratch에 있는 추가 필드들 (plan.py 파이프라인에서 사용)
        self.scratch.f_daily_schedule = []  # [(행동, 분), ...] 시간별 일정
        self.scratch.f_daily_schedule_hourly_org = []  # 원본 백업
        self.scratch.act_event = (name, "idle", "")  # (주어, 서술어, 목적어) 트리플
        self.scratch.chatting_with = None  # 현재 대화 상대
        self.scratch.chatting_with_buffer = {}  # 대화 쿨다운 버퍼
        self.scratch.chat = None  # 현재 대화 내용

        # 초기 기억 추가
        if initial_memories:
            for mem in initial_memories:
                self.memory.add_memory(
                    content=mem,
                    memory_type="event",
                    importance=5.0,
                    created_at=datetime.now(),
                )

    def get_summary(self) -> str:
        """
        에이전트의 요약 프로필을 반환합니다.

        기존 프로젝트에서 scratch.py의 identity stable set에 대응합니다.
        """
        parts = [f"이름: {self.name}"]
        if self.age:
            parts.append(f"나이: {self.age}세")
        if self.traits:
            parts.append(f"성격: {self.traits}")
        if self.lifestyle:
            parts.append(f"생활: {self.lifestyle}")
        if self.status:
            parts.append(f"현재 상태: {self.status}")
        return "\n".join(parts)

    def move(
        self,
        observations: List[str],
        curr_time: datetime,
        other_agents: Optional[Dict[str, "GenerativeAgent"]] = None,
        available_locations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        메인 인지 사이클을 실행합니다.

        기존 프로젝트의 Persona.move()에 정확히 대응합니다:
          1. perceive(maze) → 주변 관찰
          2. retrieve(perceived) → 관련 기억 검색
          3. plan(maze, personas, new_day, retrieved) → 계획 수립
             → 장기 계획 (일정 생성/정체성 갱신)
             → 행동 결정 (태스크 분해/위치 결정)
             → 반응 결정 (대화/대기/무시)
          4. reflect() → 반성
          5. execute(maze, personas, plan) → 행동 실행

        Args:
            observations: 주변에서 관찰된 이벤트 리스트
            curr_time: 현재 시뮬레이션 시간
            other_agents: 다른 에이전트들의 딕셔너리
            available_locations: 이동 가능한 장소 리스트

        Returns:
            실행 결과 딕셔너리
        """
        # 새로운 날 판단 (기존 Persona.move()의 new_day 로직)
        new_day: bool | str = False
        if not self.scratch.curr_time:
            new_day = "First day"
        elif (self.scratch.curr_time.strftime('%A %B %d')
              != curr_time.strftime('%A %B %d')):
            new_day = "New day"

        self.scratch.curr_time = curr_time

        # ──── 인지 사이클 ────────────────────────────────────────────────
        # 1. Perceive: 주변 환경 인식
        perceived = perceive(self, observations, curr_time)

        # 2. Retrieve: 관련 기억 검색
        retrieved = retrieve(self, perceived)

        # 3. Plan: 계획 수립 (Full Pipeline)
        #    → PART 1: 장기계획 (일정생성, 정체성갱신)
        #    → PART 2: 행동결정 (태스크분해, 위치결정)
        #    → PART 3: 반응결정 (대화/대기/무시)
        action = plan(
            self,
            retrieved,
            new_day,
            agents=other_agents,
            available_locations=available_locations,
        )

        # 4. Reflect: 반성 (트리거 조건 충족 시)
        insights = reflect(self)

        # 5. Execute: 행동 실행
        execution = execute(self, action)

        # 상태 업데이트
        self.status = action

        # 대화 쿨다운 버퍼 감소 (기존 plan.py 마지막 부분)
        for persona_name in list(self.scratch.chatting_with_buffer.keys()):
            if persona_name != self.scratch.chatting_with:
                self.scratch.chatting_with_buffer[persona_name] -= 1
                if self.scratch.chatting_with_buffer[persona_name] <= 0:
                    del self.scratch.chatting_with_buffer[persona_name]

        return {
            "agent_name": self.name,
            "time": curr_time.isoformat(),
            "perceived_count": len(perceived),
            "action": execution,
            "reflected": insights is not None,
            "new_day": new_day,
            "schedule_items": len(self.scratch.f_daily_schedule),
        }

    def converse(
        self,
        other: "GenerativeAgent",
        context: str = "",
    ) -> List[Dict[str, str]]:
        """
        다른 에이전트와 대화합니다.

        기존 프로젝트의 plan.py → generate_convo() +
        _chat_react() + generate_convo_summary() 에 대응합니다.
        """
        # 대화 쿨다운 체크 (기존 lets_talk 로직)
        if other.name in self.scratch.chatting_with_buffer:
            if self.scratch.chatting_with_buffer[other.name] > 0:
                return []

        conversation = generate_conversation(self, other, context)

        # 대화 상태 업데이트
        if conversation:
            self.scratch.chatting_with = other.name
            self.scratch.chatting_with_buffer[other.name] = 800
            other.scratch.chatting_with = self.name
            other.scratch.chatting_with_buffer[self.name] = 800

        return conversation

    def get_state(self) -> Dict[str, Any]:
        """에이전트의 현재 상태를 딕셔너리로 반환합니다."""
        return {
            "name": self.name,
            "age": self.age,
            "traits": self.traits,
            "status": self.status,
            "location": self.scratch.curr_location,
            "current_action": {
                "emoji": self.scratch.act_emoji,
                "description": self.scratch.act_description,
                "event_triple": getattr(self.scratch, 'act_event', None),
            },
            "memory_count": len(self.memory.memories),
            "daily_plan": self.scratch.daily_plan_str,
            "schedule": getattr(self.scratch, 'f_daily_schedule', []),
            "chatting_with": getattr(self.scratch, 'chatting_with', None),
            "scratch_status": self.scratch.get_status_str(),
        }

    def __repr__(self) -> str:
        return (
            f"GenerativeAgent(name='{self.name}', "
            f"status='{self.status}', "
            f"memories={len(self.memory.memories)})"
        )
