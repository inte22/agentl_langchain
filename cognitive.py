"""
cognitive.py
============
LangChain 기반 인지 모듈.

기존 프로젝트의 5가지 인지 모듈을 LangChain Chain으로 재구현합니다:
  1. perceive() – 주변 환경 인식 및 중요도 평가
  2. retrieve() – 관련 기억 검색
  3. plan()     – 일일/단기 계획 수립 (Full Pipeline)
  4. execute()  – 행동 실행 (이모지 + 설명 생성)
  5. reflect()  – 상위 수준 통찰 생성

기존 프로젝트 매핑:
  - perceive.py → perceive()
  - retrieve.py → retrieve()
  - plan.py     → plan() + reasoning.py (30개 함수 통합)
  - execute.py  → execute()
  - reflect.py  → reflect()
"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, List, Dict, Any, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from langchain_prototype.config import get_llm

if TYPE_CHECKING:
    from langchain_prototype.agent import GenerativeAgent


# ═══════════════════════════════════════════════════════════════════════════
#  1. PERCEIVE – 주변 환경 인식
# ═══════════════════════════════════════════════════════════════════════════
def perceive(
    agent: "GenerativeAgent",
    observations: List[str],
    curr_time: datetime,
) -> List[Document]:
    """
    주변 환경의 이벤트를 인식하고, 중요도를 평가하여 메모리에 저장합니다.

    기존 프로젝트의 perceive.py → perceive() 함수에 대응.
    - 주변 이벤트를 필터링 (att_bandwidth 기반)
    - 각 이벤트의 중요도(poignancy) 평가
    - 새로운 이벤트만 메모리에 저장
    """
    if not observations:
        return []

    bandwidth = agent.scratch.att_bandwidth
    filtered = observations[:bandwidth]

    importance_prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 이벤트의 중요도를 평가하는 전문가입니다."),
        ("human", (
            "다음은 {agent_name}의 관점에서 관찰한 이벤트입니다.\n\n"
            "{agent_name}에 대한 설명: {agent_description}\n\n"
            "이벤트: {observation}\n\n"
            "이 이벤트가 {agent_name}에게 얼마나 중요한지 1~10 사이의 정수로만 평가해주세요.\n"
            "(1 = 전혀 중요하지 않은 일상적 이벤트, 10 = 인생을 바꿀 수 있는 매우 중요한 이벤트)\n\n"
            "숫자만 출력하세요:"
        ))
    ])

    llm = get_llm()
    new_memories = []

    for obs in filtered:
        if "is idle" in obs.lower() or "idle" == obs.lower():
            importance = 1.0
        else:
            try:
                chain = importance_prompt | llm
                result = chain.invoke({
                    "agent_name": agent.name,
                    "agent_description": agent.get_summary(),
                    "observation": obs,
                })
                score_str = "".join(c for c in result.content if c.isdigit())
                importance = float(score_str) if score_str else 5.0
                importance = max(1.0, min(10.0, importance))
            except Exception:
                importance = 5.0

        doc = agent.memory.add_memory(
            content=obs,
            memory_type="event",
            importance=importance,
            created_at=curr_time,
            metadata={"agent_name": agent.name},
        )
        new_memories.append(doc)

        agent.scratch.importance_trigger_curr -= importance
        agent.scratch.importance_ele_n += 1

    return new_memories


# ═══════════════════════════════════════════════════════════════════════════
#  2. RETRIEVE – 관련 기억 검색
# ═══════════════════════════════════════════════════════════════════════════
def retrieve(
    agent: "GenerativeAgent",
    perceived: List[Document],
) -> Dict[str, List[Document]]:
    """
    인식된 이벤트를 기반으로 관련 기억을 검색합니다.

    기존 프로젝트의 retrieve.py → retrieve() 함수에 대응.
    - 각 인식 이벤트에 대해 관련 기억/생각 검색
    - recency + relevance + importance 가중 검색
    """
    retrieved: Dict[str, List[Document]] = {}

    for event_doc in perceived:
        query = event_doc.page_content
        related_memories = agent.memory.fetch_memories(
            query=query,
            k=agent.scratch.retention,
            now=agent.scratch.curr_time,
        )
        retrieved[query] = related_memories

    return retrieved


# ═══════════════════════════════════════════════════════════════════════════
#  3. PLAN – 계획 수립 (Full Pipeline)
#
#  기존 plan.py의 전체 파이프라인을 하나의 함수에서 처리:
#    PART 1: _long_term_planning (새로운 날)
#      → generate_wake_up_hour → generate_first_daily_plan / revise_identity
#      → generate_hourly_schedule → 계획을 기억에 저장
#    PART 2: _determine_action (행동 결정)
#      → determine_decomp → generate_task_decomp
#      → generate_action_sector / arena / game_object
#      → generate_action_event_triple
#    PART 3: 반응 결정
#      → _choose_retrieved → _should_react (lets_talk / lets_react)
#      → _chat_react / _wait_react → _create_react
#      → generate_new_decomp_schedule
# ═══════════════════════════════════════════════════════════════════════════
def plan(
    agent: "GenerativeAgent",
    retrieved: Dict[str, List[Document]],
    new_day: bool | str = False,
    agents: Optional[Dict[str, "GenerativeAgent"]] = None,
    available_locations: Optional[List[str]] = None,
) -> str:
    """
    기억과 관찰을 바탕으로 계획을 수립합니다.

    기존 프로젝트의 plan.py → plan() (916~997행) 에 대응.

    전체 파이프라인:
      PART 1: 장기 계획 → _long_term_planning
      PART 2: 현재 행동 결정 → _determine_action
      PART 3: 반응 결정 → _should_react / _chat_react / _wait_react

    Args:
        agent: GenerativeAgent 인스턴스
        retrieved: retrieve()에서 반환된 관련 기억
        new_day: False / "First day" / "New day"
        agents: 모든 에이전트 딕셔너리 (반응 결정에 사용)
        available_locations: 이용 가능한 장소 목록

    Returns:
        다음 행동의 설명 문자열
    """
    from langchain_prototype.reasoning import (
        generate_wake_up_hour,
        generate_hourly_schedule,
        generate_task_decomp,
        revise_identity,
        generate_action_location,
        should_react,
        decide_to_talk,
        generate_event_triple,
        revise_schedule,
    )

    llm = get_llm()

    # ══════════════════════════════════════════════════════════════════════
    #  PART 1: 장기 계획 (Long-term Planning)
    #  기존: plan.py → _long_term_planning()
    # ══════════════════════════════════════════════════════════════════════
    if new_day:
        # Step 1-1: 기상 시간 결정
        # 기존: generate_wake_up_hour()
        wake_up_hour = generate_wake_up_hour(agent)

        if new_day == "First day":
            # 첫 날: 일일 계획 생성
            # 기존: generate_first_daily_plan()
            daily_plan_prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "당신은 시뮬레이션 세계에서 생활하는 캐릭터의 하루 일정을 계획합니다.\n"
                    "구체적이고 현실적인 일정을 만들어주세요."
                )),
                ("human", (
                    "캐릭터 이름: {name}\n"
                    "캐릭터 설명: {description}\n"
                    "현재 날짜: {date}\n"
                    "최근 기억:\n{recent_memories}\n\n"
                    "이 캐릭터의 오늘 하루 일정을 시간 순서대로 만들어주세요.\n"
                    "각 항목은 '시간 - 활동 (지속시간)' 형식으로 작성하세요.\n"
                    "예시:\n"
                    "- 7:00 AM - 기상 및 세면 (30분)\n"
                    "- 7:30 AM - 아침 식사 (30분)\n"
                    "- 8:00 AM - 출근 준비 (30분)\n\n"
                    "일정:"
                ))
            ])

            chain = daily_plan_prompt | llm
            result = chain.invoke({
                "name": agent.name,
                "description": agent.get_summary(),
                "date": (agent.scratch.curr_time.strftime("%Y-%m-%d (%A)")
                         if agent.scratch.curr_time else "unknown"),
                "recent_memories": agent.memory.get_memories_summary(5),
            })

            agent.scratch.daily_plan_str = result.content.strip()
            agent.scratch.daily_plan = [
                line.strip() for line in result.content.strip().split("\n")
                if line.strip() and line.strip().startswith("-")
            ]

        elif new_day == "New day":
            # 기존: revise_identity() → 경험 기반 status/daily_plan 갱신
            revise_identity(agent)

        # Step 1-2: 시간별 상세 일정 생성
        # 기존: generate_hourly_schedule()
        hourly_schedule = generate_hourly_schedule(agent, wake_up_hour)

        # 스케줄을 에이전트에 저장
        if not hasattr(agent.scratch, 'f_daily_schedule'):
            agent.scratch.f_daily_schedule = []
        agent.scratch.f_daily_schedule = hourly_schedule
        if not hasattr(agent.scratch, 'f_daily_schedule_hourly_org'):
            agent.scratch.f_daily_schedule_hourly_org = []
        agent.scratch.f_daily_schedule_hourly_org = hourly_schedule[:]

        # 계획을 장기 기억에 저장
        # 기존: _long_term_planning() 마지막에 a_mem.add_thought()
        plan_thought = f"This is {agent.name}'s plan for today: "
        plan_thought += ", ".join(
            f"{desc} ({dur}min)" for desc, dur in hourly_schedule[:6]
        )
        agent.memory.add_memory(
            content=plan_thought,
            memory_type="thought",
            importance=5.0,
            created_at=agent.scratch.curr_time,
        )

    # ══════════════════════════════════════════════════════════════════════
    #  PART 2: 현재 행동 결정 (_determine_action)
    #  기존: plan.py → _determine_action()
    # ══════════════════════════════════════════════════════════════════════

    # Step 2-1: 현재 스케줄에서 해당 시간대의 행동 찾기
    current_task = None
    current_duration = 30

    if hasattr(agent.scratch, 'f_daily_schedule') and agent.scratch.f_daily_schedule:
        schedule = agent.scratch.f_daily_schedule
        if agent.scratch.curr_time:
            minutes_passed = (agent.scratch.curr_time.hour * 60
                              + agent.scratch.curr_time.minute)
            elapsed = 0
            for task_desc, task_dur in schedule:
                elapsed += task_dur
                if elapsed > minutes_passed:
                    current_task = task_desc
                    current_duration = task_dur
                    break

    # Step 2-2: 큰 작업이면 세부 분해
    # 기존: determine_decomp() → generate_task_decomp()
    if current_task and current_duration >= 60:
        # 수면 관련은 분해하지 않음 (기존 determine_decomp 로직)
        should_decomp = True
        task_lower = current_task.lower()
        if ("sleeping" in task_lower or "asleep" in task_lower
                or "in bed" in task_lower):
            should_decomp = False
        elif ("sleep" in task_lower or "bed" in task_lower) and current_duration > 60:
            should_decomp = False

        if should_decomp:
            subtasks = generate_task_decomp(agent, current_task, current_duration)
            if len(subtasks) > 1:
                # 스케줄에 분해된 태스크 반영
                if hasattr(agent.scratch, 'f_daily_schedule'):
                    for i, (desc, dur) in enumerate(agent.scratch.f_daily_schedule):
                        if desc == current_task:
                            agent.scratch.f_daily_schedule[i:i+1] = subtasks
                            break
                current_task = subtasks[0][0]
                current_duration = subtasks[0][1]

    # Step 2-3: 행동 위치 결정
    # 기존: generate_action_sector() + generate_action_arena()
    if available_locations and current_task:
        new_location = generate_action_location(
            agent, current_task, available_locations
        )
        agent.scratch.curr_location = new_location

    # Step 2-4: 관련 기억 기반 다음 행동 결정
    context_memories = []
    for query, docs in retrieved.items():
        context_memories.append(f"관찰: {query}")
        for doc in docs:
            context_memories.append(f"  → 관련 기억: {doc.page_content}")
    context_str = ("\n".join(context_memories)
                   if context_memories else "특별한 관찰 없음")

    action_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "당신은 시뮬레이션 세계의 캐릭터 역할을 합니다.\n"
            "주어진 정보를 바탕으로 다음에 할 행동을 결정합니다.\n"
            "행동은 구체적이고 자연스러워야 합니다."
        )),
        ("human", (
            "캐릭터: {name}\n"
            "캐릭터 설명: {description}\n"
            "현재 시간: {time}\n"
            "현재 위치: {location}\n"
            "현재 행동: {current_action}\n"
            "스케줄상 다음 예정: {scheduled_task}\n"
            "오늘의 계획:\n{daily_plan}\n\n"
            "관찰 및 관련 기억:\n{context}\n\n"
            "위 정보를 바탕으로, {name}이(가) 다음에 할 행동을 한 문장으로 간결하게 설명하세요.\n"
            "예시: 'Hobbs Cafe에서 물리학 교재를 읽으며 공부하고 있다'\n\n"
            "다음 행동:"
        ))
    ])

    chain = action_prompt | llm
    result = chain.invoke({
        "name": agent.name,
        "description": agent.get_summary(),
        "time": (agent.scratch.curr_time.strftime("%H:%M")
                 if agent.scratch.curr_time else "unknown"),
        "location": agent.scratch.curr_location,
        "current_action": agent.scratch.act_description,
        "scheduled_task": current_task or "없음",
        "daily_plan": agent.scratch.daily_plan_str or "아직 계획되지 않음",
        "context": context_str,
    })

    action_description = result.content.strip()
    agent.scratch.act_description = action_description
    agent.scratch.act_duration = current_duration
    agent.scratch.act_start_time = agent.scratch.curr_time

    # Step 2-5: 이벤트 트리플 생성 (주어, 서술어, 목적어)
    # 기존: generate_action_event_triple()
    event_triple = generate_event_triple(agent, action_description)
    agent.scratch.act_event = event_triple

    # ══════════════════════════════════════════════════════════════════════
    #  PART 3: 반응 결정 (_should_react)
    #  기존: plan.py → _choose_retrieved → _should_react
    #    → lets_talk / lets_react
    #    → _chat_react / _wait_react → _create_react
    # ══════════════════════════════════════════════════════════════════════
    if agents and retrieved:
        for event_desc, related_docs in retrieved.items():
            # 자기 이벤트 건너뛰기
            if agent.name.lower() in event_desc.lower()[:len(agent.name)+5]:
                continue

            for other_name, other_agent in agents.items():
                if other_name == agent.name:
                    continue
                if other_name.lower() in event_desc.lower():
                    # _should_react
                    reaction = should_react(
                        agent, other_name,
                        other_agent.scratch.act_description,
                        related_docs,
                    )

                    if reaction == "chat":
                        # lets_talk 재확인
                        if decide_to_talk(agent, other_name, event_desc):
                            # _chat_react: 행동을 대화로 변경
                            action_description = f"{other_name}와 대화하고 있다"
                            agent.scratch.act_description = action_description
                            agent.scratch.act_emoji = "💬"
                            agent.scratch.act_event = (
                                agent.name, "chat with", other_name
                            )
                            # _create_react → generate_new_decomp_schedule
                            if hasattr(agent.scratch, 'f_daily_schedule'):
                                agent.scratch.f_daily_schedule = revise_schedule(
                                    agent,
                                    f"conversation with {other_name}",
                                    15,
                                    agent.scratch.f_daily_schedule,
                                )
                    elif reaction == "wait":
                        # _wait_react
                        action_description = f"{other_name}를 기다리고 있다"
                        agent.scratch.act_description = action_description
                        agent.scratch.act_emoji = "⌛"
                    break  # 첫 번째 반응만 처리

    # 대화 상태 정리
    if hasattr(agent.scratch, 'act_event'):
        evt = agent.scratch.act_event
        if isinstance(evt, tuple) and len(evt) >= 2 and evt[1] != "chat with":
            if hasattr(agent.scratch, 'chatting_with'):
                agent.scratch.chatting_with = None

    return action_description


# ═══════════════════════════════════════════════════════════════════════════
#  4. EXECUTE – 행동 실행
# ═══════════════════════════════════════════════════════════════════════════
def execute(
    agent: "GenerativeAgent",
    action_description: str,
) -> Dict[str, str]:
    """
    계획된 행동을 실행하여 이모지와 설명을 생성합니다.

    기존 프로젝트의 execute.py → execute() 함수에 대응.
    - 행동에 적합한 이모지(pronunciatio) 생성
    - 행동의 구체적 표현 생성
    """
    llm = get_llm()

    emoji_prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 행동을 이모지로 변환하는 전문가입니다."),
        ("human", (
            "다음 행동을 가장 잘 나타내는 이모지 1~2개를 출력하세요.\n\n"
            "행동: {action}\n\n"
            "이모지만 출력하세요:"
        ))
    ])

    try:
        chain = emoji_prompt | llm
        result = chain.invoke({"action": action_description})
        emoji = result.content.strip()
        if len(emoji) > 10:
            emoji = emoji[:4]
    except Exception:
        emoji = "🔄"

    agent.scratch.act_emoji = emoji
    agent.scratch.act_description = action_description

    return {
        "emoji": emoji,
        "description": action_description,
        "location": agent.scratch.curr_location,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  5. REFLECT – 반성 및 통찰 생성
# ═══════════════════════════════════════════════════════════════════════════
def reflect(agent: "GenerativeAgent") -> Optional[List[Document]]:
    """
    최근 기억들을 종합하여 상위 수준 통찰(생각)을 생성합니다.

    기존 프로젝트의 reflect.py → reflect() 함수에 대응.
    - 리플렉션 트리거 확인 (중요도 합 기반)
    - 초점(focal points) 생성
    - 관련 기억 검색
    - 통찰 생성 및 메모리에 저장
    """
    if not agent.memory.should_reflect:
        return None

    llm = get_llm()

    # ── Step 1: 초점(Focal Points) 생성 ──
    focal_prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 캐릭터의 최근 경험에서 핵심 주제를 추출하는 전문가입니다."),
        ("human", (
            "{name}의 최근 기억:\n{memories}\n\n"
            "위 기억들에서 {name}이(가) 깊이 생각해볼 만한 가장 중요한 질문 3가지를 생성하세요.\n"
            "각 질문을 한 줄에 하나씩 작성하세요.\n\n"
            "질문들:"
        ))
    ])

    recent_memories = agent.memory.get_memories_summary(20)

    chain = focal_prompt | llm
    result = chain.invoke({
        "name": agent.name,
        "memories": recent_memories,
    })

    focal_points = [
        line.strip().lstrip("0123456789.-) ")
        for line in result.content.strip().split("\n")
        if line.strip()
    ][:3]

    # ── Step 2: 각 초점에 대해 관련 기억 검색 + 통찰 생성 ──
    insight_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "당신은 캐릭터의 기억을 분석하여 깊은 통찰을 생성하는 전문가입니다.\n"
            "주어진 질문과 관련 기억들을 종합하여 하나의 통찰을 생성하세요."
        )),
        ("human", (
            "캐릭터: {name}\n"
            "질문: {focal_point}\n\n"
            "관련 기억들:\n{related_memories}\n\n"
            "위 기억들을 종합하여 {name}이(가) 도출할 수 있는 통찰을 한 문장으로 작성하세요.\n\n"
            "통찰:"
        ))
    ])

    new_thoughts = []
    for focal_pt in focal_points:
        related = agent.memory.fetch_memories(focal_pt, k=5)
        related_str = "\n".join(
            f"  - {doc.page_content}" for doc in related
        ) if related else "  (관련 기억 없음)"

        try:
            chain = insight_prompt | llm
            result = chain.invoke({
                "name": agent.name,
                "focal_point": focal_pt,
                "related_memories": related_str,
            })

            insight = result.content.strip()

            doc = agent.memory.add_memory(
                content=insight,
                memory_type="thought",
                importance=8.0,
                created_at=agent.scratch.curr_time,
                metadata={
                    "agent_name": agent.name,
                    "focal_point": focal_pt,
                },
            )
            new_thoughts.append(doc)
        except Exception:
            continue

    agent.memory.reset_reflection_counter()

    return new_thoughts if new_thoughts else None


# ═══════════════════════════════════════════════════════════════════════════
#  대화 생성
# ═══════════════════════════════════════════════════════════════════════════
def generate_conversation(
    agent1: "GenerativeAgent",
    agent2: "GenerativeAgent",
    context: str = "",
) -> List[Dict[str, str]]:
    """
    두 에이전트 사이의 대화를 생성합니다.

    기존 프로젝트의 converse.py + plan.py → generate_convo() 에 대응.
    """
    llm = get_llm()

    a1_memories = agent1.memory.fetch_memories(
        f"{agent2.name}과의 대화", k=5
    )
    a2_memories = agent2.memory.fetch_memories(
        f"{agent1.name}과의 대화", k=5
    )

    a1_context = "\n".join(
        f"  - {doc.page_content}" for doc in a1_memories
    ) if a1_memories else "  (관련 기억 없음)"

    a2_context = "\n".join(
        f"  - {doc.page_content}" for doc in a2_memories
    ) if a2_memories else "  (관련 기억 없음)"

    convo_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "당신은 두 캐릭터의 자연스러운 대화를 생성하는 전문가입니다.\n"
            "각 캐릭터의 성격과 기억을 반영하여 현실적인 대화를 만들어주세요.\n"
            "대화는 자연스럽게 끝나야 합니다."
        )),
        ("human", (
            "캐릭터 1: {name1}\n"
            "설명: {desc1}\n"
            "관련 기억:\n{memories1}\n\n"
            "캐릭터 2: {name2}\n"
            "설명: {desc2}\n"
            "관련 기억:\n{memories2}\n\n"
            "상황: {context}\n"
            "위치: {location}\n\n"
            "두 캐릭터의 대화를 생성해주세요.\n"
            "각 발화를 '[이름]: 대사' 형식으로 작성하세요.\n"
            "4~8턴 정도의 자연스러운 대화를 만들어주세요.\n\n"
            "대화:"
        ))
    ])

    chain = convo_prompt | llm
    result = chain.invoke({
        "name1": agent1.name,
        "desc1": agent1.get_summary(),
        "memories1": a1_context,
        "name2": agent2.name,
        "desc2": agent2.get_summary(),
        "memories2": a2_context,
        "context": context or f"{agent1.name}과 {agent2.name}이 마주침",
        "location": agent1.scratch.curr_location,
    })

    # 대화 파싱
    conversation = []
    for line in result.content.strip().split("\n"):
        line = line.strip()
        if ":" in line and line:
            parts = line.split(":", 1)
            name = parts[0].strip()
            utterance = parts[1].strip().strip('"\'')
            if name and utterance:
                conversation.append({"name": name, "utterance": utterance})

    # 대화를 양쪽 에이전트의 메모리에 저장
    if conversation:
        convo_summary = " | ".join(
            f"{turn['name']}: {turn['utterance'][:50]}"
            for turn in conversation[:3]
        )
        now = agent1.scratch.curr_time or datetime.now()

        agent1.memory.add_memory(
            content=f"{agent2.name}와 대화함: {convo_summary}",
            memory_type="chat",
            importance=6.0,
            created_at=now,
        )
        agent2.memory.add_memory(
            content=f"{agent1.name}와 대화함: {convo_summary}",
            memory_type="chat",
            importance=6.0,
            created_at=now,
        )

    return conversation
