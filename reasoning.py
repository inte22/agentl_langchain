"""
reasoning.py
=============
상세 추론 모듈 – 기존 plan.py의 세부 추론 기능을 LangChain으로 구현.

기존 plan.py에는 30개 함수가 있습니다. 이 모듈은 그 중 프로토타입의 
cognitive.py에 누락된 핵심 추론 기능들을 추가합니다:

1. 장기 계획 (Long-term Planning)
   - generate_wake_up_hour()      : 기상 시간 결정
   - generate_hourly_schedule()   : 시간별 일정 생성
   - generate_task_decomp()       : 작업을 세부 단위로 분해
   - revise_identity()            : 경험 기반 정체성 갱신

2. 행동 위치 결정 (Action Location)
   - generate_action_location()   : 행동할 장소 결정 (sector/arena)

3. 반응 결정 (Reaction Decision)
   - should_react()               : 다른 에이전트에 반응할지 결정
   - decide_to_talk()             : 대화를 시작할지 결정
   - decide_to_react()            : 어떤 반응을 할지 결정

4. 이벤트 분석 (Event Analysis)
   - generate_event_triple()      : (주어, 서술어, 목적어) 트리플 생성
   - generate_action_pronunciatio(): 행동을 이모지로 변환

5. 일정 재조정 (Schedule Revision)
   - revise_schedule()            : 끼어든 행동에 따른 일정 재구성
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, List, Dict, Tuple, Optional, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from langchain_prototype.config import get_llm

if TYPE_CHECKING:
    from langchain_prototype.agent import GenerativeAgent


# ═══════════════════════════════════════════════════════════════════════════
#  1. 장기 계획 (Long-term Planning)
# ═══════════════════════════════════════════════════════════════════════════

def generate_wake_up_hour(agent: "GenerativeAgent") -> int:
    """
    에이전트의 기상 시간을 결정합니다.
    
    기존: plan.py → generate_wake_up_hour()
    
    Returns:
        기상 시각 (0~23 정수). 예: 7
    """
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You determine a character's wake-up time based on their profile."),
        ("human", (
            "Name: {name}\n"
            "Age: {age}\n"
            "Traits: {traits}\n"
            "Lifestyle: {lifestyle}\n"
            "Status: {status}\n\n"
            "What time does {name} typically wake up? "
            "Answer with ONLY a single integer (the hour in 24-hour format).\n"
            "For example: 7"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "age": agent.age,
            "traits": agent.traits,
            "lifestyle": agent.lifestyle,
            "status": agent.status,
        })
        digits = "".join(c for c in result.content if c.isdigit())
        hour = int(digits) if digits else 7
        return max(4, min(12, hour))
    except Exception:
        return 7


def generate_hourly_schedule(
    agent: "GenerativeAgent",
    wake_up_hour: int,
) -> List[Tuple[str, int]]:
    """
    시간별 일정을 생성합니다. (행동 설명, 지속 시간(분)) 리스트를 반환.
    
    기존: plan.py → generate_hourly_schedule()
    
    Returns:
        예: [("sleeping", 420), ("morning routine", 60), ("working", 240), ...]
        총합이 1440분(24시간)이 되어야 합니다.
    """
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You create detailed daily schedules for simulation characters.\n"
            "Each activity must have a description and duration in minutes.\n"
            "The total duration MUST equal exactly 1440 minutes (24 hours)."
        )),
        ("human", (
            "Character: {name}\n"
            "Age: {age}\n"
            "Traits: {traits}\n"
            "Lifestyle: {lifestyle}\n"
            "Status: {status}\n"
            "Daily plan overview: {daily_plan}\n"
            "Wake-up hour: {wake_up_hour}:00\n\n"
            "Create a detailed hourly schedule starting from midnight (00:00).\n"
            "Format EACH LINE as: activity_description | duration_in_minutes\n"
            "The durations must add up to exactly 1440.\n\n"
            "Example:\n"
            "sleeping | 420\n"
            "waking up and morning routine | 60\n"
            "having breakfast | 30\n"
            "...\n"
            "going to bed | 60\n\n"
            "Schedule:"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "age": agent.age,
            "traits": agent.traits,
            "lifestyle": agent.lifestyle,
            "status": agent.status,
            "daily_plan": agent.scratch.daily_plan_str or "No specific plan",
            "wake_up_hour": wake_up_hour,
        })
        
        schedule = []
        total_minutes = 0
        for line in result.content.strip().split("\n"):
            line = line.strip().lstrip("- •0123456789.)")
            if "|" in line:
                parts = line.split("|")
                desc = parts[0].strip()
                try:
                    dur = int("".join(c for c in parts[1] if c.isdigit()))
                    if dur > 0 and desc:
                        schedule.append((desc, dur))
                        total_minutes += dur
                except (ValueError, IndexError):
                    continue
        
        # 합이 1440이 아닌 경우 보정
        if schedule and total_minutes != 1440:
            diff = 1440 - total_minutes
            if diff > 0:
                schedule.append(("sleeping", diff))
            elif diff < 0 and schedule:
                schedule[-1] = (schedule[-1][0], max(1, schedule[-1][1] + diff))
        
        if not schedule:
            # 기본 스케줄
            sleep_before = wake_up_hour * 60
            schedule = [
                ("sleeping", sleep_before),
                ("morning routine", 60),
                ("working/studying", 300),
                ("lunch break", 60),
                ("working/studying", 240),
                ("dinner", 60),
                ("leisure time", 180),
                ("preparing for bed", 60),
                ("sleeping", 1440 - sleep_before - 960),
            ]
        
        return schedule
    except Exception:
        return [
            ("sleeping", wake_up_hour * 60),
            ("daily activities", 960),
            ("sleeping", 1440 - wake_up_hour * 60 - 960),
        ]


def generate_task_decomp(
    agent: "GenerativeAgent",
    task: str,
    duration: int,
) -> List[Tuple[str, int]]:
    """
    큰 작업을 세부 단위로 분해합니다.
    
    기존: plan.py → generate_task_decomp()
    
    예: "morning routine" (60분) →
        [("going to bathroom", 5), ("brushing teeth", 5), 
         ("taking a shower", 15), ("getting dressed", 10), 
         ("eating breakfast", 15), ("checking email", 10)]
    
    Args:
        agent: GenerativeAgent 인스턴스
        task: 작업 설명 (예: "morning routine")
        duration: 총 지속 시간(분)
    
    Returns:
        [(서브태스크 설명, 시간(분)), ...] 리스트
    """
    # 수면 관련 작업은 분해하지 않음 (기존 plan.py의 determine_decomp 로직)
    if "sleep" in task.lower() or "bed" in task.lower():
        if duration > 60:
            return [(task, duration)]
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You decompose a high-level task into specific sub-tasks.\n"
            "The sub-task durations must add up to exactly the given total duration."
        )),
        ("human", (
            "Character: {name}\n"
            "Task: {task}\n"
            "Total duration: {duration} minutes\n\n"
            "Break this task into specific, concrete sub-tasks.\n"
            "Format EACH LINE as: sub_task_description | duration_in_minutes\n"
            "The durations must add up to exactly {duration} minutes.\n\n"
            "Example for 'morning routine' (60 minutes):\n"
            "going to the bathroom | 5\n"
            "taking a shower | 15\n"
            "getting dressed | 10\n"
            "eating breakfast | 20\n"
            "checking email | 10\n\n"
            "Sub-tasks:"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "task": task,
            "duration": duration,
        })
        
        subtasks = []
        total = 0
        for line in result.content.strip().split("\n"):
            line = line.strip().lstrip("- •0123456789.)")
            if "|" in line:
                parts = line.split("|")
                desc = parts[0].strip()
                try:
                    dur = int("".join(c for c in parts[1] if c.isdigit()))
                    if dur > 0 and desc:
                        parent = task.split("(")[0].strip() if "(" in task else task
                        subtasks.append((f"{parent} ({desc})", dur))
                        total += dur
                except (ValueError, IndexError):
                    continue
        
        # 시간 보정
        if subtasks and total != duration:
            diff = duration - total
            if diff > 0:
                subtasks[-1] = (subtasks[-1][0], subtasks[-1][1] + diff)
            elif diff < 0:
                subtasks[-1] = (subtasks[-1][0], max(1, subtasks[-1][1] + diff))
        
        return subtasks if subtasks else [(task, duration)]
    except Exception:
        return [(task, duration)]


def revise_identity(agent: "GenerativeAgent") -> str:
    """
    경험을 바탕으로 에이전트의 자기 인식(status)을 갱신합니다.
    
    기존: plan.py → revise_identity()
    - 최근 기억을 기반으로 현재 상태 재평가
    - 새로운 일일 계획 요약 생성
    
    Returns:
        갱신된 status 문자열
    """
    llm = get_llm()
    
    recent_memories = agent.memory.get_memories_summary(15)
    
    # Step 1: 중요한 기억 기반 계획 노트
    plan_prompt = ChatPromptTemplate.from_messages([
        ("system", "You help characters plan their day based on recent experiences."),
        ("human", (
            "Character: {name}\n"
            "Recent memories and events:\n{memories}\n\n"
            "Given the above, is there anything {name} should remember "
            "as they plan for today? If there is scheduling information, "
            "be as specific as possible.\n\n"
            "Write from {name}'s perspective:"
        ))
    ])
    
    try:
        chain = plan_prompt | llm
        plan_note = chain.invoke({
            "name": agent.name,
            "memories": recent_memories,
        }).content.strip()
    except Exception:
        plan_note = ""
    
    # Step 2: 감정 요약
    thought_prompt = ChatPromptTemplate.from_messages([
        ("system", "You summarize a character's feelings and state of mind."),
        ("human", (
            "Character: {name}\n"
            "Recent memories:\n{memories}\n\n"
            "Given the above, how might we summarize {name}'s feelings "
            "about their recent experiences?\n\n"
            "Write from {name}'s perspective:"
        ))
    ])
    
    try:
        chain = thought_prompt | llm
        thought_note = chain.invoke({
            "name": agent.name,
            "memories": recent_memories,
        }).content.strip()
    except Exception:
        thought_note = ""
    
    # Step 3: 새로운 상태 생성
    status_prompt = ChatPromptTemplate.from_messages([
        ("system", "You update a character's current status based on new insights."),
        ("human", (
            "{name}'s previous status:\n{old_status}\n\n"
            "{name}'s planning thoughts:\n{plan_note}\n\n"
            "{name}'s emotional state:\n{thought_note}\n\n"
            "Given the above, write {name}'s updated status in third person. "
            "Be specific about what they are currently focused on.\n\n"
            "Status:"
        ))
    ])
    
    try:
        chain = status_prompt | llm
        new_status = chain.invoke({
            "name": agent.name,
            "old_status": agent.status,
            "plan_note": plan_note,
            "thought_note": thought_note,
        }).content.strip()
        
        agent.status = new_status
        return new_status
    except Exception:
        return agent.status


# ═══════════════════════════════════════════════════════════════════════════
#  2. 행동 위치 결정 (Action Location)
# ═══════════════════════════════════════════════════════════════════════════

def generate_action_location(
    agent: "GenerativeAgent",
    action_description: str,
    available_locations: List[str],
) -> str:
    """
    행동에 적합한 장소를 결정합니다.
    
    기존: plan.py → generate_action_sector() + generate_action_arena()
    
    Args:
        agent: GenerativeAgent 인스턴스
        action_description: 행동 설명
        available_locations: 이용 가능한 장소 목록
    
    Returns:
        선택된 장소 이름
    """
    if not available_locations:
        return agent.scratch.curr_location
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You decide where a character should go to perform an action."),
        ("human", (
            "Character: {name}\n"
            "Action: {action}\n"
            "Current location: {curr_location}\n"
            "Available locations:\n{locations}\n\n"
            "Which location is most appropriate for this action?\n"
            "Answer with ONLY the location name from the list above:"
        ))
    ])
    
    locations_str = "\n".join(f"  - {loc}" for loc in available_locations)
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "action": action_description,
            "curr_location": agent.scratch.curr_location,
            "locations": locations_str,
        })
        
        chosen = result.content.strip().strip("- •\"'")
        # 실제 장소 목록에서 매칭
        for loc in available_locations:
            if loc.lower() in chosen.lower() or chosen.lower() in loc.lower():
                return loc
        return agent.scratch.curr_location
    except Exception:
        return agent.scratch.curr_location


# ═══════════════════════════════════════════════════════════════════════════
#  3. 반응 결정 (Reaction Decision)
# ═══════════════════════════════════════════════════════════════════════════

def should_react(
    agent: "GenerativeAgent",
    target_name: str,
    target_action: str,
    context_memories: List[Document],
) -> str:
    """
    다른 에이전트에 대해 어떻게 반응할지 결정합니다.
    
    기존: plan.py → _should_react() + lets_talk() + lets_react()
    
    Args:
        agent: 현재 에이전트
        target_name: 상대 에이전트 이름
        target_action: 상대의 현재 행동 설명
        context_memories: 상대와 관련된 기억들
    
    Returns:
        "chat" - 대화 시작
        "wait" - 기다리기
        "none" - 반응하지 않음
    """
    # 수면 중이면 반응하지 않음
    if "sleeping" in agent.scratch.act_description.lower():
        return "none"
    if "sleeping" in target_action.lower():
        return "none"
    
    llm = get_llm()
    
    memories_str = "\n".join(
        f"  - {doc.page_content}" for doc in context_memories
    ) if context_memories else "  (no relevant memories)"
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You decide how a character should react to encountering another character.\n"
            "Consider their relationship, current activities, and context."
        )),
        ("human", (
            "Character: {name}\n"
            "Character's current action: {my_action}\n\n"
            "Encountered: {target_name}\n"
            "{target_name}'s current action: {target_action}\n\n"
            "Relevant memories about {target_name}:\n{memories}\n\n"
            "How should {name} react?\n"
            "Options:\n"
            "  1. CHAT - Start a conversation with {target_name}\n"
            "  2. WAIT - Wait for {target_name} to finish their current action\n"
            "  3. NONE - Continue with current activity, no reaction needed\n\n"
            "Answer with ONLY one word: CHAT, WAIT, or NONE"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "my_action": agent.scratch.act_description,
            "target_name": target_name,
            "target_action": target_action,
            "memories": memories_str,
        })
        
        answer = result.content.strip().upper()
        if "CHAT" in answer:
            return "chat"
        elif "WAIT" in answer:
            return "wait"
        return "none"
    except Exception:
        return "none"


def decide_to_talk(
    agent: "GenerativeAgent",
    target_name: str,
    context: str = "",
) -> bool:
    """
    대화를 시작할지 결정합니다.
    
    기존: plan.py → generate_decide_to_talk()
    
    Returns:
        True: 대화 시작, False: 대화하지 않음
    """
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You decide whether a character would initiate a conversation."),
        ("human", (
            "Character: {name}\n"
            "Traits: {traits}\n"
            "Current action: {action}\n\n"
            "Potential conversation partner: {target}\n"
            "Context: {context}\n\n"
            "Would {name} initiate a conversation with {target} right now?\n"
            "Consider their personality, current activity, and context.\n\n"
            "Answer with ONLY: True or False"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "traits": agent.traits,
            "action": agent.scratch.act_description,
            "target": target_name,
            "context": context or "They are in the same area.",
        })
        return "true" in result.content.strip().lower()
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════════
#  4. 이벤트 분석 (Event Analysis)
# ═══════════════════════════════════════════════════════════════════════════

def generate_event_triple(
    agent: "GenerativeAgent",
    action_description: str,
) -> Tuple[str, str, str]:
    """
    행동 설명에서 (주어, 서술어, 목적어) 트리플을 추출합니다.
    
    기존: plan.py → generate_action_event_triple()
    
    예: "Klaus is reading a book at the library"
        → ("Klaus Mueller", "reading", "a book")
    
    Returns:
        (subject, predicate, object) 튜플
    """
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You extract (subject, predicate, object) triples from action descriptions.\n"
            "Return exactly three items separated by | characters."
        )),
        ("human", (
            "Character: {name}\n"
            "Action: {action}\n\n"
            "Extract the event triple (subject | predicate | object).\n"
            "Example: 'Klaus is reading a book' → Klaus Mueller | reading | a book\n\n"
            "Triple:"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "action": action_description,
        })
        
        parts = result.content.strip().split("|")
        if len(parts) >= 3:
            return (parts[0].strip(), parts[1].strip(), parts[2].strip())
        elif len(parts) == 2:
            return (parts[0].strip(), parts[1].strip(), "")
        return (agent.name, action_description, "")
    except Exception:
        return (agent.name, action_description, "")


# ═══════════════════════════════════════════════════════════════════════════
#  5. 일정 재조정 (Schedule Revision)
# ═══════════════════════════════════════════════════════════════════════════

def revise_schedule(
    agent: "GenerativeAgent",
    inserted_action: str,
    inserted_duration: int,
    current_schedule: List[Tuple[str, int]],
) -> List[Tuple[str, int]]:
    """
    끼어든 행동에 맞춰 일정을 재조정합니다.
    
    기존: plan.py → generate_new_decomp_schedule()
    
    예: 대화가 끼어들면, 남은 일정을 재구성하여 총 시간을 맞춤.
    
    Args:
        agent: GenerativeAgent 인스턴스
        inserted_action: 끼어든 행동 설명
        inserted_duration: 끼어든 행동 시간(분)
        current_schedule: 현재 남은 일정
    
    Returns:
        재조정된 일정 리스트
    """
    if not current_schedule:
        return [(inserted_action, inserted_duration)]
    
    llm = get_llm()
    
    remaining_time = sum(dur for _, dur in current_schedule) - inserted_duration
    schedule_str = "\n".join(
        f"  - {desc} ({dur} min)" for desc, dur in current_schedule
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You revise a character's schedule to accommodate an interruption.\n"
            "Adjust the remaining activities to fit within the available time."
        )),
        ("human", (
            "Character: {name}\n\n"
            "Current remaining schedule:\n{schedule}\n\n"
            "Interruption: {inserted_action} ({inserted_duration} min)\n\n"
            "Remaining available time after interruption: {remaining_time} minutes\n\n"
            "Revise the schedule to include the interruption and fit all activities "
            "within the total time. Some activities may need to be shortened or removed.\n\n"
            "Format EACH LINE as: activity | duration_in_minutes\n"
            "Start with the interruption first.\n\n"
            "Revised schedule:"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "schedule": schedule_str,
            "inserted_action": inserted_action,
            "inserted_duration": inserted_duration,
            "remaining_time": max(0, remaining_time),
        })
        
        revised = []
        for line in result.content.strip().split("\n"):
            line = line.strip().lstrip("- •0123456789.)")
            if "|" in line:
                parts = line.split("|")
                desc = parts[0].strip()
                try:
                    dur = int("".join(c for c in parts[1] if c.isdigit()))
                    if dur > 0 and desc:
                        revised.append((desc, dur))
                except (ValueError, IndexError):
                    continue
        
        return revised if revised else [(inserted_action, inserted_duration)]
    except Exception:
        return [(inserted_action, inserted_duration)] + current_schedule


# ═══════════════════════════════════════════════════════════════════════════
#  6. 대화 요약 (Conversation Summary)
# ═══════════════════════════════════════════════════════════════════════════

def generate_conversation_summary(
    agent: "GenerativeAgent",
    conversation: List[Dict[str, str]],
) -> str:
    """
    대화 내용을 요약합니다.
    
    기존: plan.py → generate_convo_summary()
    
    Returns:
        대화 요약 문자열
    """
    llm = get_llm()
    
    convo_str = "\n".join(
        f"{turn['name']}: {turn['utterance']}" for turn in conversation
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You summarize conversations concisely."),
        ("human", (
            "Summarize the following conversation in one sentence "
            "from {name}'s perspective:\n\n"
            "{conversation}\n\n"
            "Summary:"
        ))
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({
            "name": agent.name,
            "conversation": convo_str,
        })
        return result.content.strip()
    except Exception:
        participants = set(t["name"] for t in conversation)
        return f"{agent.name} had a conversation with {', '.join(participants - {agent.name})}"
