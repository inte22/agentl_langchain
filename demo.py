"""
demo.py
=======
LangChain Generative Agents 프로토타입의 대화형 CLI 데모.

기존 프로젝트의 reverie.py → open_server() 인터랙티브 프롬프트에 대응합니다.
사전 정의된 3명의 에이전트(Isabella, Klaus, Maria)로 시뮬레이션을 실행합니다.

사용법:
    python -m langchain_prototype.demo

명령어:
    step [N]           - N스텝 실행 (기본: 1)
    status             - 모든 에이전트 상태 조회
    status <name>      - 특정 에이전트 상태 조회
    memories <name>    - 특정 에이전트의 최근 기억 조회
    converse <A> <B>   - 두 에이전트 대화
    world              - 세계 상태 조회
    help               - 도움말
    quit / exit        - 종료
"""
from __future__ import annotations

import sys
import os

# 프로젝트 경로 설정
_this_dir = os.path.dirname(os.path.abspath(__file__))
_reverie_dir = os.path.dirname(_this_dir)
if _reverie_dir not in sys.path:
    sys.path.insert(0, _reverie_dir)

from datetime import datetime
from langchain_prototype.agent import GenerativeAgent
from langchain_prototype.simulation import Simulation


def create_default_agents() -> list[GenerativeAgent]:
    """
    기존 프로젝트의 기본 에이전트 3명을 생성합니다.
    (Isabella Rodriguez, Klaus Mueller, Maria Lopez)
    """
    isabella = GenerativeAgent(
        name="Isabella Rodriguez",
        age=34,
        traits="친절하고 사교적이며, 커뮤니티에 헌신적이다",
        status="Hobbs Cafe에서 발렌타인데이 파티를 준비하고 있다",
        lifestyle="Isabella는 Hobbs Cafe의 바리스타로 일하며 마을 사람들과 교류한다",
        initial_memories=[
            "Isabella Rodriguez는 Hobbs Cafe의 바리스타이다",
            "Isabella는 발렌타인데이 파티를 계획하고 있다",
            "Isabella는 매일 아침 6시에 일어난다",
            "Isabella는 마을 사람들과 친분이 두텁다",
            "Isabella는 라틴 음악을 좋아한다",
        ],
        curr_location="hobbs_cafe",
    )
    
    klaus = GenerativeAgent(
        name="Klaus Mueller",
        age=20,
        traits="학구적이고 열정적이며, 사회 문제에 관심이 많다",
        status="젠트리피케이션에 대한 연구 논문을 작성하고 있다",
        lifestyle="Klaus는 Oak Hill College 학생으로 도서관에서 많은 시간을 보낸다",
        initial_memories=[
            "Klaus Mueller는 Oak Hill College에서 사회학을 공부하고 있다",
            "Klaus는 젠트리피케이션이 저소득 커뮤니티에 미치는 영향에 대한 연구 논문을 작성 중이다",
            "Klaus는 매일 도서관에서 공부한다",
            "Klaus는 커피를 마시며 연구하는 것을 좋아한다",
            "Klaus는 Maria Lopez와 학교에서 자주 마주친다",
        ],
        curr_location="library",
    )
    
    maria = GenerativeAgent(
        name="Maria Lopez",
        age=18,
        traits="활발하고 호기심이 많으며, 게임과 공부를 병행한다",
        status="물리학 학위를 위해 공부하면서 Twitch에서 게임 스트리밍을 한다",
        lifestyle="Maria는 물리학과 학생으로 Hobbs Cafe에서 공부하고 식사하는 것을 좋아한다",
        initial_memories=[
            "Maria Lopez는 물리학 학위를 위해 공부하고 있다",
            "Maria는 Twitch에서 게임 스트리밍을 하여 부수입을 얻는다",
            "Maria는 거의 매일 Hobbs Cafe를 방문한다",
            "Maria는 Klaus Mueller와 학교에서 알게 되었다",
            "Maria는 최근 양자역학 수업에 관심이 많다",
        ],
        curr_location="hobbs_cafe",
    )
    
    return [isabella, klaus, maria]


def print_help():
    """도움말 출력"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║         🎭 LangChain Generative Agents 프로토타입            ║
╠══════════════════════════════════════════════════════════════╣
║  명령어:                                                      ║
║                                                              ║
║  step [N]           시뮬레이션 N스텝 실행 (기본: 1)            ║
║  status             모든 에이전트 상태 조회                     ║
║  status <이름>      특정 에이전트 상태 조회                     ║
║  memories <이름>    에이전트의 최근 기억 조회                   ║
║  converse <A> <B>   두 에이전트 간 대화 시작                   ║
║  world              세계 상태 조회                             ║
║  help               이 도움말 표시                             ║
║  quit / exit        종료                                      ║
╚══════════════════════════════════════════════════════════════╝
""")


def find_agent_by_partial_name(sim: Simulation, partial: str) -> str | None:
    """부분 이름으로 에이전트를 찾습니다."""
    partial_lower = partial.lower()
    for name in sim.agents:
        if partial_lower in name.lower():
            return name
    return None


def main():
    print("\n🎭 LangChain Generative Agents 프로토타입")
    print("   기존 Generative Agents 프로젝트의 LangChain 재구현")
    print("   ─────────────────────────────────────────\n")
    
    # 시뮬레이션 초기화
    sim = Simulation(
        start_time=datetime(2024, 2, 13, 7, 0, 0),
        step_minutes=30,
    )
    
    # 에이전트 추가
    agents = create_default_agents()
    for agent in agents:
        sim.add_agent(agent)
        print(f"  ✅ {agent.name} 추가됨 (📍 {agent.scratch.curr_location})")
    
    print(f"\n  ⏱️  시작 시간: {sim.curr_time.strftime('%Y-%m-%d %H:%M')}")
    print(f"  ⏩  스텝 간격: {sim.step_minutes}분\n")
    print_help()
    
    # 인터랙티브 루프
    while True:
        try:
            cmd = input("🎮 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 시뮬레이션을 종료합니다.")
            break
        
        if not cmd:
            continue
        
        parts = cmd.split()
        command = parts[0].lower()
        
        # ── step ─────────────────────────────────────────────────────
        if command == "step":
            n = 1
            if len(parts) > 1:
                try:
                    n = int(parts[1])
                except ValueError:
                    print("⚠️  스텝 수는 정수여야 합니다.")
                    continue
            
            print(f"\n🔄 {n}스텝 실행 중...\n")
            sim.run(n_steps=n, verbose=True)
        
        # ── status ───────────────────────────────────────────────────
        elif command == "status":
            if len(parts) > 1:
                name = find_agent_by_partial_name(sim, " ".join(parts[1:]))
                if name:
                    agent = sim.agents[name]
                    state = agent.get_state()
                    print(f"\n{'─'*50}")
                    print(f"  👤 {state['name']} ({state['age']}세)")
                    print(f"  📍 위치: {state['location']}")
                    print(f"  {state['current_action']['emoji']} {state['current_action']['description']}")
                    print(f"  🧠 기억 수: {state['memory_count']}")
                    if state['daily_plan']:
                        print(f"  📋 일일 계획:")
                        for line in state['daily_plan'].split('\n')[:5]:
                            if line.strip():
                                print(f"     {line.strip()}")
                    print(f"{'─'*50}\n")
                else:
                    print(f"⚠️  에이전트를 찾을 수 없습니다: {' '.join(parts[1:])}")
            else:
                print(f"\n{'═'*50}")
                print(f"  📊 전체 상태 | {sim.curr_time.strftime('%Y-%m-%d %H:%M')}")
                print(f"{'═'*50}")
                for name, agent in sim.agents.items():
                    emoji = agent.scratch.act_emoji
                    action = agent.scratch.act_description
                    loc = agent.scratch.curr_location
                    mems = len(agent.memory.memories)
                    print(f"  👤 {name}")
                    print(f"     📍 {loc} | {emoji} {action} | 🧠 {mems}")
                print(f"{'═'*50}\n")
        
        # ── memories ─────────────────────────────────────────────────
        elif command == "memories":
            if len(parts) < 2:
                print("⚠️  사용법: memories <에이전트 이름>")
                continue
            name = find_agent_by_partial_name(sim, " ".join(parts[1:]))
            if name:
                agent = sim.agents[name]
                memories = agent.memory.get_recent_memories(10)
                print(f"\n{'─'*50}")
                print(f"  🧠 {name}의 최근 기억")
                print(f"{'─'*50}")
                if memories:
                    for i, mem in enumerate(memories, 1):
                        mem_type = mem.metadata.get("memory_type", "?")
                        importance = mem.metadata.get("importance", "?")
                        icon = {"event": "📌", "thought": "💭", "chat": "💬"}.get(
                            mem_type, "📝"
                        )
                        print(f"  {i}. {icon} [{mem_type}] (중요도: {importance})")
                        print(f"     {mem.page_content}")
                else:
                    print("  (기억이 없습니다)")
                print(f"{'─'*50}\n")
            else:
                print(f"⚠️  에이전트를 찾을 수 없습니다: {' '.join(parts[1:])}")
        
        # ── converse ─────────────────────────────────────────────────
        elif command == "converse":
            if len(parts) < 3:
                print("⚠️  사용법: converse <에이전트1 이름> <에이전트2 이름>")
                print("   예: converse Isabella Klaus")
                continue
            
            # 이름을 찾기 위해 부분 매칭
            name1 = find_agent_by_partial_name(sim, parts[1])
            name2 = find_agent_by_partial_name(sim, parts[2])
            
            if not name1:
                print(f"⚠️  에이전트를 찾을 수 없습니다: {parts[1]}")
                continue
            if not name2:
                print(f"⚠️  에이전트를 찾을 수 없습니다: {parts[2]}")
                continue
            
            print(f"\n💬 {name1}와 {name2}의 대화를 생성합니다...\n")
            sim.converse_agents(name1, name2, verbose=True)
        
        # ── world ────────────────────────────────────────────────────
        elif command == "world":
            state = sim.get_world_state()
            print(f"\n{'═'*50}")
            print(f"  🌍 세계 상태")
            print(f"  ⏱️  {state['time']}")
            print(f"  📊 스텝: {state['step']}")
            print(f"  👥 에이전트: {len(state['agents'])}명")
            print(f"{'═'*50}\n")
        
        # ── help ─────────────────────────────────────────────────────
        elif command == "help":
            print_help()
        
        # ── quit ─────────────────────────────────────────────────────
        elif command in ("quit", "exit", "q"):
            print("\n👋 시뮬레이션을 종료합니다.")
            break
        
        else:
            print(f"⚠️  알 수 없는 명령어: {command}")
            print("    'help'를 입력하면 사용 가능한 명령어를 볼 수 있습니다.")


if __name__ == "__main__":
    main()
