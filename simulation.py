"""
simulation.py
=============
시뮬레이션 러너.

기존 프로젝트의 reverie.py (ReverieServer)에 대응하는 단순화된 시뮬레이션 엔진.
Maze/Selenium 의존성 없이 순수 텍스트 기반으로 동작합니다.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any

from langchain_prototype.agent import GenerativeAgent


# ═══════════════════════════════════════════════════════════════════════════
#  텍스트 기반 세계
# ═══════════════════════════════════════════════════════════════════════════
class TextWorld:
    """
    텍스트 기반 간단한 세계 상태.
    기존 프로젝트의 Maze 클래스를 단순화한 버전입니다.
    
    위치와 이벤트를 텍스트로 관리합니다.
    """

    # 기본 장소 정의
    DEFAULT_LOCATIONS = {
        "town center": {
            "description": "마을 중앙 광장. 분수대가 있고 사람들이 왕래한다.",
            "nearby": ["hobbs_cafe", "library", "park"],
        },
        "hobbs_cafe": {
            "description": "아늑한 카페. 커피 향이 나고 부드러운 재즈 음악이 흐른다.",
            "nearby": ["town_center", "bakery"],
        },
        "library": {
            "description": "Oak Hill College 도서관. 조용하고 책들로 가득하다.",
            "nearby": ["town_center", "college_campus"],
        },
        "park": {
            "description": "나무들이 우거진 공원. 벤치와 산책로가 있다.",
            "nearby": ["town_center", "residential_area"],
        },
        "college_campus": {
            "description": "Oak Hill College 캠퍼스. 학생들이 이동하고 있다.",
            "nearby": ["library", "dorm"],
        },
        "dorm": {
            "description": "대학 기숙사. 학생들의 방이 있다.",
            "nearby": ["college_campus"],
        },
        "bakery": {
            "description": "빵집. 갓 구운 빵 냄새가 진동한다.",
            "nearby": ["hobbs_cafe", "town_center"],
        },
        "residential_area": {
            "description": "주거 지역. 작은 집들이 줄지어 있다.",
            "nearby": ["town_center", "park"],
        },
    }

    def __init__(self, locations: Optional[Dict] = None):
        self.locations = locations or self.DEFAULT_LOCATIONS

    def get_location_description(self, location: str) -> str:
        """장소 설명을 반환합니다."""
        loc_data = self.locations.get(location, {})
        return loc_data.get("description", f"{location}")

    def get_nearby_locations(self, location: str) -> List[str]:
        """근처 장소 목록을 반환합니다."""
        loc_data = self.locations.get(location, {})
        return loc_data.get("nearby", [])

    def generate_ambient_events(
        self, location: str, agents_at_location: List[str]
    ) -> List[str]:
        """
        현재 장소에서 발생하는 주변 이벤트를 생성합니다.
        기존 프로젝트에서 maze.access_tile()["events"]에 대응.
        """
        events = []
        desc = self.get_location_description(location)
        events.append(desc)
        
        # 같은 장소에 있는 다른 에이전트 정보
        for agent_name in agents_at_location:
            events.append(f"{agent_name}이(가) 근처에 있다.")
        
        return events


# ═══════════════════════════════════════════════════════════════════════════
#  Simulation – 시뮬레이션 러너
# ═══════════════════════════════════════════════════════════════════════════
class Simulation:
    """
    에이전트들의 시뮬레이션을 관리합니다.
    
    기존 프로젝트의 ReverieServer에 대응합니다.
    
    주요 기능:
      - add_agent(): 에이전트 추가
      - run_step(): 한 스텝 실행
      - run(n_steps): N 스텝 연속 실행
      - get_world_state(): 현재 세계 상태 조회
    """

    def __init__(
        self,
        start_time: Optional[datetime] = None,
        step_minutes: int = 10,
    ):
        """
        Args:
            start_time: 시뮬레이션 시작 시간
            step_minutes: 한 스텝당 경과 시간(분)
        """
        self.agents: Dict[str, GenerativeAgent] = {}
        self.world = TextWorld()
        self.curr_time = start_time or datetime(2024, 2, 13, 7, 0, 0)
        self.step_minutes = step_minutes
        self.step_count = 0
        self.history: List[Dict[str, Any]] = []

    def add_agent(self, agent: GenerativeAgent) -> None:
        """에이전트를 시뮬레이션에 추가합니다."""
        self.agents[agent.name] = agent

    def run_step(self, verbose: bool = True) -> Dict[str, Any]:
        """
        시뮬레이션을 한 스텝 진행합니다.
        
        기존 프로젝트의 ReverieServer.start_server()의 
        한 번의 반복 루프에 대응합니다.
        
        과정:
          1. 각 에이전트의 현재 위치에서 관찰 가능한 이벤트 생성
          2. 각 에이전트의 인지 사이클(move) 실행
          3. 시간 진행
          4. 결과 기록
        """
        self.step_count += 1
        step_results = {}
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"  ⏱️  Step {self.step_count} | "
                  f"{self.curr_time.strftime('%Y-%m-%d %H:%M')}")
            print(f"{'='*60}")
        
        for name, agent in self.agents.items():
            # 1. 같은 장소에 있는 다른 에이전트 확인
            location = agent.scratch.curr_location
            agents_at_location = [
                other_name for other_name, other_agent in self.agents.items()
                if other_name != name
                and other_agent.scratch.curr_location == location
            ]
            
            # 2. 주변 이벤트 생성
            observations = self.world.generate_ambient_events(
                location, agents_at_location
            )
            
            # 3. 에이전트 인지 사이클 실행
            try:
                result = agent.move(
                    observations=observations,
                    curr_time=self.curr_time,
                    other_agents=self.agents,
                    available_locations=list(self.world.locations.keys()),
                )
                step_results[name] = result
                
                if verbose:
                    emoji = agent.scratch.act_emoji
                    action = agent.scratch.act_description
                    loc = agent.scratch.curr_location
                    print(f"\n  👤 {name}")
                    print(f"     📍 {loc}")
                    print(f"     {emoji} {action}")
                    if result.get("reflected"):
                        print(f"     💭 (리플렉션 수행)")
                    if result.get("new_day"):
                        print(f"     🌅 ({result['new_day']})")
            
            except Exception as e:
                step_results[name] = {"error": str(e)}
                if verbose:
                    print(f"\n  👤 {name}")
                    print(f"     ❌ 오류: {e}")
        
        # 시간 진행
        self.curr_time += timedelta(minutes=self.step_minutes)
        
        # 결과 기록
        record = {
            "step": self.step_count,
            "time": self.curr_time.isoformat(),
            "results": step_results,
        }
        self.history.append(record)
        
        return record

    def run(self, n_steps: int = 1, verbose: bool = True) -> List[Dict]:
        """n 스텝 연속 실행합니다."""
        results = []
        for _ in range(n_steps):
            result = self.run_step(verbose=verbose)
            results.append(result)
        return results

    def get_world_state(self) -> Dict[str, Any]:
        """현재 세계 상태를 반환합니다."""
        return {
            "time": self.curr_time.isoformat(),
            "step": self.step_count,
            "agents": {
                name: agent.get_state()
                for name, agent in self.agents.items()
            },
        }

    def converse_agents(
        self,
        agent1_name: str,
        agent2_name: str,
        context: str = "",
        verbose: bool = True,
    ) -> List[Dict[str, str]]:
        """두 에이전트 사이의 대화를 시작합니다."""
        agent1 = self.agents.get(agent1_name)
        agent2 = self.agents.get(agent2_name)
        
        if not agent1 or not agent2:
            raise ValueError(f"에이전트를 찾을 수 없습니다: {agent1_name}, {agent2_name}")
        
        conversation = agent1.converse(agent2, context)
        
        if verbose and conversation:
            print(f"\n{'─'*50}")
            print(f"  💬 대화: {agent1_name} ↔ {agent2_name}")
            print(f"  📍 위치: {agent1.scratch.curr_location}")
            print(f"{'─'*50}")
            for turn in conversation:
                print(f"  {turn['name']}: \"{turn['utterance']}\"")
            print(f"{'─'*50}\n")
        
        return conversation
