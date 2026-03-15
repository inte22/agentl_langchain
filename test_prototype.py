"""
test_prototype.py
=================
LangChain Generative Agents 프로토타입 테스트.

테스트 카테고리:
  1. 메모리 시스템 단위 테스트 (FakeEmbeddings 사용)
  2. 에이전트 구조 테스트
  3. 시뮬레이션 구조 테스트

참고: API 호출 없이 구조적 검증만 수행합니다.
"""
import sys
import os
import random
import unittest
from datetime import datetime
from typing import List

# 경로 설정
_this_dir = os.path.dirname(os.path.abspath(__file__))
_reverie_dir = os.path.dirname(_this_dir)
if _reverie_dir not in sys.path:
    sys.path.insert(0, _reverie_dir)

# ── 커스텀 FakeEmbeddings (API 호출 없이 테스트용) ──────────────────────
from langchain_core.embeddings import Embeddings


class DeterministicFakeEmbeddings(Embeddings):
    """
    테스트용 결정론적 가짜 임베딩.
    텍스트의 해시 값을 기반으로 고정된 임베딩 벡터를 생성합니다.
    """
    def __init__(self, size: int = 128):
        self.size = size
    
    def _embed(self, text: str) -> List[float]:
        rng = random.Random(hash(text) % (2**31))
        return [rng.random() for _ in range(self.size)]
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]
    
    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def get_fake_embeddings():
    return DeterministicFakeEmbeddings(size=128)


# ═══════════════════════════════════════════════════════════════════════════
#  1. ScratchMemory 테스트
# ═══════════════════════════════════════════════════════════════════════════
class TestScratchMemory(unittest.TestCase):
    """ScratchMemory 단위 테스트"""
    
    def test_creation(self):
        from langchain_prototype.memory import ScratchMemory
        scratch = ScratchMemory()
        self.assertEqual(scratch.curr_location, "town center")
        self.assertEqual(scratch.act_description, "idle")
        self.assertIsNone(scratch.curr_time)
    
    def test_status_string(self):
        from langchain_prototype.memory import ScratchMemory
        scratch = ScratchMemory(
            curr_time=datetime(2024, 2, 13, 8, 0),
            curr_location="hobbs_cafe",
            act_description="커피를 마시고 있다",
            act_emoji="☕",
        )
        status = scratch.get_status_str()
        self.assertIn("2024-02-13", status)
        self.assertIn("hobbs_cafe", status)
        self.assertIn("커피를 마시고 있다", status)
    
    def test_default_cognitive_params(self):
        from langchain_prototype.memory import ScratchMemory
        scratch = ScratchMemory()
        self.assertEqual(scratch.vision_r, 4)
        self.assertEqual(scratch.att_bandwidth, 3)
        self.assertEqual(scratch.retention, 5)


# ═══════════════════════════════════════════════════════════════════════════
#  2. GenerativeAgentMemory 테스트
# ═══════════════════════════════════════════════════════════════════════════
class TestGenerativeAgentMemory(unittest.TestCase):
    """GenerativeAgentMemory 단위 테스트 (FakeEmbeddings 사용)"""
    
    def _make_memory(self):
        from langchain_prototype.memory import GenerativeAgentMemory
        return GenerativeAgentMemory(embeddings=get_fake_embeddings())
    
    def test_creation(self):
        memory = self._make_memory()
        self.assertEqual(len(memory.memories), 0)
        self.assertFalse(memory.should_reflect)
        self.assertIsNone(memory.vectorstore)  # lazy init
    
    def test_add_memory(self):
        memory = self._make_memory()
        doc = memory.add_memory(
            content="테스트 이벤트",
            memory_type="event",
            importance=7.0,
        )
        self.assertEqual(len(memory.memories), 1)
        self.assertEqual(doc.page_content, "테스트 이벤트")
        self.assertEqual(doc.metadata["memory_type"], "event")
        self.assertEqual(doc.metadata["importance"], 7.0)
        self.assertIsNotNone(memory.vectorstore)  # lazy init 완료
    
    def test_add_multiple_memories(self):
        memory = self._make_memory()
        for i in range(5):
            memory.add_memory(f"이벤트 {i}", importance=3.0)
        self.assertEqual(len(memory.memories), 5)
    
    def test_reflection_trigger(self):
        memory = self._make_memory()
        for i in range(9):
            memory.add_memory(f"이벤트 {i}", importance=10.0)
        self.assertFalse(memory.should_reflect)  # 90 < 100
        
        memory.add_memory("중요 이벤트", importance=10.0)
        self.assertTrue(memory.should_reflect)  # 100 >= 100
        
        memory.reset_reflection_counter()
        self.assertFalse(memory.should_reflect)
    
    def test_recent_memories(self):
        memory = self._make_memory()
        for i in range(15):
            memory.add_memory(f"이벤트 {i}")
        
        recent = memory.get_recent_memories(5)
        self.assertEqual(len(recent), 5)
        self.assertEqual(recent[-1].page_content, "이벤트 14")
    
    def test_fetch_memories(self):
        memory = self._make_memory()
        memory.add_memory("물리학 수업에 참석했다")
        memory.add_memory("카페에서 커피를 마셨다")
        memory.add_memory("도서관에서 연구 논문을 읽었다")
        
        results = memory.fetch_memories("물리학 공부", k=2)
        self.assertIsInstance(results, list)
        self.assertTrue(len(results) <= 2)
    
    def test_memories_summary(self):
        memory = self._make_memory()
        self.assertEqual(memory.get_memories_summary(), "아직 기억이 없습니다.")
        
        memory.add_memory("테스트 메모리", memory_type="event")
        summary = memory.get_memories_summary()
        self.assertIn("[event]", summary)
        self.assertIn("테스트 메모리", summary)


# ═══════════════════════════════════════════════════════════════════════════
#  3. GenerativeAgent 구조 테스트
# ═══════════════════════════════════════════════════════════════════════════
class TestGenerativeAgent(unittest.TestCase):
    """GenerativeAgent 구조 테스트"""
    
    def _make_agent(self, **kwargs):
        from langchain_prototype.agent import GenerativeAgent
        # 메모리의 embeddings를 가짜로 대체
        agent = GenerativeAgent.__new__(GenerativeAgent)
        agent.name = kwargs.get("name", "Test Agent")
        agent.age = kwargs.get("age", 25)
        agent.traits = kwargs.get("traits", "friendly")
        agent.status = kwargs.get("status", "idle")
        agent.lifestyle = kwargs.get("lifestyle", "")
        
        from langchain_prototype.memory import GenerativeAgentMemory, ScratchMemory
        agent.memory = GenerativeAgentMemory(embeddings=get_fake_embeddings())
        agent.scratch = ScratchMemory(
            curr_location=kwargs.get("curr_location", "town center")
        )
        
        if "initial_memories" in kwargs:
            for mem in kwargs["initial_memories"]:
                agent.memory.add_memory(mem, importance=5.0)
        
        return agent
    
    def test_agent_creation(self):
        agent = self._make_agent(
            name="Test Agent",
            age=25,
            initial_memories=["I am a test agent", "I live in the town center"],
        )
        self.assertEqual(agent.name, "Test Agent")
        self.assertEqual(agent.age, 25)
        self.assertEqual(len(agent.memory.memories), 2)
    
    def test_agent_summary(self):
        agent = self._make_agent(
            name="Isabella Rodriguez",
            age=34,
            traits="friendly",
            status="working at cafe",
        )
        summary = agent.get_summary()
        self.assertIn("Isabella Rodriguez", summary)
        self.assertIn("34", summary)
        self.assertIn("friendly", summary)
    
    def test_agent_state(self):
        agent = self._make_agent(
            name="Klaus Mueller",
            age=20,
            curr_location="library",
        )
        state = agent.get_state()
        self.assertEqual(state["name"], "Klaus Mueller")
        self.assertEqual(state["location"], "library")
        self.assertIn("current_action", state)
    
    def test_agent_repr(self):
        agent = self._make_agent(name="Maria Lopez")
        repr_str = repr(agent)
        self.assertIn("Maria Lopez", repr_str)


# ═══════════════════════════════════════════════════════════════════════════
#  4. TextWorld 테스트
# ═══════════════════════════════════════════════════════════════════════════
class TestTextWorld(unittest.TestCase):
    """TextWorld 테스트"""
    
    def test_locations(self):
        from langchain_prototype.simulation import TextWorld
        world = TextWorld()
        
        desc = world.get_location_description("hobbs_cafe")
        self.assertIn("카페", desc)
        
        nearby = world.get_nearby_locations("town center")
        self.assertTrue(len(nearby) > 0)
    
    def test_ambient_events(self):
        from langchain_prototype.simulation import TextWorld
        world = TextWorld()
        
        events = world.generate_ambient_events("library", ["Klaus Mueller"])
        self.assertTrue(len(events) >= 2)
        self.assertTrue(any("Klaus Mueller" in e for e in events))
    
    def test_unknown_location(self):
        from langchain_prototype.simulation import TextWorld
        world = TextWorld()
        
        desc = world.get_location_description("unknown_place")
        self.assertIsInstance(desc, str)


# ═══════════════════════════════════════════════════════════════════════════
#  5. Simulation 구조 테스트
# ═══════════════════════════════════════════════════════════════════════════
class TestSimulation(unittest.TestCase):
    """Simulation 구조 테스트"""
    
    def _make_sim_with_agents(self):
        from langchain_prototype.simulation import Simulation
        sim = Simulation(start_time=datetime(2024, 2, 13, 7, 0))
        
        # 에이전트를 FakeEmbeddings로 생성
        agent1 = self._make_agent("Agent1")
        agent2 = self._make_agent("Agent2")
        sim.add_agent(agent1)
        sim.add_agent(agent2)
        return sim
    
    def _make_agent(self, name, location="town center"):
        from langchain_prototype.agent import GenerativeAgent
        from langchain_prototype.memory import GenerativeAgentMemory, ScratchMemory
        
        agent = GenerativeAgent.__new__(GenerativeAgent)
        agent.name = name
        agent.age = 25
        agent.traits = ""
        agent.status = "idle"
        agent.lifestyle = ""
        agent.memory = GenerativeAgentMemory(embeddings=get_fake_embeddings())
        agent.scratch = ScratchMemory(curr_location=location)
        return agent
    
    def test_simulation_creation(self):
        from langchain_prototype.simulation import Simulation
        sim = Simulation(start_time=datetime(2024, 2, 13, 7, 0))
        
        agent = self._make_agent("Test")
        sim.add_agent(agent)
        
        self.assertEqual(len(sim.agents), 1)
        self.assertEqual(sim.step_count, 0)
    
    def test_world_state(self):
        sim = self._make_sim_with_agents()
        
        state = sim.get_world_state()
        self.assertEqual(len(state["agents"]), 2)
        self.assertIn("Agent1", state["agents"])
        self.assertIn("Agent2", state["agents"])
    
    def test_converse_agents_not_found(self):
        sim = self._make_sim_with_agents()
        
        with self.assertRaises(ValueError):
            sim.converse_agents("NonExistent1", "NonExistent2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
