"""
langchain_prototype
===================
LangChain 기반 Generative Agents 프로토타입 패키지.

기존 프로젝트의 전체 구조를 LangChain으로 재구현합니다:
  - config.py     : API 설정 및 LLM/Embedding 팩토리
  - memory.py     : 장기 기억 (FAISS) + 단기 기억 (Scratch)
  - cognitive.py  : 5가지 인지 모듈 (perceive, retrieve, plan, execute, reflect)
  - reasoning.py  : 상세 추론 모듈 (일정 생성, 태스크 분해, 위치 결정, 반응 결정 등)
  - agent.py      : GenerativeAgent 클래스 (Persona 대응)
  - simulation.py : TextWorld + Simulation 러너 (ReverieServer 대응)
  - demo.py       : 대화형 CLI 데모
"""

__version__ = "0.2.0"
