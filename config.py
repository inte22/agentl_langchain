"""
config.py
=========
LangChain 프로토타입의 설정 모듈.
기존 프로젝트의 utils.py에서 API 키를 가져오고,
LangChain LLM 및 Embedding 인스턴스를 생성합니다.
"""
import os
import sys

# ── 기존 프로젝트의 API 키 재사용 ──────────────────────────────────────────
# backend_server/utils.py 에 정의된 openai_api_key를 가져옵니다.
_backend_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "backend_server")
)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

try:
    from utils import openai_api_key
except ImportError:
    openai_api_key = os.getenv("OPENAI_API_KEY", "")

# ── 모델 설정 ──────────────────────────────────────────────────────────────
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1500"))

# ── LangChain 인스턴스 팩토리 ──────────────────────────────────────────────
def get_llm():
    """ChatOpenAI LLM 인스턴스를 생성하여 반환합니다."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        api_key=openai_api_key,
    )


def get_embeddings():
    """OpenAIEmbeddings 인스턴스를 생성하여 반환합니다."""
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
