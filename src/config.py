from dataclasses import dataclass
import os


@dataclass
class AppConfig:
    app_name: str
    app_env: str
    app_port: int
    app_username: str
    app_password: str
    openai_api_key: str
    openai_model: str
    openai_base_url: str
    llm_temperature: float
    max_context_chars: int
    knowledge_dir: str
    upload_dir: str
    index_path: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    require_grounded_answers: bool

    @classmethod
    def from_env(cls):
        def as_bool(name: str, default: str = "false") -> bool:
            return os.getenv(name, default).lower() in {"1", "true", "yes", "y"}

        return cls(
            app_name=os.getenv("APP_NAME", "clinical-cdisc-ai-agent"),
            app_env=os.getenv("APP_ENV", "development"),
            app_port=int(os.getenv("APP_PORT", "8501")),
            app_username=os.getenv("APP_USERNAME", "admin"),
            app_password=os.getenv("APP_PASSWORD", "change_me_now"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1"),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "18000")),
            knowledge_dir=os.getenv("KNOWLEDGE_DIR", "./data/knowledge"),
            upload_dir=os.getenv("UPLOAD_DIR", "./data/uploads"),
            index_path=os.getenv("INDEX_PATH", "./data/knowledge/index.pkl"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            top_k=int(os.getenv("TOP_K", "5")),
            require_grounded_answers=as_bool("REQUIRE_GROUNDED_ANSWERS", "true"),
        )
