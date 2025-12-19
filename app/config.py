"""
FOS Transcription API - Application Configuration
Production-grade settings management with validation
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path
from functools import lru_cache
from typing import Literal


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # -------------------------------------------------------------------------
    # HuggingFace Configuration
    # -------------------------------------------------------------------------
    hf_token: str = Field(
        default="",
        description="HuggingFace token for PyAnnote models"
    )
    
    # -------------------------------------------------------------------------
    # Whisper Configuration
    # -------------------------------------------------------------------------
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v2", "large-v3"] = Field(
        default="large-v3",
        description="Whisper model size"
    )
    device: Literal["cuda", "cpu"] = Field(
        default="cuda",
        description="Compute device"
    )
    compute_type: Literal["float16", "float32", "int8"] = Field(
        default="float16",
        description="Compute precision"
    )
    
    # -------------------------------------------------------------------------
    # Ollama Configuration
    # -------------------------------------------------------------------------
    ollama_model: str = Field(
        default="qwen2.5:14b",
        description="Ollama model for extraction"
    )
    ollama_host: str = Field(
        default="http://localhost:11434",
        description="Ollama API host"
    )
    
    # -------------------------------------------------------------------------
    # API Configuration
    # -------------------------------------------------------------------------
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    debug: bool = Field(default=False)
    
    # -------------------------------------------------------------------------
    # Storage Paths
    # -------------------------------------------------------------------------
    upload_dir: Path = Field(default=Path("./uploads"))
    output_dir: Path = Field(default=Path("./outputs"))
    model_cache_dir: Path = Field(default=Path("./models"))
    
    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------
    database_url: str = Field(
        default="sqlite+aiosqlite:///./fos_transcription.db"
    )
    
    # -------------------------------------------------------------------------
    # Redis
    # -------------------------------------------------------------------------
    redis_url: str = Field(default="redis://localhost:6379/0")
    
    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
