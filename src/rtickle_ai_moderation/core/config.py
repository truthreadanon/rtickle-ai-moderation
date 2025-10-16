"""
Configuration management for the AI moderation service.

This module provides centralized configuration management using Pydantic settings
with environment variable support and validation.
"""

import json
from functools import lru_cache
from typing import List, Optional

from pydantic import Field, validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # Application Configuration
    app_name: str = Field(default="rtickle-ai-moderation", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int = Field(default=8000, description="Port to bind to")

    # Security
    secret_key: str = Field(default="default-secret-key-for-development-only-32-chars", min_length=32, description="Secret key for JWT signing")
    jwt_algorithm: str = Field(default="HS256", description="JWT algorithm")
    jwt_expire_minutes: int = Field(default=30, description="JWT expiration time in minutes")

    # External API Keys
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key")
    google_cloud_credentials_path: Optional[str] = Field(
        default=None, description="Path to Google Cloud credentials JSON file"
    )
    azure_content_moderator_key: Optional[str] = Field(
        default=None, description="Azure Content Moderator API key"
    )
    azure_content_moderator_endpoint: Optional[str] = Field(
        default=None, description="Azure Content Moderator endpoint URL"
    )

    # AWS Configuration
    aws_access_key_id: Optional[str] = Field(default=None, description="AWS access key ID")
    aws_secret_access_key: Optional[str] = Field(default=None, description="AWS secret access key")
    aws_region: str = Field(default="us-east-1", description="AWS region")
    sagemaker_endpoint_name: Optional[str] = Field(
        default=None, description="SageMaker endpoint name"
    )

    # Redis Configuration
    redis_url: str = Field(default="redis://localhost:6379/0", description="Redis connection URL")
    redis_password: Optional[str] = Field(default=None, description="Redis password")
    redis_db: int = Field(default=0, description="Redis database number")

    # Circuit Breaker Configuration
    circuit_breaker_failure_threshold: int = Field(
        default=5, description="Circuit breaker failure threshold"
    )
    circuit_breaker_recovery_timeout: int = Field(
        default=60, description="Circuit breaker recovery timeout in seconds"
    )
    circuit_breaker_expected_exception: str = Field(
        default="httpx.HTTPError", description="Expected exception type for circuit breaker"
    )

    # Retry Configuration
    retry_max_attempts: int = Field(default=3, description="Maximum retry attempts")
    retry_wait_multiplier: float = Field(default=1.0, description="Retry wait multiplier")
    retry_wait_max: int = Field(default=10, description="Maximum retry wait time in seconds")

    # Rate Limiting
    rate_limit_requests_per_minute: int = Field(
        default=1000, description="Rate limit requests per minute"
    )
    rate_limit_burst: int = Field(default=100, description="Rate limit burst capacity")

    # PII Detection
    pii_detection_enabled: bool = Field(default=True, description="Enable PII detection")
    pii_redaction_strategy: str = Field(
        default="hash", description="PII redaction strategy (hash, mask, remove)"
    )

    # Model Configuration
    champion_weight: int = Field(default=90, description="Champion model traffic weight")
    challenger_weight: int = Field(default=10, description="Challenger model traffic weight")
    default_confidence_threshold: float = Field(
        default=0.8, description="Default confidence threshold for moderation decisions"
    )

    # Monitoring
    prometheus_enabled: bool = Field(default=True, description="Enable Prometheus metrics")
    metrics_path: str = Field(default="/metrics", description="Prometheus metrics endpoint path")
    health_check_path: str = Field(default="/health", description="Health check endpoint path")

    # CORS Configuration
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "https://rtickle.com"],
        description="Allowed CORS origins"
    )
    cors_methods: List[str] = Field(
        default=["GET", "POST", "PUT", "DELETE"], description="Allowed CORS methods"
    )
    cors_headers: List[str] = Field(default=["*"], description="Allowed CORS headers")

    # Database (if needed for caching)
    database_url: Optional[str] = Field(
        default=None, description="Database connection URL"
    )

    # Feature Flags
    feature_pii_detection: bool = Field(default=True, description="Enable PII detection feature")
    feature_model_explainability: bool = Field(
        default=True, description="Enable model explainability feature"
    )
    feature_shadow_mode: bool = Field(default=False, description="Enable shadow mode feature")
    feature_ab_testing: bool = Field(default=True, description="Enable A/B testing feature")

    class Config:
        """Pydantic configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    @validator("cors_origins", "cors_methods", "cors_headers", pre=True)
    def parse_json_lists(cls, v):
        """Parse JSON strings to lists for CORS configuration."""
        if isinstance(v, str):
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                # If JSON parsing fails, treat as comma-separated string
                return [item.strip() for item in v.split(",")]
        return v

    @validator("champion_weight", "challenger_weight")
    def validate_weights_sum(cls, v, values):
        """Validate that champion and challenger weights sum to 100."""
        if "champion_weight" in values and "challenger_weight" in values:
            if values["champion_weight"] + values["challenger_weight"] != 100:
                raise ValueError("Champion and challenger weights must sum to 100")
        return v

    @validator("default_confidence_threshold")
    def validate_confidence_threshold(cls, v):
        """Validate confidence threshold is within valid range."""
        if not 0.5 <= v <= 0.95:
            raise ValueError("Confidence threshold must be between 0.5 and 0.95")
        return v

    @validator("pii_redaction_strategy")
    def validate_pii_redaction_strategy(cls, v):
        """Validate PII redaction strategy is valid."""
        valid_strategies = ["hash", "mask", "remove"]
        if v not in valid_strategies:
            raise ValueError(f"PII redaction strategy must be one of: {valid_strategies}")
        return v

    @validator("log_level")
    def validate_log_level(cls, v):
        """Validate log level is valid."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of: {valid_levels}")
        return v.upper()

    @validator("jwt_algorithm")
    def validate_jwt_algorithm(cls, v):
        """Validate JWT algorithm is supported."""
        valid_algorithms = ["HS256", "HS384", "HS512", "RS256", "RS384", "RS512"]
        if v not in valid_algorithms:
            raise ValueError(f"JWT algorithm must be one of: {valid_algorithms}")
        return v

    @validator("aws_region")
    def validate_aws_region(cls, v):
        """Validate AWS region format."""
        if not v or len(v) < 3:
            raise ValueError("AWS region must be at least 3 characters long")
        return v

    @validator("port")
    def validate_port(cls, v):
        """Validate port number is within valid range."""
        if not 1 <= v <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        return v

    @validator("redis_db")
    def validate_redis_db(cls, v):
        """Validate Redis database number is non-negative."""
        if v < 0:
            raise ValueError("Redis database number must be non-negative")
        return v

    @validator("circuit_breaker_failure_threshold")
    def validate_circuit_breaker_threshold(cls, v):
        """Validate circuit breaker failure threshold is positive."""
        if v <= 0:
            raise ValueError("Circuit breaker failure threshold must be positive")
        return v

    @validator("retry_max_attempts")
    def validate_retry_attempts(cls, v):
        """Validate retry attempts is positive."""
        if v <= 0:
            raise ValueError("Retry max attempts must be positive")
        return v

    @validator("rate_limit_requests_per_minute")
    def validate_rate_limit(cls, v):
        """Validate rate limit is positive."""
        if v <= 0:
            raise ValueError("Rate limit requests per minute must be positive")
        return v

    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.debug

    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return not self.debug

    @property
    def database_url_safe(self) -> Optional[str]:
        """Get database URL with credentials redacted for logging."""
        if not self.database_url:
            return None
        
        # Simple redaction - replace password with ***
        import re
        return re.sub(r":([^:@]+)@", ":***@", self.database_url)

    @property
    def redis_url_safe(self) -> str:
        """Get Redis URL with credentials redacted for logging."""
        if self.redis_password:
            return self.redis_url.replace(f":{self.redis_password}@", ":***@")
        return self.redis_url


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached application settings.
    
    This function uses LRU cache to ensure settings are loaded only once
    and cached for subsequent calls, improving performance.
    
    Returns:
        Settings: Application settings instance
    """
    return Settings()
