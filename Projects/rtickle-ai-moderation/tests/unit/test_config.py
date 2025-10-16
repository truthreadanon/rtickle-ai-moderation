"""
Unit tests for configuration management.
"""

import os
import pytest
from unittest.mock import patch
from pydantic import ValidationError

from src.rtickle_ai_moderation.core.config import Settings, get_settings


class TestSettings:
    """Test cases for Settings configuration class."""

    def test_default_settings(self):
        """Test that default settings are loaded correctly."""
        settings = Settings()
        
        assert settings.app_name == "rtickle-ai-moderation"
        assert settings.app_version == "1.0.0"
        assert settings.debug is False
        assert settings.log_level == "INFO"
        assert settings.host == "0.0.0.0"
        assert settings.port == 8000

    def test_environment_override(self):
        """Test that environment variables override defaults."""
        with patch.dict(os.environ, {
            "APP_NAME": "test-app",
            "DEBUG": "true",
            "LOG_LEVEL": "DEBUG",
            "PORT": "9000"
        }):
            settings = Settings()
            
            assert settings.app_name == "test-app"
            assert settings.debug is True
            assert settings.log_level == "DEBUG"
            assert settings.port == 9000

    def test_secret_key_validation(self):
        """Test that secret key validation works correctly."""
        # Test with valid secret key
        with patch.dict(os.environ, {"SECRET_KEY": "valid-secret-key-for-testing-32-chars-long"}):
            settings = Settings()
            assert settings.secret_key == "valid-secret-key-for-testing-32-chars-long"

        # Test with invalid secret key (too short)
        with patch.dict(os.environ, {"SECRET_KEY": "short"}):
            with pytest.raises(ValidationError) as exc_info:
                Settings()
            assert "String should have at least 32 characters" in str(exc_info.value)

    def test_jwt_configuration(self):
        """Test JWT configuration validation."""
        with patch.dict(os.environ, {
            "JWT_ALGORITHM": "HS256",
            "JWT_EXPIRE_MINUTES": "60"
        }):
            settings = Settings()
            
            assert settings.jwt_algorithm == "HS256"
            assert settings.jwt_expire_minutes == 60

    def test_external_api_keys(self):
        """Test external API key configuration."""
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-openai-key",
            "GOOGLE_CLOUD_CREDENTIALS_PATH": "/path/to/credentials.json"
        }):
            settings = Settings()
            
            assert settings.openai_api_key == "test-openai-key"
            assert settings.google_cloud_credentials_path == "/path/to/credentials.json"

    def test_aws_configuration(self):
        """Test AWS configuration validation."""
        with patch.dict(os.environ, {
            "AWS_ACCESS_KEY_ID": "test-access-key",
            "AWS_SECRET_ACCESS_KEY": "test-secret-key",
            "AWS_REGION": "us-west-2",
            "SAGEMAKER_ENDPOINT_NAME": "test-endpoint"
        }):
            settings = Settings()
            
            assert settings.aws_access_key_id == "test-access-key"
            assert settings.aws_secret_access_key == "test-secret-key"
            assert settings.aws_region == "us-west-2"
            assert settings.sagemaker_endpoint_name == "test-endpoint"

    def test_redis_configuration(self):
        """Test Redis configuration."""
        with patch.dict(os.environ, {
            "REDIS_URL": "redis://localhost:6379/1",
            "REDIS_PASSWORD": "test-password",
            "REDIS_DB": "2"
        }):
            settings = Settings()
            
            assert settings.redis_url == "redis://localhost:6379/1"
            assert settings.redis_password == "test-password"
            assert settings.redis_db == 2

    def test_circuit_breaker_configuration(self):
        """Test circuit breaker configuration."""
        with patch.dict(os.environ, {
            "CIRCUIT_BREAKER_FAILURE_THRESHOLD": "10",
            "CIRCUIT_BREAKER_RECOVERY_TIMEOUT": "120"
        }):
            settings = Settings()
            
            assert settings.circuit_breaker_failure_threshold == 10
            assert settings.circuit_breaker_recovery_timeout == 120

    def test_retry_configuration(self):
        """Test retry configuration."""
        with patch.dict(os.environ, {
            "RETRY_MAX_ATTEMPTS": "5",
            "RETRY_WAIT_MULTIPLIER": "2",
            "RETRY_WAIT_MAX": "30"
        }):
            settings = Settings()
            
            assert settings.retry_max_attempts == 5
            assert settings.retry_wait_multiplier == 2
            assert settings.retry_wait_max == 30

    def test_rate_limiting_configuration(self):
        """Test rate limiting configuration."""
        with patch.dict(os.environ, {
            "RATE_LIMIT_REQUESTS_PER_MINUTE": "2000",
            "RATE_LIMIT_BURST": "200"
        }):
            settings = Settings()
            
            assert settings.rate_limit_requests_per_minute == 2000
            assert settings.rate_limit_burst == 200

    def test_pii_detection_configuration(self):
        """Test PII detection configuration."""
        with patch.dict(os.environ, {
            "PII_DETECTION_ENABLED": "false",
            "PII_REDACTION_STRATEGY": "mask"
        }):
            settings = Settings()
            
            assert settings.pii_detection_enabled is False
            assert settings.pii_redaction_strategy == "mask"

    def test_model_configuration(self):
        """Test model configuration."""
        with patch.dict(os.environ, {
            "CHAMPION_WEIGHT": "80",
            "CHALLENGER_WEIGHT": "20",
            "DEFAULT_CONFIDENCE_THRESHOLD": "0.85"
        }):
            settings = Settings()
            
            assert settings.champion_weight == 80
            assert settings.challenger_weight == 20
            assert settings.default_confidence_threshold == 0.85

    def test_monitoring_configuration(self):
        """Test monitoring configuration."""
        with patch.dict(os.environ, {
            "PROMETHEUS_ENABLED": "false",
            "METRICS_PATH": "/custom-metrics",
            "HEALTH_CHECK_PATH": "/custom-health"
        }):
            settings = Settings()
            
            assert settings.prometheus_enabled is False
            assert settings.metrics_path == "/custom-metrics"
            assert settings.health_check_path == "/custom-health"

    def test_cors_configuration(self):
        """Test CORS configuration."""
        with patch.dict(os.environ, {
            "CORS_ORIGINS": '["http://localhost:3000", "https://example.com"]',
            "CORS_METHODS": '["GET", "POST"]',
            "CORS_HEADERS": '["Content-Type"]'
        }):
            settings = Settings()
            
            assert settings.cors_origins == ["http://localhost:3000", "https://example.com"]
            assert settings.cors_methods == ["GET", "POST"]
            assert settings.cors_headers == ["Content-Type"]

    def test_feature_flags_configuration(self):
        """Test feature flags configuration."""
        with patch.dict(os.environ, {
            "FEATURE_PII_DETECTION": "false",
            "FEATURE_MODEL_EXPLAINABILITY": "false",
            "FEATURE_SHADOW_MODE": "true",
            "FEATURE_AB_TESTING": "false"
        }):
            settings = Settings()
            
            assert settings.feature_pii_detection is False
            assert settings.feature_model_explainability is False
            assert settings.feature_shadow_mode is True
            assert settings.feature_ab_testing is False

    def test_weights_sum_validation(self):
        """Test that champion and challenger weights sum to 100."""
        # Test valid weights
        with patch.dict(os.environ, {
            "CHAMPION_WEIGHT": "70",
            "CHALLENGER_WEIGHT": "30"
        }):
            settings = Settings()
            assert settings.champion_weight + settings.challenger_weight == 100

        # Test invalid weights (don't sum to 100)
        with patch.dict(os.environ, {
            "CHAMPION_WEIGHT": "70",
            "CHALLENGER_WEIGHT": "40"
        }):
            with pytest.raises(ValidationError) as exc_info:
                Settings()
            assert "Champion and challenger weights must sum to 100" in str(exc_info.value)

    def test_confidence_threshold_range(self):
        """Test confidence threshold is within valid range."""
        # Test valid threshold
        with patch.dict(os.environ, {"DEFAULT_CONFIDENCE_THRESHOLD": "0.75"}):
            settings = Settings()
            assert settings.default_confidence_threshold == 0.75

        # Test invalid threshold (too low)
        with patch.dict(os.environ, {"DEFAULT_CONFIDENCE_THRESHOLD": "0.3"}):
            with pytest.raises(ValidationError) as exc_info:
                Settings()
            assert "Confidence threshold must be between 0.5 and 0.95" in str(exc_info.value)

        # Test invalid threshold (too high)
        with patch.dict(os.environ, {"DEFAULT_CONFIDENCE_THRESHOLD": "0.99"}):
            with pytest.raises(ValidationError) as exc_info:
                Settings()
            assert "Confidence threshold must be between 0.5 and 0.95" in str(exc_info.value)


class TestGetSettings:
    """Test cases for get_settings function."""

    def test_get_settings_singleton(self):
        """Test that get_settings returns a singleton instance."""
        settings1 = get_settings()
        settings2 = get_settings()
        
        assert settings1 is settings2

    def test_get_settings_caching(self):
        """Test that settings are cached after first call."""
        with patch.dict(os.environ, {"APP_NAME": "cached-app"}):
            settings1 = get_settings()
            assert settings1.app_name == "cached-app"
            
            # Change environment variable
            with patch.dict(os.environ, {"APP_NAME": "new-app"}):
                settings2 = get_settings()
                # Should still be cached value
                assert settings2.app_name == "cached-app"
