"""
Unit tests for ABTestRouter.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
import hashlib

from src.rtickle_ai_moderation.services.ab_router import (
    ABTestRouter, 
    ModelType, 
    RoutingStrategy, 
    RoutingDecision,
    ABTestResult,
    ModerationRequest
)
from src.rtickle_ai_moderation.services.champion_model import (
    ChampionModelService, 
    ModerationResult, 
    ModerationDecision, 
    ContentType
)
from src.rtickle_ai_moderation.services.challenger_model import ChallengerModelService
from src.rtickle_ai_moderation.core.config import Settings


class TestABTestRouter:
    """Test cases for ABTestRouter."""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        settings = Mock(spec=Settings)
        settings.champion_weight = 90
        settings.challenger_weight = 10
        return settings

    @pytest.fixture
    def mock_champion_service(self):
        """Mock champion service."""
        service = Mock(spec=ChampionModelService)
        service.is_healthy.return_value = True
        service.get_available_providers.return_value = ["openai", "google"]
        service.moderate_content = AsyncMock()
        return service

    @pytest.fixture
    def mock_challenger_service(self):
        """Mock challenger service."""
        service = Mock(spec=ChallengerModelService)
        service.is_healthy.return_value = True
        service.moderate_content = AsyncMock()
        service.health_check = AsyncMock()
        return service

    @pytest.fixture
    def ab_router(self, mock_settings, mock_champion_service, mock_challenger_service):
        """Create ABTestRouter instance for testing."""
        return ABTestRouter(mock_champion_service, mock_challenger_service, mock_settings)

    def test_initialization(self, mock_settings, mock_champion_service, mock_challenger_service):
        """Test router initialization."""
        router = ABTestRouter(mock_champion_service, mock_challenger_service, mock_settings)
        
        assert router.settings == mock_settings
        assert router.champion_service == mock_champion_service
        assert router.challenger_service == mock_challenger_service
        assert router.champion_weight == 90
        assert router.challenger_weight == 10

    def test_initialization_invalid_weights(self, mock_champion_service, mock_challenger_service):
        """Test router initialization with invalid weights."""
        settings = Mock(spec=Settings)
        settings.champion_weight = 60
        settings.challenger_weight = 30  # Sum is not 100
        
        with pytest.raises(ValueError, match="Champion and challenger weights must sum to 100"):
            ABTestRouter(mock_champion_service, mock_challenger_service, settings)

    def test_generate_routing_key_with_user_id(self, ab_router):
        """Test routing key generation with user ID."""
        key = ab_router._generate_routing_key("user123", "community456")
        assert key == "user123"

    def test_generate_routing_key_without_user_id(self, ab_router):
        """Test routing key generation without user ID."""
        key = ab_router._generate_routing_key(None, "community456")
        assert key == "community456"

    def test_generate_routing_key_anonymous(self, ab_router):
        """Test routing key generation for anonymous user."""
        key = ab_router._generate_routing_key(None, None)
        assert key == "anonymous"

    def test_deterministic_routing_champion(self, ab_router):
        """Test deterministic routing to champion model."""
        # Use a routing key that will hash to a value < 90
        routing_key = "user_champion_test"
        hash_value = hashlib.md5(routing_key.encode()).hexdigest()
        hash_int = int(hash_value[:8], 16)
        routing_value = hash_int % 100
        
        # If it's not < 90, use a different key
        if routing_value >= 90:
            routing_key = "champion_user_test"
        
        model_type = ab_router._deterministic_routing(routing_key)
        assert model_type == ModelType.CHAMPION

    def test_deterministic_routing_challenger(self, ab_router):
        """Test deterministic routing to challenger model."""
        # Use a routing key that will hash to a value >= 90
        routing_key = "user_challenger_test"
        hash_value = hashlib.md5(routing_key.encode()).hexdigest()
        hash_int = int(hash_value[:8], 16)
        routing_value = hash_int % 100
        
        # If it's not >= 90, use a different key
        if routing_value < 90:
            routing_key = "challenger_user_test"
        
        model_type = ab_router._deterministic_routing(routing_key)
        assert model_type == ModelType.CHALLENGER

    def test_calculate_routing_confidence(self, ab_router):
        """Test routing confidence calculation."""
        confidence = ab_router._calculate_routing_confidence("test_key")
        assert confidence == 0.95

    def test_route_request_forced_champion(self, ab_router):
        """Test routing with forced champion model."""
        request = ModerationRequest(
            text="Test content",
            user_id="user123",
            force_model=ModelType.CHAMPION
        )
        
        decision = ab_router.route_request(request)
        
        assert decision.model_type == ModelType.CHAMPION
        assert decision.routing_strategy == RoutingStrategy.DETERMINISTIC
        assert decision.routing_key == "forced"
        assert decision.confidence == 1.0
        assert decision.metadata["forced"] is True

    def test_route_request_forced_challenger(self, ab_router):
        """Test routing with forced challenger model."""
        request = ModerationRequest(
            text="Test content",
            user_id="user123",
            force_model=ModelType.CHALLENGER
        )
        
        decision = ab_router.route_request(request)
        
        assert decision.model_type == ModelType.CHALLENGER
        assert decision.routing_strategy == RoutingStrategy.DETERMINISTIC
        assert decision.routing_key == "forced"
        assert decision.confidence == 1.0

    def test_route_request_deterministic(self, ab_router):
        """Test deterministic routing."""
        request = ModerationRequest(
            text="Test content",
            user_id="user123",
            community_id="community456"
        )
        
        decision = ab_router.route_request(request)
        
        assert decision.model_type in [ModelType.CHAMPION, ModelType.CHALLENGER]
        assert decision.routing_strategy == RoutingStrategy.DETERMINISTIC
        assert decision.routing_key == "user123"
        assert decision.confidence == 0.95
        assert decision.metadata["user_id"] == "user123"
        assert decision.metadata["community_id"] == "community456"

    @pytest.mark.asyncio
    async def test_moderate_content_champion_success(self, ab_router, mock_champion_service):
        """Test content moderation with champion model success."""
        # Mock champion service response
        mock_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.95,
            reasoning="Content is safe",
            categories=[],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        mock_champion_service.moderate_content.return_value = mock_result
        
        request = ModerationRequest(
            text="Safe content",
            user_id="user123",
            force_model=ModelType.CHAMPION
        )
        
        result = await ab_router.moderate_content(request)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.confidence == 0.95
        assert result.provider == "openai"
        assert result.metadata["routing_decision"] == ModelType.CHAMPION
        assert result.metadata["routing_strategy"] == RoutingStrategy.DETERMINISTIC
        assert result.metadata["routing_key"] == "forced"
        
        mock_champion_service.moderate_content.assert_called_once()

    @pytest.mark.asyncio
    async def test_moderate_content_challenger_success(self, ab_router, mock_challenger_service):
        """Test content moderation with challenger model success."""
        # Mock challenger service response
        mock_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.90,
            reasoning="Content is safe",
            categories=[],
            processing_time_ms=150,
            model_version="2.0.0",
            provider="sagemaker",
            metadata={}
        )
        mock_challenger_service.moderate_content.return_value = mock_result
        
        request = ModerationRequest(
            text="Safe content",
            user_id="user123",
            force_model=ModelType.CHALLENGER
        )
        
        result = await ab_router.moderate_content(request)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.confidence == 0.90
        assert result.provider == "sagemaker"
        assert result.metadata["routing_decision"] == ModelType.CHALLENGER
        
        mock_challenger_service.moderate_content.assert_called_once()

    @pytest.mark.asyncio
    async def test_moderate_content_failure(self, ab_router, mock_champion_service):
        """Test content moderation failure."""
        # Mock champion service failure
        mock_champion_service.moderate_content.side_effect = Exception("Service error")
        
        request = ModerationRequest(
            text="Test content",
            user_id="user123",
            force_model=ModelType.CHAMPION
        )
        
        result = await ab_router.moderate_content(request)
        
        assert result.decision == ModerationDecision.MANUAL_REVIEW
        assert result.confidence == 0.5
        assert result.provider == ModelType.CHAMPION
        assert "manual review required" in result.reasoning
        assert "error" in result.metadata

    @pytest.mark.asyncio
    async def test_run_ab_test_success(self, ab_router, mock_champion_service, mock_challenger_service):
        """Test A/B test execution success."""
        # Mock both services
        champion_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.95,
            reasoning="Champion says safe",
            categories=[],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        
        challenger_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.90,
            reasoning="Challenger says safe",
            categories=[],
            processing_time_ms=150,
            model_version="2.0.0",
            provider="sagemaker",
            metadata={}
        )
        
        mock_champion_service.moderate_content.return_value = champion_result
        mock_challenger_service.moderate_content.return_value = challenger_result
        
        request = ModerationRequest(
            text="Test content",
            user_id="user123"
        )
        
        result = await ab_router.run_ab_test(request)
        
        assert isinstance(result, ABTestResult)
        assert result.champion_result == champion_result
        assert result.challenger_result == challenger_result
        assert result.routing_decision.model_type in [ModelType.CHAMPION, ModelType.CHALLENGER]
        assert result.comparison_metrics["both_available"] is True
        assert result.comparison_metrics["decision_agreement"] is True
        assert result.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_run_ab_test_champion_failure(self, ab_router, mock_champion_service, mock_challenger_service):
        """Test A/B test with champion service failure."""
        # Mock champion failure and challenger success
        mock_champion_service.moderate_content.side_effect = Exception("Champion error")
        
        challenger_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.90,
            reasoning="Challenger says safe",
            categories=[],
            processing_time_ms=150,
            model_version="2.0.0",
            provider="sagemaker",
            metadata={}
        )
        mock_challenger_service.moderate_content.return_value = challenger_result
        
        request = ModerationRequest(
            text="Test content",
            user_id="user123"
        )
        
        result = await ab_router.run_ab_test(request)
        
        assert result.champion_result is None
        assert result.challenger_result == challenger_result
        assert result.comparison_metrics["champion_available"] is False
        assert result.comparison_metrics["challenger_available"] is True

    @pytest.mark.asyncio
    async def test_run_ab_test_both_failure(self, ab_router, mock_champion_service, mock_challenger_service):
        """Test A/B test with both services failing."""
        # Mock both services failing
        mock_champion_service.moderate_content.side_effect = Exception("Champion error")
        mock_challenger_service.moderate_content.side_effect = Exception("Challenger error")
        
        request = ModerationRequest(
            text="Test content",
            user_id="user123"
        )
        
        result = await ab_router.run_ab_test(request)
        
        assert result.champion_result is None
        assert result.challenger_result is None
        assert result.comparison_metrics["champion_available"] is False
        assert result.comparison_metrics["challenger_available"] is False
        assert "error" in result.comparison_metrics

    def test_calculate_comparison_metrics_both_available(self, ab_router):
        """Test comparison metrics calculation with both results available."""
        champion_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.95,
            reasoning="Champion",
            categories=["safe"],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        
        challenger_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.90,
            reasoning="Challenger",
            categories=["safe"],
            processing_time_ms=150,
            model_version="2.0.0",
            provider="sagemaker",
            metadata={}
        )
        
        metrics = ab_router._calculate_comparison_metrics(champion_result, challenger_result)
        
        assert metrics["champion_available"] is True
        assert metrics["challenger_available"] is True
        assert metrics["both_available"] is True
        assert metrics["decision_agreement"] is True
        assert metrics["confidence_difference"] == 0.05
        assert metrics["processing_time_difference"] == 50
        assert metrics["category_overlap"] == 1
        assert metrics["category_union"] == 1

    def test_calculate_comparison_metrics_disagreement(self, ab_router):
        """Test comparison metrics calculation with decision disagreement."""
        champion_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.95,
            reasoning="Champion",
            categories=["safe"],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        
        challenger_result = ModerationResult(
            decision=ModerationDecision.REJECTED,
            confidence=0.90,
            reasoning="Challenger",
            categories=["harmful"],
            processing_time_ms=150,
            model_version="2.0.0",
            provider="sagemaker",
            metadata={}
        )
        
        metrics = ab_router._calculate_comparison_metrics(champion_result, challenger_result)
        
        assert metrics["decision_agreement"] is False
        assert metrics["category_overlap"] == 0
        assert metrics["category_union"] == 2

    def test_calculate_comparison_metrics_champion_only(self, ab_router):
        """Test comparison metrics calculation with champion only."""
        champion_result = ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.95,
            reasoning="Champion",
            categories=["safe"],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        
        metrics = ab_router._calculate_comparison_metrics(champion_result, None)
        
        assert metrics["champion_available"] is True
        assert metrics["challenger_available"] is False
        assert metrics["both_available"] is False
        assert metrics["champion_decision"] == ModerationDecision.APPROVED
        assert metrics["champion_confidence"] == 0.95

    def test_calculate_comparison_metrics_challenger_only(self, ab_router):
        """Test comparison metrics calculation with challenger only."""
        challenger_result = ModerationResult(
            decision=ModerationDecision.REJECTED,
            confidence=0.90,
            reasoning="Challenger",
            categories=["harmful"],
            processing_time_ms=150,
            model_version="2.0.0",
            provider="sagemaker",
            metadata={}
        )
        
        metrics = ab_router._calculate_comparison_metrics(None, challenger_result)
        
        assert metrics["champion_available"] is False
        assert metrics["challenger_available"] is True
        assert metrics["both_available"] is False
        assert metrics["challenger_decision"] == ModerationDecision.REJECTED
        assert metrics["challenger_confidence"] == 0.90

    def test_get_routing_stats(self, ab_router):
        """Test getting routing statistics."""
        stats = ab_router.get_routing_stats()
        
        assert stats["champion_weight"] == 90
        assert stats["challenger_weight"] == 10
        assert stats["routing_strategy"] == RoutingStrategy.DETERMINISTIC
        assert stats["champion_healthy"] is True
        assert stats["challenger_healthy"] is True
        assert "openai" in stats["available_providers"]["champion"]
        assert "google" in stats["available_providers"]["champion"]
        assert "sagemaker" in stats["available_providers"]["challenger"]

    @pytest.mark.asyncio
    async def test_health_check_success(self, ab_router, mock_champion_service, mock_challenger_service):
        """Test health check success."""
        mock_challenger_service.health_check.return_value = {
            "service": "challenger_model",
            "healthy": True,
            "checks": {}
        }
        
        health = await ab_router.health_check()
        
        assert health["service"] == "ab_router"
        assert health["healthy"] is True
        assert health["checks"]["champion_service"]["healthy"] is True
        assert health["checks"]["challenger_service"]["healthy"] is True

    @pytest.mark.asyncio
    async def test_health_check_failure(self, ab_router, mock_champion_service, mock_challenger_service):
        """Test health check failure."""
        mock_champion_service.is_healthy.return_value = False
        mock_challenger_service.health_check.return_value = {
            "service": "challenger_model",
            "healthy": False,
            "checks": {}
        }
        
        health = await ab_router.health_check()
        
        assert health["service"] == "ab_router"
        assert health["healthy"] is False
        assert health["checks"]["champion_service"]["healthy"] is False
        assert health["checks"]["challenger_service"]["healthy"] is False
