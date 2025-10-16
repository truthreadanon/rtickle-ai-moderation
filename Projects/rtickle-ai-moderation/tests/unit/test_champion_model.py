"""
Unit tests for ChampionModelService.
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
import asyncio

from src.rtickle_ai_moderation.services.champion_model import (
    ChampionModelService, 
    ModerationDecision, 
    ContentType, 
    ModerationResult
)
from src.rtickle_ai_moderation.core.config import Settings


class TestChampionModelService:
    """Test cases for ChampionModelService."""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        settings = Mock(spec=Settings)
        settings.openai_api_key = "test-openai-key"
        settings.google_cloud_credentials_path = "/path/to/credentials.json"
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        return settings

    @pytest.fixture
    def champion_service(self, mock_settings):
        """Create ChampionModelService instance for testing."""
        with patch('src.rtickle_ai_moderation.services.champion_model.openai'), \
             patch('src.rtickle_ai_moderation.services.champion_model.language_v1'), \
             patch('src.rtickle_ai_moderation.services.champion_model.service_account'):
            service = ChampionModelService(mock_settings)
            return service

    def test_initialization(self, mock_settings):
        """Test service initialization."""
        with patch('src.rtickle_ai_moderation.services.champion_model.openai'), \
             patch('src.rtickle_ai_moderation.services.champion_model.language_v1'), \
             patch('src.rtickle_ai_moderation.services.champion_model.service_account'):
            service = ChampionModelService(mock_settings)
            assert service.settings == mock_settings
            assert service._openai_client is not None
            assert service._google_client is not None

    def test_initialization_without_credentials(self):
        """Test service initialization without credentials."""
        settings = Mock(spec=Settings)
        settings.openai_api_key = None
        settings.google_cloud_credentials_path = None
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        
        service = ChampionModelService(settings)
        assert service._openai_client is None
        assert service._google_client is None

    @pytest.mark.asyncio
    async def test_moderate_with_openai_approved(self, champion_service):
        """Test OpenAI moderation with approved content."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_result = Mock()
        mock_result.flagged = False
        mock_result.categories = Mock()
        mock_result.categories.__dict__ = {}
        mock_result.category_scores = Mock()
        mock_result.category_scores.__dict__ = {"hate": 0.1, "violence": 0.05}
        mock_response.results = [mock_result]
        
        champion_service._openai_client.Moderation.acreate = AsyncMock(return_value=mock_response)
        
        result = await champion_service._moderate_with_openai("This is safe content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.confidence > 0.9
        assert result.provider == "openai"
        assert result.model_version == "text-moderation-latest"

    @pytest.mark.asyncio
    async def test_moderate_with_openai_rejected(self, champion_service):
        """Test OpenAI moderation with rejected content."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_result = Mock()
        mock_result.flagged = True
        mock_result.categories = Mock()
        mock_result.categories.__dict__ = {"hate": True, "violence": False}
        mock_result.category_scores = Mock()
        mock_result.category_scores.__dict__ = {"hate": 0.9, "violence": 0.1}
        mock_response.results = [mock_result]
        
        champion_service._openai_client.Moderation.acreate = AsyncMock(return_value=mock_response)
        
        result = await champion_service._moderate_with_openai("Hateful content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.REJECTED
        assert result.confidence > 0.8
        assert result.categories == ["hate"]
        assert result.provider == "openai"

    @pytest.mark.asyncio
    async def test_moderate_with_google_approved(self, champion_service):
        """Test Google Cloud moderation with approved content."""
        # Mock Google Cloud responses
        mock_sentiment_response = Mock()
        mock_sentiment_response.document_sentiment.score = 0.5
        mock_sentiment_response.document_sentiment.magnitude = 0.3
        
        mock_entities_response = Mock()
        mock_entities_response.entities = []
        
        champion_service._google_client.analyze_sentiment = Mock(return_value=mock_sentiment_response)
        champion_service._google_client.analyze_entities = Mock(return_value=mock_entities_response)
        
        result = await champion_service._moderate_with_google("This is positive content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.confidence == 0.9
        assert result.provider == "google"

    @pytest.mark.asyncio
    async def test_moderate_with_google_rejected(self, champion_service):
        """Test Google Cloud moderation with rejected content."""
        # Mock Google Cloud responses
        mock_sentiment_response = Mock()
        mock_sentiment_response.document_sentiment.score = -0.9
        mock_sentiment_response.document_sentiment.magnitude = 0.8
        
        mock_entities_response = Mock()
        mock_entities_response.entities = []
        
        champion_service._google_client.analyze_sentiment = Mock(return_value=mock_sentiment_response)
        champion_service._google_client.analyze_entities = Mock(return_value=mock_entities_response)
        
        result = await champion_service._moderate_with_google("Very negative content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.REJECTED
        assert result.confidence == 0.9
        assert result.provider == "google"

    @pytest.mark.asyncio
    async def test_moderate_with_google_manual_review(self, champion_service):
        """Test Google Cloud moderation with manual review content."""
        # Mock Google Cloud responses
        mock_sentiment_response = Mock()
        mock_sentiment_response.document_sentiment.score = -0.6
        mock_sentiment_response.document_sentiment.magnitude = 0.9
        
        mock_entities_response = Mock()
        mock_entities_response.entities = []
        
        champion_service._google_client.analyze_sentiment = Mock(return_value=mock_sentiment_response)
        champion_service._google_client.analyze_entities = Mock(return_value=mock_entities_response)
        
        result = await champion_service._moderate_with_google("Moderately negative content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.MANUAL_REVIEW
        assert result.confidence == 0.7
        assert result.provider == "google"

    def test_check_harmful_entities(self, champion_service):
        """Test harmful entity detection."""
        # Mock entities
        mock_entity1 = Mock()
        mock_entity1.name = "violence"
        mock_entity1.type_.name = "concept"
        mock_entity1.salience = 0.8
        
        mock_entity2 = Mock()
        mock_entity2.name = "peaceful"
        mock_entity2.type_.name = "concept"
        mock_entity2.salience = 0.3
        
        entities = [mock_entity1, mock_entity2]
        
        harmful_entities = champion_service._check_harmful_entities(entities)
        
        assert len(harmful_entities) == 1
        assert "concept:violence" in harmful_entities

    def test_generate_reasoning_approved(self, champion_service):
        """Test reasoning generation for approved content."""
        reasoning = champion_service._generate_reasoning(
            ModerationDecision.APPROVED, [], {}
        )
        assert "safe and appropriate" in reasoning

    def test_generate_reasoning_rejected(self, champion_service):
        """Test reasoning generation for rejected content."""
        reasoning = champion_service._generate_reasoning(
            ModerationDecision.REJECTED, ["hate", "violence"], {"hate": 0.9, "violence": 0.8}
        )
        assert "flagged for" in reasoning
        assert "hate" in reasoning
        assert "violence" in reasoning

    def test_generate_reasoning_manual_review(self, champion_service):
        """Test reasoning generation for manual review content."""
        reasoning = champion_service._generate_reasoning(
            ModerationDecision.MANUAL_REVIEW, [], {}
        )
        assert "manual review" in reasoning

    @pytest.mark.asyncio
    async def test_moderate_content_openai_success(self, champion_service):
        """Test content moderation with OpenAI success."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_result = Mock()
        mock_result.flagged = False
        mock_result.categories = Mock()
        mock_result.categories.__dict__ = {}
        mock_result.category_scores = Mock()
        mock_result.category_scores.__dict__ = {"hate": 0.1}
        mock_response.results = [mock_result]
        
        champion_service._openai_client.Moderation.acreate = AsyncMock(return_value=mock_response)
        
        result = await champion_service.moderate_content("Safe content", ContentType.TEXT, "openai")
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.provider == "openai"

    @pytest.mark.asyncio
    async def test_moderate_content_openai_failure_google_fallback(self, champion_service):
        """Test content moderation with OpenAI failure and Google fallback."""
        # Mock OpenAI failure
        champion_service._openai_client.Moderation.acreate = AsyncMock(side_effect=Exception("OpenAI error"))
        
        # Mock Google Cloud responses
        mock_sentiment_response = Mock()
        mock_sentiment_response.document_sentiment.score = 0.5
        mock_sentiment_response.document_sentiment.magnitude = 0.3
        
        mock_entities_response = Mock()
        mock_entities_response.entities = []
        
        champion_service._google_client.analyze_sentiment = Mock(return_value=mock_sentiment_response)
        champion_service._google_client.analyze_entities = Mock(return_value=mock_entities_response)
        
        result = await champion_service.moderate_content("Safe content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.provider == "google"

    @pytest.mark.asyncio
    async def test_moderate_content_all_providers_fail(self, champion_service):
        """Test content moderation when all providers fail."""
        # Mock both providers failing
        champion_service._openai_client.Moderation.acreate = AsyncMock(side_effect=Exception("OpenAI error"))
        champion_service._google_client.analyze_sentiment = Mock(side_effect=Exception("Google error"))
        
        result = await champion_service.moderate_content("Any content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.MANUAL_REVIEW
        assert result.confidence == 0.5
        assert result.provider == "none"
        assert "manual review required" in result.reasoning

    def test_get_available_providers(self, champion_service):
        """Test getting available providers."""
        providers = champion_service.get_available_providers()
        assert "openai" in providers
        assert "google" in providers

    def test_get_available_providers_no_credentials(self):
        """Test getting available providers when no credentials are provided."""
        settings = Mock(spec=Settings)
        settings.openai_api_key = None
        settings.google_cloud_credentials_path = None
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        
        service = ChampionModelService(settings)
        providers = service.get_available_providers()
        assert len(providers) == 0

    def test_is_healthy(self, champion_service):
        """Test health check."""
        assert champion_service.is_healthy() is True

    def test_is_healthy_no_providers(self):
        """Test health check when no providers are available."""
        settings = Mock(spec=Settings)
        settings.openai_api_key = None
        settings.google_cloud_credentials_path = None
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        
        service = ChampionModelService(settings)
        assert service.is_healthy() is False
