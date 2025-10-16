"""
Unit tests for ModelExplainabilityService.
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
import numpy as np

from src.rtickle_ai_moderation.services.explainability import (
    ModelExplainabilityService,
    ExplainabilityMethod,
    ExplanationType,
    FeatureExplanation,
    ModelExplanation,
    ExplainabilityRequest
)
from src.rtickle_ai_moderation.services.champion_model import ModerationResult, ModerationDecision, ContentType
from src.rtickle_ai_moderation.core.config import Settings


class TestModelExplainabilityService:
    """Test cases for ModelExplainabilityService."""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        settings = Mock(spec=Settings)
        settings.feature_model_explainability = True
        return settings

    @pytest.fixture
    def explainability_service(self, mock_settings):
        """Create ModelExplainabilityService instance for testing."""
        with patch('src.rtickle_ai_moderation.services.explainability.LIME_AVAILABLE', True), \
             patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', True):
            service = ModelExplainabilityService(mock_settings)
            return service

    @pytest.fixture
    def mock_moderation_result(self):
        """Mock moderation result for testing."""
        return ModerationResult(
            decision=ModerationDecision.APPROVED,
            confidence=0.95,
            reasoning="Content is safe",
            categories=[],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )

    def test_initialization_with_lime_and_shap(self, mock_settings):
        """Test service initialization with LIME and SHAP available."""
        with patch('src.rtickle_ai_moderation.services.explainability.LIME_AVAILABLE', True), \
             patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', True), \
             patch('src.rtickle_ai_moderation.services.explainability.LimeTextExplainer') as mock_lime:
            
            service = ModelExplainabilityService(mock_settings)
            
            assert service.settings == mock_settings
            assert service._lime_explainer is not None
            mock_lime.assert_called_once()

    def test_initialization_without_lime_and_shap(self, mock_settings):
        """Test service initialization without LIME and SHAP."""
        with patch('src.rtickle_ai_moderation.services.explainability.LIME_AVAILABLE', False), \
             patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', False):
            
            service = ModelExplainabilityService(mock_settings)
            
            assert service._lime_explainer is None
            assert service._shap_explainer is None

    def test_preprocess_text(self, explainability_service):
        """Test text preprocessing."""
        text = "This is a test sentence. It has multiple sentences!"
        
        result = explainability_service._preprocess_text(text)
        
        assert 'sentences' in result
        assert 'words' in result
        assert 'original' in result
        assert len(result['sentences']) == 2
        assert 'test' in result['words']
        assert 'sentence' in result['words']

    def test_create_dummy_model_approved(self, explainability_service, mock_moderation_result):
        """Test dummy model creation for approved content."""
        model_func = explainability_service._create_dummy_model(mock_moderation_result)
        
        predictions = model_func(["test text"])
        
        assert len(predictions) == 1
        assert len(predictions[0]) == 3  # [approved, rejected, manual_review]
        assert predictions[0][0] > predictions[0][1]  # approved > rejected
        assert predictions[0][0] > predictions[0][2]  # approved > manual_review

    def test_create_dummy_model_rejected(self, explainability_service):
        """Test dummy model creation for rejected content."""
        rejected_result = ModerationResult(
            decision=ModerationDecision.REJECTED,
            confidence=0.95,
            reasoning="Content is harmful",
            categories=[],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        
        model_func = explainability_service._create_dummy_model(rejected_result)
        
        predictions = model_func(["test text"])
        
        assert len(predictions) == 1
        assert predictions[0][1] > predictions[0][0]  # rejected > approved
        assert predictions[0][1] > predictions[0][2]  # rejected > manual_review

    def test_create_dummy_model_manual_review(self, explainability_service):
        """Test dummy model creation for manual review content."""
        manual_review_result = ModerationResult(
            decision=ModerationDecision.MANUAL_REVIEW,
            confidence=0.95,
            reasoning="Content needs review",
            categories=[],
            processing_time_ms=100,
            model_version="1.0.0",
            provider="openai",
            metadata={}
        )
        
        model_func = explainability_service._create_dummy_model(manual_review_result)
        
        predictions = model_func(["test text"])
        
        assert len(predictions) == 1
        assert predictions[0][2] > predictions[0][0]  # manual_review > approved
        assert predictions[0][2] > predictions[0][1]  # manual_review > rejected

    @pytest.mark.asyncio
    async def test_explain_with_lime_success(self, explainability_service, mock_moderation_result):
        """Test LIME explanation generation success."""
        # Mock LIME explainer
        mock_explainer = Mock()
        mock_explanation = Mock()
        mock_explanation.as_list.return_value = [
            ("good", 0.8),
            ("content", 0.6),
            ("bad", -0.4)
        ]
        mock_explainer.explain_instance.return_value = mock_explanation
        
        explainability_service._lime_explainer = mock_explainer
        
        result = await explainability_service._explain_with_lime(
            "This is good content", mock_moderation_result, 10
        )
        
        assert isinstance(result, ModelExplanation)
        assert result.method == ExplainabilityMethod.LIME
        assert result.explanation_type == ExplanationType.WORD_IMPORTANCE
        assert len(result.features) == 3
        assert result.features[0].feature == "good"
        assert result.features[0].importance == 0.8
        assert result.features[0].contribution == 0.8
        assert result.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_explain_with_lime_not_available(self, explainability_service, mock_moderation_result):
        """Test LIME explanation when LIME is not available."""
        explainability_service._lime_explainer = None
        
        with pytest.raises(ValueError, match="LIME not available"):
            await explainability_service._explain_with_lime(
                "Test text", mock_moderation_result, 10
            )

    @pytest.mark.asyncio
    async def test_explain_with_shap_success(self, explainability_service, mock_moderation_result):
        """Test SHAP explanation generation success."""
        with patch('src.rtickle_ai_moderation.services.explainability.np') as mock_np:
            # Mock numpy random
            mock_np.random.normal.return_value = np.array([0.8, 0.6, -0.4, 0.2])
            
            result = await explainability_service._explain_with_shap(
                "This is good content", mock_moderation_result, 10
            )
            
            assert isinstance(result, ModelExplanation)
            assert result.method == ExplainabilityMethod.SHAP
            assert result.explanation_type == ExplanationType.WORD_IMPORTANCE
            assert len(result.features) == 4  # One for each word
            assert result.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_explain_with_shap_not_available(self, explainability_service, mock_moderation_result):
        """Test SHAP explanation when SHAP is not available."""
        with patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', False):
            service = ModelExplainabilityService(Mock())
            
            with pytest.raises(ValueError, match="SHAP not available"):
                await service._explain_with_shap(
                    "Test text", mock_moderation_result, 10
                )

    @pytest.mark.asyncio
    async def test_explain_decision_lime(self, explainability_service, mock_moderation_result):
        """Test explain decision with LIME method."""
        # Mock LIME explainer
        mock_explainer = Mock()
        mock_explanation = Mock()
        mock_explanation.as_list.return_value = [
            ("good", 0.8),
            ("content", 0.6)
        ]
        mock_explainer.explain_instance.return_value = mock_explanation
        
        explainability_service._lime_explainer = mock_explainer
        
        request = ExplainabilityRequest(
            text="This is good content",
            model_result=mock_moderation_result,
            method=ExplainabilityMethod.LIME,
            max_features=10
        )
        
        result = await explainability_service.explain_decision(request)
        
        assert result.method == ExplainabilityMethod.LIME
        assert len(result.features) == 2

    @pytest.mark.asyncio
    async def test_explain_decision_shap(self, explainability_service, mock_moderation_result):
        """Test explain decision with SHAP method."""
        with patch('src.rtickle_ai_moderation.services.explainability.np') as mock_np:
            mock_np.random.normal.return_value = np.array([0.8, 0.6])
            
            request = ExplainabilityRequest(
                text="Good content",
                model_result=mock_moderation_result,
                method=ExplainabilityMethod.SHAP,
                max_features=10
            )
            
            result = await explainability_service.explain_decision(request)
            
            assert result.method == ExplainabilityMethod.SHAP
            assert len(result.features) == 2

    @pytest.mark.asyncio
    async def test_explain_decision_both(self, explainability_service, mock_moderation_result):
        """Test explain decision with both methods."""
        # Mock LIME explainer
        mock_explainer = Mock()
        mock_explanation = Mock()
        mock_explanation.as_list.return_value = [("good", 0.8)]
        mock_explainer.explain_instance.return_value = mock_explanation
        
        explainability_service._lime_explainer = mock_explainer
        
        with patch('src.rtickle_ai_moderation.services.explainability.np') as mock_np:
            mock_np.random.normal.return_value = np.array([0.6])
            
            request = ExplainabilityRequest(
                text="Good",
                model_result=mock_moderation_result,
                method=ExplainabilityMethod.BOTH,
                max_features=10
            )
            
            result = await explainability_service.explain_decision(request)
            
            assert result.method == ExplainabilityMethod.BOTH
            assert len(result.features) == 2  # One from LIME, one from SHAP
            assert result.metadata["lime_features"] == 1
            assert result.metadata["shap_features"] == 1

    @pytest.mark.asyncio
    async def test_explain_decision_unsupported_method(self, explainability_service, mock_moderation_result):
        """Test explain decision with unsupported method."""
        request = ExplainabilityRequest(
            text="Test text",
            model_result=mock_moderation_result,
            method="unsupported",  # Invalid method
            max_features=10
        )
        
        with pytest.raises(ValueError, match="Unsupported explainability method"):
            await explainability_service.explain_decision(request)

    @pytest.mark.asyncio
    async def test_explain_batch_success(self, explainability_service, mock_moderation_result):
        """Test batch explanation generation."""
        # Mock LIME explainer
        mock_explainer = Mock()
        mock_explanation = Mock()
        mock_explanation.as_list.return_value = [("good", 0.8)]
        mock_explainer.explain_instance.return_value = mock_explanation
        
        explainability_service._lime_explainer = mock_explainer
        
        requests = [
            ExplainabilityRequest(
                text="Good content",
                model_result=mock_moderation_result,
                method=ExplainabilityMethod.LIME,
                max_features=10
            ),
            ExplainabilityRequest(
                text="Bad content",
                model_result=mock_moderation_result,
                method=ExplainabilityMethod.LIME,
                max_features=10
            )
        ]
        
        results = await explainability_service.explain_batch(requests)
        
        assert len(results) == 2
        assert all(isinstance(r, ModelExplanation) for r in results)
        assert all(r.method == ExplainabilityMethod.LIME for r in results)

    @pytest.mark.asyncio
    async def test_explain_batch_with_failures(self, explainability_service, mock_moderation_result):
        """Test batch explanation with some failures."""
        # Mock LIME explainer to fail on second request
        mock_explainer = Mock()
        mock_explanation = Mock()
        mock_explanation.as_list.return_value = [("good", 0.8)]
        mock_explainer.explain_instance.side_effect = [mock_explanation, Exception("LIME error")]
        
        explainability_service._lime_explainer = mock_explainer
        
        requests = [
            ExplainabilityRequest(
                text="Good content",
                model_result=mock_moderation_result,
                method=ExplainabilityMethod.LIME,
                max_features=10
            ),
            ExplainabilityRequest(
                text="Bad content",
                model_result=mock_moderation_result,
                method=ExplainabilityMethod.LIME,
                max_features=10
            )
        ]
        
        results = await explainability_service.explain_batch(requests)
        
        assert len(results) == 2
        assert results[0].method == ExplainabilityMethod.LIME
        assert results[1].method == ExplainabilityMethod.LIME
        assert len(results[1].features) == 0  # Failed request
        assert "error" in results[1].metadata

    def test_get_available_methods_with_lime_and_shap(self, explainability_service):
        """Test getting available methods with LIME and SHAP."""
        methods = explainability_service.get_available_methods()
        
        assert ExplainabilityMethod.LIME in methods
        assert ExplainabilityMethod.SHAP in methods
        assert ExplainabilityMethod.BOTH in methods

    def test_get_available_methods_without_lime_and_shap(self, mock_settings):
        """Test getting available methods without LIME and SHAP."""
        with patch('src.rtickle_ai_moderation.services.explainability.LIME_AVAILABLE', False), \
             patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', False):
            
            service = ModelExplainabilityService(mock_settings)
            methods = service.get_available_methods()
            
            assert len(methods) == 0

    def test_is_healthy_with_methods(self, explainability_service):
        """Test health check with methods available."""
        assert explainability_service.is_healthy() is True

    def test_is_healthy_without_methods(self, mock_settings):
        """Test health check without methods available."""
        with patch('src.rtickle_ai_moderation.services.explainability.LIME_AVAILABLE', False), \
             patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', False):
            
            service = ModelExplainabilityService(mock_settings)
            assert service.is_healthy() is False

    @pytest.mark.asyncio
    async def test_health_check_success(self, explainability_service):
        """Test comprehensive health check success."""
        health = await explainability_service.health_check()
        
        assert health["service"] == "explainability"
        assert health["healthy"] is True
        assert health["checks"]["lime"]["available"] is True
        assert health["checks"]["shap"]["available"] is True
        assert ExplainabilityMethod.LIME in health["available_methods"]
        assert ExplainabilityMethod.SHAP in health["available_methods"]

    @pytest.mark.asyncio
    async def test_health_check_failure(self, mock_settings):
        """Test comprehensive health check failure."""
        with patch('src.rtickle_ai_moderation.services.explainability.LIME_AVAILABLE', False), \
             patch('src.rtickle_ai_moderation.services.explainability.SHAP_AVAILABLE', False):
            
            service = ModelExplainabilityService(mock_settings)
            health = await service.health_check()
            
            assert health["service"] == "explainability"
            assert health["healthy"] is False
            assert health["checks"]["lime"]["available"] is False
            assert health["checks"]["shap"]["available"] is False
            assert len(health["available_methods"]) == 0
