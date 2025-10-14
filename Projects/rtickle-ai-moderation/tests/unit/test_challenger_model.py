"""
Unit tests for ChallengerModelService.
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
import json

from src.rtickle_ai_moderation.services.challenger_model import (
    ChallengerModelService, 
    SageMakerModelStatus,
    SageMakerPrediction
)
from src.rtickle_ai_moderation.services.champion_model import ModerationDecision, ContentType
from src.rtickle_ai_moderation.core.config import Settings


class TestChallengerModelService:
    """Test cases for ChallengerModelService."""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        settings = Mock(spec=Settings)
        settings.aws_access_key_id = "test-access-key"
        settings.aws_secret_access_key = "test-secret-key"
        settings.aws_region = "us-east-1"
        settings.sagemaker_endpoint_name = "test-endpoint"
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        return settings

    @pytest.fixture
    def challenger_service(self, mock_settings):
        """Create ChallengerModelService instance for testing."""
        with patch('src.rtickle_ai_moderation.services.challenger_model.boto3'):
            service = ChallengerModelService(mock_settings)
            # Mock the clients
            service._sagemaker_client = Mock()
            service._s3_client = Mock()
            return service

    def test_initialization(self, mock_settings):
        """Test service initialization."""
        with patch('src.rtickle_ai_moderation.services.challenger_model.boto3') as mock_boto3:
            service = ChallengerModelService(mock_settings)
            assert service.settings == mock_settings
            assert service._sagemaker_client is not None
            assert service._s3_client is not None

    def test_initialization_without_credentials(self):
        """Test service initialization without explicit credentials."""
        settings = Mock(spec=Settings)
        settings.aws_access_key_id = None
        settings.aws_secret_access_key = None
        settings.aws_region = "us-east-1"
        settings.sagemaker_endpoint_name = "test-endpoint"
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        
        with patch('src.rtickle_ai_moderation.services.challenger_model.boto3') as mock_boto3:
            service = ChallengerModelService(settings)
            # Should still initialize clients with default credentials
            assert service._sagemaker_client is not None
            assert service._s3_client is not None

    @pytest.mark.asyncio
    async def test_invoke_sagemaker_endpoint_success(self, challenger_service):
        """Test successful SageMaker endpoint invocation."""
        # Mock SageMaker response
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = json.dumps({
            'prediction': 0.2,
            'confidence': 0.85,
            'model_version': '1.0.0',
            'metadata': {'processing_time': 100}
        }).encode('utf-8')
        
        challenger_service._sagemaker_client.invoke_endpoint = Mock(return_value=mock_response)
        
        result = await challenger_service._invoke_sagemaker_endpoint(
            "Test content", "test-endpoint", ContentType.TEXT
        )
        
        assert isinstance(result, SageMakerPrediction)
        assert result.prediction == 0.2
        assert result.confidence == 0.85
        assert result.model_version == "1.0.0"
        assert result.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_invoke_sagemaker_endpoint_failure(self, challenger_service):
        """Test SageMaker endpoint invocation failure."""
        challenger_service._sagemaker_client.invoke_endpoint = Mock(
            side_effect=Exception("SageMaker error")
        )
        
        with pytest.raises(Exception, match="SageMaker error"):
            await challenger_service._invoke_sagemaker_endpoint(
                "Test content", "test-endpoint", ContentType.TEXT
            )

    @pytest.mark.asyncio
    async def test_moderate_with_sagemaker_approved(self, challenger_service):
        """Test SageMaker moderation with approved content."""
        # Mock SageMaker response
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = json.dumps({
            'prediction': 0.1,
            'confidence': 0.9,
            'model_version': '1.0.0',
            'metadata': {}
        }).encode('utf-8')
        
        challenger_service._sagemaker_client.invoke_endpoint = Mock(return_value=mock_response)
        
        result = await challenger_service._moderate_with_sagemaker("Safe content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.confidence == 0.9
        assert result.provider == "sagemaker"
        assert result.categories == ["low_risk_content"]

    @pytest.mark.asyncio
    async def test_moderate_with_sagemaker_rejected(self, challenger_service):
        """Test SageMaker moderation with rejected content."""
        # Mock SageMaker response
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = json.dumps({
            'prediction': 0.9,
            'confidence': 0.95,
            'model_version': '1.0.0',
            'metadata': {}
        }).encode('utf-8')
        
        challenger_service._sagemaker_client.invoke_endpoint = Mock(return_value=mock_response)
        
        result = await challenger_service._moderate_with_sagemaker("Harmful content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.REJECTED
        assert result.confidence == 0.95
        assert result.provider == "sagemaker"
        assert result.categories == ["high_risk_content"]

    @pytest.mark.asyncio
    async def test_moderate_with_sagemaker_manual_review(self, challenger_service):
        """Test SageMaker moderation with manual review content."""
        # Mock SageMaker response
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = json.dumps({
            'prediction': 0.5,
            'confidence': 0.7,
            'model_version': '1.0.0',
            'metadata': {}
        }).encode('utf-8')
        
        challenger_service._sagemaker_client.invoke_endpoint = Mock(return_value=mock_response)
        
        result = await challenger_service._moderate_with_sagemaker("Moderate content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.MANUAL_REVIEW
        assert result.confidence == 0.7
        assert result.provider == "sagemaker"
        assert result.categories == ["moderate_risk_content"]

    @pytest.mark.asyncio
    async def test_moderate_with_sagemaker_no_endpoint(self, challenger_service):
        """Test SageMaker moderation without endpoint configured."""
        challenger_service.settings.sagemaker_endpoint_name = None
        
        with pytest.raises(ValueError, match="SageMaker endpoint name not configured"):
            await challenger_service._moderate_with_sagemaker("Test content", ContentType.TEXT)

    def test_interpret_prediction_approved(self, challenger_service):
        """Test prediction interpretation for approved content."""
        prediction = SageMakerPrediction(
            prediction=0.1,
            confidence=0.9,
            model_version="1.0.0",
            processing_time_ms=100,
            metadata={}
        )
        
        decision, confidence, categories = challenger_service._interpret_prediction(prediction)
        
        assert decision == ModerationDecision.APPROVED
        assert confidence == 0.9
        assert categories == ["low_risk_content"]

    def test_interpret_prediction_rejected(self, challenger_service):
        """Test prediction interpretation for rejected content."""
        prediction = SageMakerPrediction(
            prediction=0.9,
            confidence=0.95,
            model_version="1.0.0",
            processing_time_ms=100,
            metadata={}
        )
        
        decision, confidence, categories = challenger_service._interpret_prediction(prediction)
        
        assert decision == ModerationDecision.REJECTED
        assert confidence == 0.95
        assert categories == ["high_risk_content"]

    def test_interpret_prediction_manual_review(self, challenger_service):
        """Test prediction interpretation for manual review content."""
        prediction = SageMakerPrediction(
            prediction=0.5,
            confidence=0.7,
            model_version="1.0.0",
            processing_time_ms=100,
            metadata={}
        )
        
        decision, confidence, categories = challenger_service._interpret_prediction(prediction)
        
        assert decision == ModerationDecision.MANUAL_REVIEW
        assert confidence == 0.7
        assert categories == ["moderate_risk_content"]

    def test_generate_sagemaker_reasoning_approved(self, challenger_service):
        """Test reasoning generation for approved SageMaker result."""
        prediction = SageMakerPrediction(
            prediction=0.1,
            confidence=0.9,
            model_version="1.0.0",
            processing_time_ms=100,
            metadata={}
        )
        
        reasoning = challenger_service._generate_sagemaker_reasoning(
            ModerationDecision.APPROVED, prediction, ["low_risk_content"]
        )
        
        assert "Content approved" in reasoning
        assert "0.100" in reasoning
        assert "0.900" in reasoning

    def test_generate_sagemaker_reasoning_rejected(self, challenger_service):
        """Test reasoning generation for rejected SageMaker result."""
        prediction = SageMakerPrediction(
            prediction=0.9,
            confidence=0.95,
            model_version="1.0.0",
            processing_time_ms=100,
            metadata={}
        )
        
        reasoning = challenger_service._generate_sagemaker_reasoning(
            ModerationDecision.REJECTED, prediction, ["high_risk_content"]
        )
        
        assert "Content rejected" in reasoning
        assert "high risk score" in reasoning

    def test_generate_sagemaker_reasoning_manual_review(self, challenger_service):
        """Test reasoning generation for manual review SageMaker result."""
        prediction = SageMakerPrediction(
            prediction=0.5,
            confidence=0.7,
            model_version="1.0.0",
            processing_time_ms=100,
            metadata={}
        )
        
        reasoning = challenger_service._generate_sagemaker_reasoning(
            ModerationDecision.MANUAL_REVIEW, prediction, ["moderate_risk_content"]
        )
        
        assert "manual review" in reasoning
        assert "moderate risk" in reasoning

    @pytest.mark.asyncio
    async def test_moderate_content_success(self, challenger_service):
        """Test content moderation success."""
        # Mock SageMaker response
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = json.dumps({
            'prediction': 0.2,
            'confidence': 0.85,
            'model_version': '1.0.0',
            'metadata': {}
        }).encode('utf-8')
        
        challenger_service._sagemaker_client.invoke_endpoint = Mock(return_value=mock_response)
        
        result = await challenger_service.moderate_content("Test content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.APPROVED
        assert result.provider == "sagemaker"
        assert result.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_moderate_content_failure(self, challenger_service):
        """Test content moderation failure."""
        challenger_service._sagemaker_client.invoke_endpoint = Mock(
            side_effect=Exception("SageMaker error")
        )
        
        result = await challenger_service.moderate_content("Test content", ContentType.TEXT)
        
        assert result.decision == ModerationDecision.MANUAL_REVIEW
        assert result.confidence == 0.5
        assert result.provider == "sagemaker"
        assert "manual review required" in result.reasoning

    @pytest.mark.asyncio
    async def test_get_endpoint_status_success(self, challenger_service):
        """Test getting endpoint status successfully."""
        mock_response = {
            'EndpointStatus': 'InService',
            'CreationTime': '2023-01-01T00:00:00Z',
            'LastModifiedTime': '2023-01-01T00:00:00Z',
            'EndpointConfigName': 'test-config',
            'ProductionVariants': []
        }
        
        challenger_service._sagemaker_client.describe_endpoint = Mock(return_value=mock_response)
        
        status = await challenger_service.get_endpoint_status("test-endpoint")
        
        assert status['status'] == 'InService'
        assert status['endpoint_config_name'] == 'test-config'

    @pytest.mark.asyncio
    async def test_get_endpoint_status_not_found(self, challenger_service):
        """Test getting endpoint status when endpoint not found."""
        from botocore.exceptions import ClientError
        
        error_response = {'Error': {'Code': 'ValidationException', 'Message': 'Endpoint not found'}}
        challenger_service._sagemaker_client.describe_endpoint = Mock(
            side_effect=ClientError(error_response, 'DescribeEndpoint')
        )
        
        status = await challenger_service.get_endpoint_status("nonexistent-endpoint")
        
        assert status['status'] == 'not_found'
        assert 'not found' in status['message']

    @pytest.mark.asyncio
    async def test_list_available_models_success(self, challenger_service):
        """Test listing available models successfully."""
        mock_response = {
            'ModelPackageSummaryList': [
                {
                    'ModelPackageArn': 'arn:aws:sagemaker:us-east-1:123456789012:model-package/test-moderation/1',
                    'ModelPackageName': 'test-moderation',
                    'ModelPackageVersion': 1,
                    'CreationTime': '2023-01-01T00:00:00Z',
                    'ModelApprovalStatus': 'Approved',
                    'ModelPackageDescription': 'Content moderation model'
                }
            ]
        }
        
        challenger_service._sagemaker_client.list_model_packages = Mock(return_value=mock_response)
        
        models = await challenger_service.list_available_models()
        
        assert len(models) == 1
        assert models[0]['ModelPackageName'] == 'test-moderation'
        assert models[0]['ModelPackageVersion'] == 1

    @pytest.mark.asyncio
    async def test_list_available_models_failure(self, challenger_service):
        """Test listing available models failure."""
        challenger_service._sagemaker_client.list_model_packages = Mock(
            side_effect=Exception("AWS error")
        )
        
        models = await challenger_service.list_available_models()
        
        assert len(models) == 0

    def test_is_healthy_with_endpoint(self, challenger_service):
        """Test health check with endpoint configured."""
        assert challenger_service.is_healthy() is True

    def test_is_healthy_without_endpoint(self):
        """Test health check without endpoint configured."""
        settings = Mock(spec=Settings)
        settings.aws_access_key_id = "test-access-key"
        settings.aws_secret_access_key = "test-secret-key"
        settings.aws_region = "us-east-1"
        settings.sagemaker_endpoint_name = None
        settings.circuit_breaker_failure_threshold = 5
        settings.circuit_breaker_recovery_timeout = 60
        
        with patch('src.rtickle_ai_moderation.services.challenger_model.boto3'):
            service = ChallengerModelService(settings)
            service._sagemaker_client = Mock()
            service._s3_client = Mock()
            
            assert service.is_healthy() is False

    @pytest.mark.asyncio
    async def test_health_check_success(self, challenger_service):
        """Test comprehensive health check success."""
        mock_response = {
            'EndpointStatus': 'InService',
            'CreationTime': '2023-01-01T00:00:00Z',
            'LastModifiedTime': '2023-01-01T00:00:00Z',
            'EndpointConfigName': 'test-config',
            'ProductionVariants': []
        }
        
        challenger_service._sagemaker_client.describe_endpoint = Mock(return_value=mock_response)
        
        health = await challenger_service.health_check()
        
        assert health['service'] == 'challenger_model'
        assert health['healthy'] is True
        assert health['checks']['aws_clients']['sagemaker'] is True
        assert health['checks']['aws_clients']['s3'] is True
        assert health['checks']['endpoint_config']['configured'] is True
        assert health['checks']['endpoint_status']['status'] == 'InService'

    @pytest.mark.asyncio
    async def test_health_check_failure(self, challenger_service):
        """Test comprehensive health check failure."""
        challenger_service._sagemaker_client.describe_endpoint = Mock(
            side_effect=Exception("Health check error")
        )
        
        health = await challenger_service.health_check()
        
        assert health['service'] == 'challenger_model'
        assert health['healthy'] is False
        assert health['checks']['endpoint_status']['status'] == 'error'
