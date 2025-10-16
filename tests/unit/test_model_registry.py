"""Unit tests for ModelRegistryService."""

import json
import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, Mock
from botocore.exceptions import ClientError

from src.rtickle_ai_moderation.services.model_registry import (
    ModelRegistryService,
    ModelVersion,
    ModelStatus,
    ModelStage,
    ModelMetrics
)


class TestModelRegistryService:
    """Test ModelRegistryService class."""

    @pytest.fixture
    def mock_s3_client(self):
        """Mock S3 client."""
        return MagicMock()

    @pytest.fixture
    def mock_sagemaker_client(self):
        """Mock SageMaker client."""
        return MagicMock()

    @pytest.fixture
    def registry_service(self, mock_s3_client, mock_sagemaker_client):
        """Create ModelRegistryService with mocked clients."""
        with patch('src.rtickle_ai_moderation.services.model_registry.boto3.client') as mock_boto3:
            mock_boto3.side_effect = [mock_s3_client, mock_sagemaker_client]
            service = ModelRegistryService(
                s3_bucket="test-bucket",
                sagemaker_role_arn="arn:aws:iam::123456789012:role/SageMakerRole",
                region="us-east-1"
            )
            service.s3_client = mock_s3_client
            service.sagemaker_client = mock_sagemaker_client
            return service

    @pytest.fixture
    def sample_model_version(self):
        """Sample model version for testing."""
        return ModelVersion(
            model_name="test-model",
            version="1.0.0",
            description="Test model",
            algorithm="BERT",
            framework="pytorch",
            created_by="test-user",
            training_data_path="s3://bucket/train.csv",
            validation_data_path="s3://bucket/val.csv",
            test_data_path="s3://bucket/test.csv",
            s3_model_path="s3://bucket/models/test-model-1.0.0/model.tar.gz",
            s3_artifacts_path="s3://bucket/artifacts/test-model-1.0.0/",
            tags={"environment": "test"},
            hyperparameters={"learning_rate": 0.001, "batch_size": 32},
            metrics={"accuracy": 0.95, "f1_score": 0.92},
            status=ModelStatus.TRAINED,
            stage=ModelStage.STAGING
        )

    @pytest.fixture
    def sample_metrics(self):
        """Sample model metrics for testing."""
        return ModelMetrics(
            accuracy=0.95,
            precision=0.93,
            recall=0.91,
            f1_score=0.92,
            auc_roc=0.98,
            training_time_seconds=3600.0,
            inference_time_ms=50.0
        )

    def test_init(self, registry_service):
        """Test ModelRegistryService initialization."""
        assert registry_service.s3_bucket == "test-bucket"
        assert registry_service.sagemaker_role_arn == "arn:aws:iam::123456789012:role/SageMakerRole"
        assert registry_service.region == "us-east-1"
        assert registry_service.registry_prefix == "model-registry"

    def test_register_model_success(self, registry_service, sample_model_version):
        """Test successful model registration."""
        # Mock S3 response for non-existent model
        registry_service.s3_client.get_object.side_effect = ClientError(
            {'Error': {'Code': 'NoSuchKey'}}, 'GetObject'
        )
        
        # Mock S3 put_object
        registry_service.s3_client.put_object.return_value = {}
        
        result = registry_service.register_model(
            model_name="test-model",
            version="1.0.0",
            description="Test model",
            algorithm="BERT",
            framework="pytorch",
            created_by="test-user",
            training_data_path="s3://bucket/train.csv",
            validation_data_path="s3://bucket/val.csv",
            test_data_path="s3://bucket/test.csv",
            s3_model_path="s3://bucket/models/test-model-1.0.0/model.tar.gz",
            s3_artifacts_path="s3://bucket/artifacts/test-model-1.0.0/",
            tags={"environment": "test"},
            hyperparameters={"learning_rate": 0.001}
        )
        
        assert result.model_name == "test-model"
        assert result.version == "1.0.0"
        assert result.status == ModelStatus.TRAINING
        assert result.stage == ModelStage.NONE
        
        # Verify S3 put_object was called
        registry_service.s3_client.put_object.assert_called_once()

    def test_register_model_already_exists(self, registry_service, sample_model_version):
        """Test model registration when version already exists."""
        # Mock S3 response for existing model
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = sample_model_version.model_dump_json().encode('utf-8')
        registry_service.s3_client.get_object.return_value = mock_response
        
        with pytest.raises(ValueError, match="already exists"):
            registry_service.register_model(
                model_name="test-model",
                version="1.0.0",
                description="Test model",
                algorithm="BERT",
                framework="pytorch",
                created_by="test-user",
                training_data_path="s3://bucket/train.csv",
                validation_data_path="s3://bucket/val.csv",
                test_data_path="s3://bucket/test.csv",
                s3_model_path="s3://bucket/models/test-model-1.0.0/model.tar.gz",
                s3_artifacts_path="s3://bucket/artifacts/test-model-1.0.0/"
            )

    def test_update_model_metrics(self, registry_service, sample_model_version, sample_metrics):
        """Test updating model metrics."""
        # Mock get_model_version
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        
        # Mock _save_model_version
        registry_service._save_model_version = Mock()
        
        registry_service.update_model_metrics("test-model", "1.0.0", sample_metrics)
        
        # Verify metrics were updated
        assert sample_model_version.metrics["accuracy"] == 0.95
        assert sample_model_version.status == ModelStatus.TRAINED
        registry_service._save_model_version.assert_called_once_with(sample_model_version)

    def test_update_model_metrics_not_found(self, registry_service, sample_metrics):
        """Test updating metrics for non-existent model."""
        registry_service.get_model_version = Mock(return_value=None)
        
        with pytest.raises(ValueError, match="not found"):
            registry_service.update_model_metrics("test-model", "1.0.0", sample_metrics)

    def test_validate_model_success(self, registry_service, sample_model_version, sample_metrics):
        """Test successful model validation."""
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        registry_service._save_model_version = Mock()
        
        result = registry_service.validate_model("test-model", "1.0.0", sample_metrics, 0.8)
        
        assert result is True
        assert sample_model_version.status == ModelStatus.VALIDATED
        registry_service._save_model_version.assert_called_once_with(sample_model_version)

    def test_validate_model_fails_threshold(self, registry_service, sample_model_version):
        """Test model validation failure due to low accuracy."""
        # Create metrics with low accuracy
        low_accuracy_metrics = ModelMetrics(
            accuracy=0.7,  # Below threshold
            precision=0.93,
            recall=0.91,
            f1_score=0.92
        )
        
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        registry_service._save_model_version = Mock()
        
        result = registry_service.validate_model("test-model", "1.0.0", low_accuracy_metrics, 0.8)
        
        assert result is False
        assert sample_model_version.status == ModelStatus.FAILED
        registry_service._save_model_version.assert_called_once_with(sample_model_version)

    def test_promote_model_success(self, registry_service, sample_model_version):
        """Test successful model promotion."""
        sample_model_version.status = ModelStatus.VALIDATED
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        registry_service._save_model_version = Mock()
        
        registry_service.promote_model("test-model", "1.0.0", ModelStage.PRODUCTION, "admin")
        
        assert sample_model_version.stage == ModelStage.PRODUCTION
        assert sample_model_version.status == ModelStatus.DEPLOYED
        assert "promoted_by" in sample_model_version.tags
        registry_service._save_model_version.assert_called_once_with(sample_model_version)

    def test_promote_model_not_validated(self, registry_service, sample_model_version):
        """Test model promotion when model is not validated."""
        sample_model_version.status = ModelStatus.TRAINING
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        
        with pytest.raises(ValueError, match="must be validated"):
            registry_service.promote_model("test-model", "1.0.0", ModelStage.PRODUCTION, "admin")

    def test_deploy_model_success(self, registry_service, sample_model_version):
        """Test successful model deployment."""
        sample_model_version.stage = ModelStage.STAGING
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        registry_service._save_model_version = Mock()
        
        # Mock SageMaker responses
        registry_service.sagemaker_client.create_model.return_value = {"ModelArn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model-1-0-0"}
        registry_service.sagemaker_client.create_endpoint_configuration.return_value = {"EndpointConfigArn": "arn:aws:sagemaker:us-east-1:123456789012:endpoint-config/test-endpoint-config"}
        registry_service.sagemaker_client.create_endpoint.return_value = {"EndpointArn": "arn:aws:sagemaker:us-east-1:123456789012:endpoint/test-endpoint"}
        
        result = registry_service.deploy_model("test-model", "1.0.0", "test-endpoint")
        
        assert result == "arn:aws:sagemaker:us-east-1:123456789012:endpoint/test-endpoint"
        assert sample_model_version.status == ModelStatus.DEPLOYED
        assert "endpoint_name" in sample_model_version.tags
        
        # Verify SageMaker calls
        registry_service.sagemaker_client.create_model.assert_called_once()
        registry_service.sagemaker_client.create_endpoint_configuration.assert_called_once()
        registry_service.sagemaker_client.create_endpoint.assert_called_once()

    def test_deploy_model_wrong_stage(self, registry_service, sample_model_version):
        """Test model deployment with wrong stage."""
        sample_model_version.stage = ModelStage.NONE
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        
        with pytest.raises(ValueError, match="must be in Staging or Production stage"):
            registry_service.deploy_model("test-model", "1.0.0", "test-endpoint")

    def test_rollback_model_success(self, registry_service, sample_model_version):
        """Test successful model rollback."""
        sample_model_version.stage = ModelStage.PRODUCTION
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        registry_service.deploy_model = Mock(return_value="arn:aws:sagemaker:us-east-1:123456789012:endpoint/test-endpoint")
        registry_service._save_model_version = Mock()
        
        registry_service.rollback_model("test-model", "1.0.0", "test-endpoint", "Performance issue", "admin")
        
        assert "rollback_reason" in sample_model_version.tags
        assert "rolled_back_by" in sample_model_version.tags
        registry_service.deploy_model.assert_called_once_with("test-model", "1.0.0", "test-endpoint")
        registry_service._save_model_version.assert_called_once_with(sample_model_version)

    def test_rollback_model_wrong_stage(self, registry_service, sample_model_version):
        """Test rollback with model not in production stage."""
        sample_model_version.stage = ModelStage.STAGING
        registry_service.get_model_version = Mock(return_value=sample_model_version)
        
        with pytest.raises(ValueError, match="must be in Production stage"):
            registry_service.rollback_model("test-model", "1.0.0", "test-endpoint", "Performance issue", "admin")

    def test_get_model_version_success(self, registry_service, sample_model_version):
        """Test successful model version retrieval."""
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = sample_model_version.model_dump_json().encode('utf-8')
        registry_service.s3_client.get_object.return_value = mock_response
        
        result = registry_service.get_model_version("test-model", "1.0.0")
        
        assert result is not None
        assert result.model_name == "test-model"
        assert result.version == "1.0.0"

    def test_get_model_version_not_found(self, registry_service):
        """Test model version retrieval when not found."""
        registry_service.s3_client.get_object.side_effect = ClientError(
            {'Error': {'Code': 'NoSuchKey'}}, 'GetObject'
        )
        
        result = registry_service.get_model_version("test-model", "1.0.0")
        assert result is None

    def test_list_model_versions(self, registry_service, sample_model_version):
        """Test listing model versions."""
        # Mock S3 list_objects_v2 response
        mock_list_response = {
            'Contents': [
                {'Key': 'model-registry/versions/test-model/1.0.0/metadata.json'},
                {'Key': 'model-registry/versions/test-model/1.1.0/metadata.json'}
            ]
        }
        registry_service.s3_client.list_objects_v2.return_value = mock_list_response
        
        # Mock get_object for each version
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = sample_model_version.model_dump_json().encode('utf-8')
        registry_service.s3_client.get_object.return_value = mock_response
        
        result = registry_service.list_model_versions("test-model")
        
        assert len(result) == 2
        assert all(isinstance(version, ModelVersion) for version in result)

    def test_get_production_model(self, registry_service, sample_model_version):
        """Test getting production model."""
        sample_model_version.stage = ModelStage.PRODUCTION
        sample_model_version.status = ModelStatus.DEPLOYED
        registry_service.list_model_versions = Mock(return_value=[sample_model_version])
        
        result = registry_service.get_production_model("test-model")
        
        assert result is not None
        assert result.stage == ModelStage.PRODUCTION
        assert result.status == ModelStatus.DEPLOYED

    def test_get_production_model_not_found(self, registry_service):
        """Test getting production model when none exists."""
        registry_service.list_model_versions = Mock(return_value=[])
        
        result = registry_service.get_production_model("test-model")
        assert result is None

    def test_compare_models(self, registry_service, sample_model_version):
        """Test model comparison."""
        model_version_2 = sample_model_version.model_copy()
        model_version_2.version = "1.1.0"
        model_version_2.metrics = {"accuracy": 0.97, "f1_score": 0.92}  # Better accuracy
        
        registry_service.get_model_version = Mock(side_effect=[sample_model_version, model_version_2])
        
        result = registry_service.compare_models("test-model", "1.0.0", "1.1.0")
        
        assert result["model_name"] == "test-model"
        assert result["version1"] == "1.0.0"
        assert result["version2"] == "1.1.0"
        assert "accuracy" in result["metrics_comparison"]
        assert result["metrics_comparison"]["accuracy"]["improvement"] == pytest.approx(0.02, rel=1e-6)

    def test_compare_models_not_found(self, registry_service):
        """Test model comparison when one model not found."""
        registry_service.get_model_version = Mock(side_effect=[None, None])
        
        with pytest.raises(ValueError, match="not found"):
            registry_service.compare_models("test-model", "1.0.0", "1.1.0")

    def test_get_container_image(self, registry_service):
        """Test getting container image for different frameworks."""
        assert "pytorch" in registry_service._get_container_image("pytorch")
        assert "tensorflow" in registry_service._get_container_image("tensorflow")
        assert "scikit-learn" in registry_service._get_container_image("sklearn")
        assert "scikit-learn" in registry_service._get_container_image("unknown")  # Default


class TestModelVersion:
    """Test ModelVersion data model."""

    def test_model_version_creation(self):
        """Test ModelVersion creation with required fields."""
        model_version = ModelVersion(
            model_name="test-model",
            version="1.0.0",
            description="Test model",
            algorithm="BERT",
            framework="pytorch",
            created_by="test-user",
            training_data_path="s3://bucket/train.csv",
            validation_data_path="s3://bucket/val.csv",
            test_data_path="s3://bucket/test.csv",
            s3_model_path="s3://bucket/models/test-model-1.0.0/model.tar.gz",
            s3_artifacts_path="s3://bucket/artifacts/test-model-1.0.0/"
        )
        
        assert model_version.model_name == "test-model"
        assert model_version.version == "1.0.0"
        assert model_version.status == ModelStatus.TRAINING
        assert model_version.stage == ModelStage.NONE
        assert isinstance(model_version.created_at, datetime)

    def test_model_version_defaults(self):
        """Test ModelVersion default values."""
        model_version = ModelVersion(
            model_name="test-model",
            version="1.0.0",
            description="Test model",
            algorithm="BERT",
            framework="pytorch",
            created_by="test-user",
            training_data_path="s3://bucket/train.csv",
            validation_data_path="s3://bucket/val.csv",
            test_data_path="s3://bucket/test.csv",
            s3_model_path="s3://bucket/models/test-model-1.0.0/model.tar.gz",
            s3_artifacts_path="s3://bucket/artifacts/test-model-1.0.0/"
        )
        
        assert model_version.tags == {}
        assert model_version.hyperparameters == {}
        assert model_version.metrics == {}
        assert model_version.status == ModelStatus.TRAINING
        assert model_version.stage == ModelStage.NONE


class TestModelMetrics:
    """Test ModelMetrics data class."""

    def test_model_metrics_creation(self):
        """Test ModelMetrics creation."""
        metrics = ModelMetrics(
            accuracy=0.95,
            precision=0.93,
            recall=0.91,
            f1_score=0.92,
            auc_roc=0.98,
            training_time_seconds=3600.0,
            inference_time_ms=50.0
        )
        
        assert metrics.accuracy == 0.95
        assert metrics.precision == 0.93
        assert metrics.recall == 0.91
        assert metrics.f1_score == 0.92
        assert metrics.auc_roc == 0.98
        assert metrics.training_time_seconds == 3600.0
        assert metrics.inference_time_ms == 50.0

    def test_model_metrics_optional_fields(self):
        """Test ModelMetrics with optional fields."""
        metrics = ModelMetrics(
            accuracy=0.95,
            precision=0.93,
            recall=0.91,
            f1_score=0.92
        )
        
        assert metrics.accuracy == 0.95
        assert metrics.auc_roc is None
        assert metrics.training_time_seconds is None
        assert metrics.inference_time_ms is None
