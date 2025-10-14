"""Unit tests for BlueGreenDeploymentService."""

import json
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch, Mock
from botocore.exceptions import ClientError

from src.rtickle_ai_moderation.services.blue_green_deployment import (
    BlueGreenDeploymentService,
    DeploymentRecord,
    DeploymentConfig,
    DeploymentStatus,
    TrafficSplit,
    DeploymentMetrics
)


class TestBlueGreenDeploymentService:
    """Test BlueGreenDeploymentService class."""

    @pytest.fixture
    def mock_s3_client(self):
        """Mock S3 client."""
        return MagicMock()

    @pytest.fixture
    def mock_sagemaker_client(self):
        """Mock SageMaker client."""
        return MagicMock()

    @pytest.fixture
    def mock_cloudwatch_client(self):
        """Mock CloudWatch client."""
        return MagicMock()

    @pytest.fixture
    def deployment_service(self, mock_s3_client, mock_sagemaker_client, mock_cloudwatch_client):
        """Create BlueGreenDeploymentService with mocked clients."""
        with patch('src.rtickle_ai_moderation.services.blue_green_deployment.boto3.client') as mock_boto3:
            mock_boto3.side_effect = [mock_s3_client, mock_sagemaker_client, mock_cloudwatch_client]
            service = BlueGreenDeploymentService(
                s3_bucket="test-bucket",
                sagemaker_role_arn="arn:aws:iam::123456789012:role/SageMakerRole",
                region="us-east-1"
            )
            service.s3_client = mock_s3_client
            service.sagemaker_client = mock_sagemaker_client
            service.cloudwatch_client = mock_cloudwatch_client
            return service

    @pytest.fixture
    def sample_deployment_config(self):
        """Sample deployment configuration."""
        return DeploymentConfig(
            endpoint_name="test-endpoint",
            blue_variant_name="blue",
            green_variant_name="green",
            instance_type="ml.m5.large",
            initial_instance_count=1,
            max_instance_count=3,
            min_instance_count=1,
            health_check_grace_period=300,
            deployment_timeout=1800,
            rollback_threshold_error_rate=0.05,
            rollback_threshold_latency_ms=1000,
            monitoring_window_minutes=10
        )

    @pytest.fixture
    def sample_deployment_record(self):
        """Sample deployment record."""
        return DeploymentRecord(
            deployment_id="test-endpoint-1234567890",
            endpoint_name="test-endpoint",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            green_model_name="green-model",
            green_model_version="1.1.0",
            current_traffic_split=TrafficSplit.BLUE_100,
            status=DeploymentStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
            deployed_by="test-user"
        )

    @pytest.fixture
    def sample_metrics(self):
        """Sample deployment metrics."""
        return DeploymentMetrics(
            request_count=1000,
            error_count=10,
            average_latency_ms=200.0,
            p95_latency_ms=400.0,
            p99_latency_ms=800.0,
            success_rate=0.99,
            timestamp=datetime.now(timezone.utc)
        )

    def test_init(self, deployment_service):
        """Test BlueGreenDeploymentService initialization."""
        assert deployment_service.s3_bucket == "test-bucket"
        assert deployment_service.sagemaker_role_arn == "arn:aws:iam::123456789012:role/SageMakerRole"
        assert deployment_service.region == "us-east-1"
        assert deployment_service.deployments_prefix == "deployments"

    def test_deploy_green_model_new_endpoint(self, deployment_service, sample_deployment_config):
        """Test deploying green model to new endpoint."""
        # Mock endpoint doesn't exist
        deployment_service._endpoint_exists = Mock(return_value=False)
        deployment_service._create_endpoint_with_both_variants = Mock()
        deployment_service._wait_for_endpoint_ready = Mock()
        deployment_service._save_deployment_record = Mock()
        
        result = deployment_service.deploy_green_model(
            endpoint_name="test-endpoint",
            green_model_name="green-model",
            green_model_version="1.1.0",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            deployed_by="test-user",
            config=sample_deployment_config
        )
        
        assert result.startswith("test-endpoint-")
        deployment_service._create_endpoint_with_both_variants.assert_called_once()
        deployment_service._wait_for_endpoint_ready.assert_called_once()
        deployment_service._save_deployment_record.assert_called()

    def test_deploy_green_model_existing_endpoint(self, deployment_service, sample_deployment_config):
        """Test deploying green model to existing endpoint."""
        # Mock endpoint exists
        deployment_service._endpoint_exists = Mock(return_value=True)
        deployment_service._update_endpoint_with_green_variant = Mock()
        deployment_service._wait_for_endpoint_ready = Mock()
        deployment_service._save_deployment_record = Mock()
        
        result = deployment_service.deploy_green_model(
            endpoint_name="test-endpoint",
            green_model_name="green-model",
            green_model_version="1.1.0",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            deployed_by="test-user",
            config=sample_deployment_config
        )
        
        assert result.startswith("test-endpoint-")
        deployment_service._update_endpoint_with_green_variant.assert_called_once()
        deployment_service._wait_for_endpoint_ready.assert_called_once()
        deployment_service._save_deployment_record.assert_called()

    def test_deploy_green_model_failure(self, deployment_service, sample_deployment_config):
        """Test deployment failure handling."""
        deployment_service._endpoint_exists = Mock(return_value=False)
        deployment_service._create_endpoint_with_both_variants = Mock(side_effect=Exception("Deployment failed"))
        deployment_service._save_deployment_record = Mock()
        
        with pytest.raises(Exception, match="Deployment failed"):
            deployment_service.deploy_green_model(
                endpoint_name="test-endpoint",
                green_model_name="green-model",
                green_model_version="1.1.0",
                blue_model_name="blue-model",
                blue_model_version="1.0.0",
                deployed_by="test-user",
                config=sample_deployment_config
            )
        
        # Verify deployment record was saved with failed status
        call_args = deployment_service._save_deployment_record.call_args[0][0]
        assert call_args.status == DeploymentStatus.FAILED

    def test_update_traffic_split_success(self, deployment_service, sample_deployment_record):
        """Test successful traffic split update."""
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        deployment_service._save_deployment_record = Mock()
        
        # Mock SageMaker responses
        mock_endpoint_config = {
            'ProductionVariants': [
                {'VariantName': 'blue', 'InitialVariantWeight': 100},
                {'VariantName': 'green', 'InitialVariantWeight': 0}
            ]
        }
        deployment_service.sagemaker_client.describe_endpoint_config.return_value = mock_endpoint_config
        deployment_service.sagemaker_client.create_endpoint_configuration.return_value = {}
        deployment_service.sagemaker_client.update_endpoint.return_value = {}
        
        deployment_service.update_traffic_split("test-deployment", TrafficSplit.BLUE_50_GREEN_50)
        
        # Verify SageMaker calls
        deployment_service.sagemaker_client.describe_endpoint_config.assert_called_once()
        deployment_service.sagemaker_client.create_endpoint_configuration.assert_called_once()
        deployment_service.sagemaker_client.update_endpoint.assert_called_once()
        
        # Verify deployment record was updated
        assert sample_deployment_record.current_traffic_split == TrafficSplit.BLUE_50_GREEN_50
        deployment_service._save_deployment_record.assert_called_once()

    def test_update_traffic_split_deployment_not_found(self, deployment_service):
        """Test traffic split update when deployment not found."""
        deployment_service.get_deployment_record = Mock(return_value=None)
        
        with pytest.raises(ValueError, match="not found"):
            deployment_service.update_traffic_split("test-deployment", TrafficSplit.BLUE_50_GREEN_50)

    def test_update_traffic_split_not_completed(self, deployment_service, sample_deployment_record):
        """Test traffic split update when deployment not completed."""
        sample_deployment_record.status = DeploymentStatus.IN_PROGRESS
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        
        with pytest.raises(ValueError, match="not completed"):
            deployment_service.update_traffic_split("test-deployment", TrafficSplit.BLUE_50_GREEN_50)

    def test_promote_green_to_blue_success(self, deployment_service, sample_deployment_record):
        """Test successful green to blue promotion."""
        sample_deployment_record.current_traffic_split = TrafficSplit.GREEN_100
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        deployment_service._save_deployment_record = Mock()
        
        # Mock SageMaker responses
        mock_endpoint_config = {
            'ProductionVariants': [
                {'VariantName': 'blue', 'InitialVariantWeight': 0},
                {'VariantName': 'green', 'InitialVariantWeight': 100}
            ]
        }
        deployment_service.sagemaker_client.describe_endpoint_config.return_value = mock_endpoint_config
        deployment_service.sagemaker_client.create_endpoint_configuration.return_value = {}
        deployment_service.sagemaker_client.update_endpoint.return_value = {}
        
        deployment_service.promote_green_to_blue("test-deployment", "admin")
        
        # Verify model names were swapped
        assert sample_deployment_record.blue_model_name == sample_deployment_record.green_model_name
        assert sample_deployment_record.blue_model_version == sample_deployment_record.green_model_version
        assert sample_deployment_record.current_traffic_split == TrafficSplit.BLUE_100
        
        # Verify SageMaker calls
        deployment_service.sagemaker_client.describe_endpoint_config.assert_called_once()
        deployment_service.sagemaker_client.create_endpoint_configuration.assert_called_once()
        deployment_service.sagemaker_client.update_endpoint.assert_called_once()

    def test_promote_green_to_blue_wrong_traffic_split(self, deployment_service, sample_deployment_record):
        """Test green to blue promotion with wrong traffic split."""
        sample_deployment_record.current_traffic_split = TrafficSplit.BLUE_50_GREEN_50
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        
        with pytest.raises(ValueError, match="must receive 100% traffic"):
            deployment_service.promote_green_to_blue("test-deployment", "admin")

    def test_rollback_to_blue_success(self, deployment_service, sample_deployment_record):
        """Test successful rollback to blue."""
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        deployment_service.update_traffic_split = Mock()
        deployment_service._save_deployment_record = Mock()
        
        deployment_service.rollback_to_blue("test-deployment", "Performance issue", "admin")
        
        # Verify traffic split was updated
        deployment_service.update_traffic_split.assert_called_once_with("test-deployment", TrafficSplit.BLUE_100)
        
        # Verify deployment record was updated
        assert sample_deployment_record.status == DeploymentStatus.ROLLED_BACK
        assert sample_deployment_record.rollback_reason == "Performance issue"
        assert "rolled_back_by" in sample_deployment_record.tags
        deployment_service._save_deployment_record.assert_called_once()

    def test_rollback_to_blue_deployment_not_found(self, deployment_service):
        """Test rollback when deployment not found."""
        deployment_service.get_deployment_record = Mock(return_value=None)
        
        with pytest.raises(ValueError, match="not found"):
            deployment_service.rollback_to_blue("test-deployment", "Performance issue", "admin")

    def test_monitor_deployment_health_success(self, deployment_service, sample_deployment_record, sample_metrics):
        """Test successful deployment health monitoring."""
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        deployment_service._save_deployment_record = Mock()
        deployment_service._get_cloudwatch_metric = Mock(side_effect=[1000, 10, 200.0, 400.0, 800.0])
        
        result = deployment_service.monitor_deployment_health("test-deployment")
        
        assert result["deployment_id"] == "test-deployment"
        assert result["endpoint_name"] == "test-endpoint"
        assert result["current_traffic_split"] == "blue_100"
        assert "metrics" in result
        assert result["metrics"]["request_count"] == 1000
        assert result["metrics"]["error_count"] == 10
        assert result["metrics"]["success_rate"] == 0.99
        
        # Verify metrics were added to deployment record
        assert len(sample_deployment_record.metrics) == 1
        deployment_service._save_deployment_record.assert_called_once()

    def test_monitor_deployment_health_deployment_not_found(self, deployment_service):
        """Test health monitoring when deployment not found."""
        deployment_service.get_deployment_record = Mock(return_value=None)
        
        with pytest.raises(ValueError, match="not found"):
            deployment_service.monitor_deployment_health("test-deployment")

    def test_check_rollback_conditions_no_rollback(self, deployment_service, sample_deployment_config, sample_metrics):
        """Test rollback conditions when no rollback is needed."""
        sample_deployment_record = DeploymentRecord(
            deployment_id="test-deployment",
            endpoint_name="test-endpoint",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            green_model_name="green-model",
            green_model_version="1.1.0",
            deployed_by="test-user",
            metrics=[sample_metrics]
        )
        
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        
        should_rollback, reason = deployment_service.check_rollback_conditions("test-deployment", sample_deployment_config)
        
        assert should_rollback is False
        assert reason is None

    def test_check_rollback_conditions_high_error_rate(self, deployment_service, sample_deployment_config):
        """Test rollback conditions with high error rate."""
        # Create metrics with high error rate
        high_error_metrics = DeploymentMetrics(
            request_count=1000,
            error_count=100,  # 10% error rate
            average_latency_ms=200.0,
            p95_latency_ms=400.0,
            p99_latency_ms=800.0,
            success_rate=0.90,  # 10% error rate
            timestamp=datetime.now(timezone.utc)
        )
        
        sample_deployment_record = DeploymentRecord(
            deployment_id="test-deployment",
            endpoint_name="test-endpoint",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            green_model_name="green-model",
            green_model_version="1.1.0",
            deployed_by="test-user",
            metrics=[high_error_metrics]
        )
        
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        
        should_rollback, reason = deployment_service.check_rollback_conditions("test-deployment", sample_deployment_config)
        
        assert should_rollback is True
        assert "Error rate too high" in reason

    def test_check_rollback_conditions_high_latency(self, deployment_service, sample_deployment_config):
        """Test rollback conditions with high latency."""
        # Create metrics with high latency
        high_latency_metrics = DeploymentMetrics(
            request_count=1000,
            error_count=10,
            average_latency_ms=200.0,
            p95_latency_ms=1500.0,  # Above threshold
            p99_latency_ms=2000.0,
            success_rate=0.99,
            timestamp=datetime.now(timezone.utc)
        )
        
        sample_deployment_record = DeploymentRecord(
            deployment_id="test-deployment",
            endpoint_name="test-endpoint",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            green_model_name="green-model",
            green_model_version="1.1.0",
            deployed_by="test-user",
            metrics=[high_latency_metrics]
        )
        
        deployment_service.get_deployment_record = Mock(return_value=sample_deployment_record)
        
        should_rollback, reason = deployment_service.check_rollback_conditions("test-deployment", sample_deployment_config)
        
        assert should_rollback is True
        assert "Latency too high" in reason

    def test_get_deployment_record_success(self, deployment_service, sample_deployment_record):
        """Test successful deployment record retrieval."""
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = sample_deployment_record.model_dump_json().encode('utf-8')
        deployment_service.s3_client.get_object.return_value = mock_response
        
        result = deployment_service.get_deployment_record("test-deployment")
        
        assert result is not None
        assert result.deployment_id == "test-endpoint-1234567890"
        assert result.endpoint_name == "test-endpoint"

    def test_get_deployment_record_not_found(self, deployment_service):
        """Test deployment record retrieval when not found."""
        deployment_service.s3_client.get_object.side_effect = ClientError(
            {'Error': {'Code': 'NoSuchKey'}}, 'GetObject'
        )
        
        result = deployment_service.get_deployment_record("test-deployment")
        assert result is None

    def test_list_deployments(self, deployment_service, sample_deployment_record):
        """Test listing deployment records."""
        # Mock S3 list_objects_v2 response
        mock_list_response = {
            'Contents': [
                {'Key': 'deployments/test-deployment-1/deployment.json'},
                {'Key': 'deployments/test-deployment-2/deployment.json'}
            ]
        }
        deployment_service.s3_client.list_objects_v2.return_value = mock_list_response
        
        # Mock get_object for each deployment
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = sample_deployment_record.model_dump_json().encode('utf-8')
        deployment_service.s3_client.get_object.return_value = mock_response
        
        result = deployment_service.list_deployments()
        
        assert len(result) == 2
        assert all(isinstance(deployment, DeploymentRecord) for deployment in result)

    def test_list_deployments_with_endpoint_filter(self, deployment_service, sample_deployment_record):
        """Test listing deployment records with endpoint filter."""
        # Mock S3 list_objects_v2 response
        mock_list_response = {
            'Contents': [
                {'Key': 'deployments/test-deployment-1/deployment.json'},
                {'Key': 'deployments/test-deployment-2/deployment.json'}
            ]
        }
        deployment_service.s3_client.list_objects_v2.return_value = mock_list_response
        
        # Mock get_object for each deployment
        mock_response = {
            'Body': Mock()
        }
        mock_response['Body'].read.return_value = sample_deployment_record.model_dump_json().encode('utf-8')
        deployment_service.s3_client.get_object.return_value = mock_response
        
        result = deployment_service.list_deployments(endpoint_name="test-endpoint")
        
        assert len(result) == 2
        assert all(deployment.endpoint_name == "test-endpoint" for deployment in result)

    def test_calculate_traffic_weights(self, deployment_service):
        """Test traffic weight calculations."""
        assert deployment_service._calculate_traffic_weights(TrafficSplit.BLUE_100) == (100, 0)
        assert deployment_service._calculate_traffic_weights(TrafficSplit.BLUE_90_GREEN_10) == (90, 10)
        assert deployment_service._calculate_traffic_weights(TrafficSplit.BLUE_50_GREEN_50) == (50, 50)
        assert deployment_service._calculate_traffic_weights(TrafficSplit.BLUE_10_GREEN_90) == (10, 90)
        assert deployment_service._calculate_traffic_weights(TrafficSplit.GREEN_100) == (0, 100)

    def test_get_cloudwatch_metric_success(self, deployment_service):
        """Test successful CloudWatch metric retrieval."""
        mock_response = {
            'Datapoints': [
                {'Sum': 1000, 'Timestamp': datetime.now(timezone.utc)}
            ]
        }
        deployment_service.cloudwatch_client.get_metric_statistics.return_value = mock_response
        
        result = deployment_service._get_cloudwatch_metric(
            "AWS/SageMaker", "Invocations", "test-endpoint",
            datetime.now(timezone.utc), datetime.now(timezone.utc)
        )
        
        assert result == 1000.0

    def test_get_cloudwatch_metric_no_data(self, deployment_service):
        """Test CloudWatch metric retrieval with no data."""
        mock_response = {'Datapoints': []}
        deployment_service.cloudwatch_client.get_metric_statistics.return_value = mock_response
        
        result = deployment_service._get_cloudwatch_metric(
            "AWS/SageMaker", "Invocations", "test-endpoint",
            datetime.now(timezone.utc), datetime.now(timezone.utc)
        )
        
        assert result == 0.0

    def test_get_cloudwatch_metric_exception(self, deployment_service):
        """Test CloudWatch metric retrieval with exception."""
        deployment_service.cloudwatch_client.get_metric_statistics.side_effect = Exception("CloudWatch error")
        
        result = deployment_service._get_cloudwatch_metric(
            "AWS/SageMaker", "Invocations", "test-endpoint",
            datetime.now(timezone.utc), datetime.now(timezone.utc)
        )
        
        assert result == 0.0


class TestDeploymentRecord:
    """Test DeploymentRecord data model."""

    def test_deployment_record_creation(self):
        """Test DeploymentRecord creation with required fields."""
        deployment = DeploymentRecord(
            deployment_id="test-deployment",
            endpoint_name="test-endpoint",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            green_model_name="green-model",
            green_model_version="1.1.0",
            deployed_by="test-user"
        )
        
        assert deployment.deployment_id == "test-deployment"
        assert deployment.endpoint_name == "test-endpoint"
        assert deployment.blue_model_name == "blue-model"
        assert deployment.green_model_name == "green-model"
        assert deployment.deployed_by == "test-user"
        assert deployment.status == DeploymentStatus.PENDING
        assert deployment.current_traffic_split == TrafficSplit.BLUE_100

    def test_deployment_record_defaults(self):
        """Test DeploymentRecord default values."""
        deployment = DeploymentRecord(
            deployment_id="test-deployment",
            endpoint_name="test-endpoint",
            blue_model_name="blue-model",
            blue_model_version="1.0.0",
            green_model_name="green-model",
            green_model_version="1.1.0",
            deployed_by="test-user"
        )
        
        assert deployment.status == DeploymentStatus.PENDING
        assert deployment.current_traffic_split == TrafficSplit.BLUE_100
        assert deployment.completed_at is None
        assert deployment.rollback_reason is None
        assert deployment.metrics == []
        assert isinstance(deployment.started_at, datetime)


class TestDeploymentConfig:
    """Test DeploymentConfig data model."""

    def test_deployment_config_creation(self):
        """Test DeploymentConfig creation."""
        config = DeploymentConfig(
            endpoint_name="test-endpoint",
            blue_variant_name="blue",
            green_variant_name="green",
            instance_type="ml.m5.large",
            initial_instance_count=1,
            max_instance_count=3,
            min_instance_count=1,
            health_check_grace_period=300,
            deployment_timeout=1800,
            rollback_threshold_error_rate=0.05,
            rollback_threshold_latency_ms=1000,
            monitoring_window_minutes=10
        )
        
        assert config.endpoint_name == "test-endpoint"
        assert config.blue_variant_name == "blue"
        assert config.green_variant_name == "green"
        assert config.instance_type == "ml.m5.large"
        assert config.initial_instance_count == 1
        assert config.max_instance_count == 3
        assert config.min_instance_count == 1
        assert config.health_check_grace_period == 300
        assert config.deployment_timeout == 1800
        assert config.rollback_threshold_error_rate == 0.05
        assert config.rollback_threshold_latency_ms == 1000
        assert config.monitoring_window_minutes == 10

    def test_deployment_config_defaults(self):
        """Test DeploymentConfig default values."""
        config = DeploymentConfig(endpoint_name="test-endpoint")
        
        assert config.blue_variant_name == "blue"
        assert config.green_variant_name == "green"
        assert config.instance_type == "ml.m5.large"
        assert config.initial_instance_count == 1
        assert config.max_instance_count == 3
        assert config.min_instance_count == 1
        assert config.health_check_grace_period == 300
        assert config.deployment_timeout == 1800
        assert config.rollback_threshold_error_rate == 0.05
        assert config.rollback_threshold_latency_ms == 1000
        assert config.monitoring_window_minutes == 10


class TestDeploymentMetrics:
    """Test DeploymentMetrics data class."""

    def test_deployment_metrics_creation(self):
        """Test DeploymentMetrics creation."""
        metrics = DeploymentMetrics(
            request_count=1000,
            error_count=10,
            average_latency_ms=200.0,
            p95_latency_ms=400.0,
            p99_latency_ms=800.0,
            success_rate=0.99,
            timestamp=datetime.now(timezone.utc)
        )
        
        assert metrics.request_count == 1000
        assert metrics.error_count == 10
        assert metrics.average_latency_ms == 200.0
        assert metrics.p95_latency_ms == 400.0
        assert metrics.p99_latency_ms == 800.0
        assert metrics.success_rate == 0.99
        assert isinstance(metrics.timestamp, datetime)
