"""Blue-green deployment service for model updates."""

import json
import logging
import time
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import boto3
from botocore.exceptions import ClientError
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class DeploymentStatus(str, Enum):
    """Deployment status enumeration."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class TrafficSplit(str, Enum):
    """Traffic split enumeration."""
    BLUE_100 = "blue_100"
    BLUE_90_GREEN_10 = "blue_90_green_10"
    BLUE_50_GREEN_50 = "blue_50_green_50"
    BLUE_10_GREEN_90 = "blue_10_green_90"
    GREEN_100 = "green_100"


@dataclass
class DeploymentMetrics:
    """Deployment metrics."""
    request_count: int
    error_count: int
    average_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    success_rate: float
    timestamp: datetime


class DeploymentConfig(BaseModel):
    """Deployment configuration."""
    endpoint_name: str = Field(..., description="SageMaker endpoint name")
    blue_variant_name: str = Field(default="blue", description="Blue variant name")
    green_variant_name: str = Field(default="green", description="Green variant name")
    instance_type: str = Field(default="ml.m5.large", description="Instance type")
    initial_instance_count: int = Field(default=1, description="Initial instance count")
    max_instance_count: int = Field(default=3, description="Maximum instance count")
    min_instance_count: int = Field(default=1, description="Minimum instance count")
    health_check_grace_period: int = Field(default=300, description="Health check grace period in seconds")
    deployment_timeout: int = Field(default=1800, description="Deployment timeout in seconds")
    rollback_threshold_error_rate: float = Field(default=0.05, description="Error rate threshold for rollback")
    rollback_threshold_latency_ms: float = Field(default=1000, description="Latency threshold for rollback")
    monitoring_window_minutes: int = Field(default=10, description="Monitoring window in minutes")


class DeploymentRecord(BaseModel):
    """Deployment record."""
    deployment_id: str = Field(..., description="Unique deployment identifier")
    endpoint_name: str = Field(..., description="SageMaker endpoint name")
    blue_model_name: str = Field(..., description="Blue model name")
    blue_model_version: str = Field(..., description="Blue model version")
    green_model_name: str = Field(..., description="Green model name")
    green_model_version: str = Field(..., description="Green model version")
    blue_variant_name: str = Field(default="blue", description="Blue variant name")
    green_variant_name: str = Field(default="green", description="Green variant name")
    current_traffic_split: TrafficSplit = Field(default=TrafficSplit.BLUE_100)
    status: DeploymentStatus = Field(default=DeploymentStatus.PENDING)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = Field(default=None)
    deployed_by: str = Field(..., description="User who initiated deployment")
    rollback_reason: Optional[str] = Field(default=None)
    tags: Optional[Dict[str, str]] = Field(default_factory=dict)
    metrics: List[DeploymentMetrics] = Field(default_factory=list)


class BlueGreenDeploymentService:
    """
    Service for managing blue-green deployments of ML models.
    
    This service provides:
    - Blue-green deployment orchestration
    - Traffic splitting and gradual rollout
    - Health monitoring and automatic rollback
    - Deployment history and metrics tracking
    - Canary deployment support
    """

    def __init__(self, 
                 s3_bucket: str,
                 sagemaker_role_arn: str,
                 region: str = "us-east-1"):
        """
        Initialize the blue-green deployment service.
        
        Args:
            s3_bucket: S3 bucket for storing deployment records
            sagemaker_role_arn: SageMaker execution role ARN
            region: AWS region
        """
        self.s3_bucket = s3_bucket
        self.sagemaker_role_arn = sagemaker_role_arn
        self.region = region
        
        # Initialize AWS clients
        self.s3_client = boto3.client('s3', region_name=region)
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        self.cloudwatch_client = boto3.client('cloudwatch', region_name=region)
        
        # Deployment storage paths
        self.deployments_prefix = "deployments"
        self.metrics_prefix = "deployment-metrics"
        
        logger.info(f"BlueGreenDeploymentService initialized with bucket: {s3_bucket}")

    def deploy_green_model(self, 
                          endpoint_name: str,
                          green_model_name: str,
                          green_model_version: str,
                          blue_model_name: str,
                          blue_model_version: str,
                          deployed_by: str,
                          config: Optional[DeploymentConfig] = None) -> str:
        """
        Deploy green model alongside blue model.
        
        Args:
            endpoint_name: SageMaker endpoint name
            green_model_name: Green model name
            green_model_version: Green model version
            blue_model_name: Blue model name
            blue_model_version: Blue model version
            deployed_by: User who initiated deployment
            config: Optional deployment configuration
            
        Returns:
            str: Deployment ID
        """
        deployment_id = f"{endpoint_name}-{int(time.time())}"
        logger.info(f"Starting blue-green deployment: {deployment_id}")
        
        if config is None:
            config = DeploymentConfig(endpoint_name=endpoint_name)
        
        # Create deployment record
        deployment = DeploymentRecord(
            deployment_id=deployment_id,
            endpoint_name=endpoint_name,
            blue_model_name=blue_model_name,
            blue_model_version=blue_model_version,
            green_model_name=green_model_name,
            green_model_version=green_model_version,
            deployed_by=deployed_by,
            status=DeploymentStatus.IN_PROGRESS
        )
        
        try:
            # Check if endpoint exists
            endpoint_exists = self._endpoint_exists(endpoint_name)
            
            if endpoint_exists:
                # Update existing endpoint with green variant
                self._update_endpoint_with_green_variant(
                    endpoint_name, green_model_name, green_model_version, config
                )
            else:
                # Create new endpoint with both variants
                self._create_endpoint_with_both_variants(
                    endpoint_name, blue_model_name, blue_model_version,
                    green_model_name, green_model_version, config
                )
            
            # Save deployment record
            self._save_deployment_record(deployment)
            
            # Wait for endpoint to be ready
            self._wait_for_endpoint_ready(endpoint_name, config.deployment_timeout)
            
            # Update deployment status
            deployment.status = DeploymentStatus.COMPLETED
            deployment.completed_at = datetime.now(timezone.utc)
            self._save_deployment_record(deployment)
            
            logger.info(f"Blue-green deployment completed: {deployment_id}")
            return deployment_id
            
        except Exception as e:
            logger.error(f"Blue-green deployment failed: {e}")
            deployment.status = DeploymentStatus.FAILED
            deployment.completed_at = datetime.now(timezone.utc)
            self._save_deployment_record(deployment)
            raise

    def update_traffic_split(self, 
                           deployment_id: str,
                           traffic_split: TrafficSplit) -> None:
        """
        Update traffic split between blue and green variants.
        
        Args:
            deployment_id: Deployment identifier
            traffic_split: New traffic split configuration
        """
        logger.info(f"Updating traffic split for deployment: {deployment_id} to {traffic_split}")
        
        deployment = self.get_deployment_record(deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        if deployment.status != DeploymentStatus.COMPLETED:
            raise ValueError(f"Deployment {deployment_id} is not completed")
        
        try:
            # Get current endpoint configuration
            endpoint_config = self.sagemaker_client.describe_endpoint_config(
                EndpointConfigName=f"{deployment.endpoint_name}-config"
            )
            
            # Calculate new traffic weights
            blue_weight, green_weight = self._calculate_traffic_weights(traffic_split)
            
            # Update production variants
            production_variants = endpoint_config['ProductionVariants']
            for variant in production_variants:
                if variant['VariantName'] == deployment.blue_variant_name:
                    variant['InitialVariantWeight'] = blue_weight
                elif variant['VariantName'] == deployment.green_variant_name:
                    variant['InitialVariantWeight'] = green_weight
            
            # Create new endpoint configuration
            new_config_name = f"{deployment.endpoint_name}-config-{int(time.time())}"
            self.sagemaker_client.create_endpoint_configuration(
                EndpointConfigName=new_config_name,
                ProductionVariants=production_variants
            )
            
            # Update endpoint
            self.sagemaker_client.update_endpoint(
                EndpointName=deployment.endpoint_name,
                EndpointConfigName=new_config_name
            )
            
            # Update deployment record
            deployment.current_traffic_split = traffic_split
            self._save_deployment_record(deployment)
            
            logger.info(f"Traffic split updated for deployment: {deployment_id}")
            
        except Exception as e:
            logger.error(f"Failed to update traffic split: {e}")
            raise

    def promote_green_to_blue(self, deployment_id: str, promoted_by: str) -> None:
        """
        Promote green model to become the new blue model.
        
        Args:
            deployment_id: Deployment identifier
            promoted_by: User who promoted the model
        """
        logger.info(f"Promoting green to blue for deployment: {deployment_id}")
        
        deployment = self.get_deployment_record(deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        if deployment.current_traffic_split != TrafficSplit.GREEN_100:
            raise ValueError("Green model must receive 100% traffic before promotion")
        
        try:
            # Get current endpoint configuration
            endpoint_config = self.sagemaker_client.describe_endpoint_config(
                EndpointConfigName=f"{deployment.endpoint_name}-config"
            )
            
            # Update variants to make green the primary (blue) variant
            production_variants = endpoint_config['ProductionVariants']
            for variant in production_variants:
                if variant['VariantName'] == deployment.green_variant_name:
                    variant['VariantName'] = deployment.blue_variant_name
                    variant['InitialVariantWeight'] = 100
                elif variant['VariantName'] == deployment.blue_variant_name:
                    variant['InitialVariantWeight'] = 0
            
            # Create new endpoint configuration
            new_config_name = f"{deployment.endpoint_name}-config-{int(time.time())}"
            self.sagemaker_client.create_endpoint_configuration(
                EndpointConfigName=new_config_name,
                ProductionVariants=production_variants
            )
            
            # Update endpoint
            self.sagemaker_client.update_endpoint(
                EndpointName=deployment.endpoint_name,
                EndpointConfigName=new_config_name
            )
            
            # Update deployment record
            deployment.blue_model_name = deployment.green_model_name
            deployment.blue_model_version = deployment.green_model_version
            deployment.current_traffic_split = TrafficSplit.BLUE_100
            deployment.tags = deployment.tags or {}
            deployment.tags.update({
                "promoted_by": promoted_by,
                "promoted_at": datetime.now(timezone.utc).isoformat()
            })
            self._save_deployment_record(deployment)
            
            logger.info(f"Green model promoted to blue for deployment: {deployment_id}")
            
        except Exception as e:
            logger.error(f"Failed to promote green to blue: {e}")
            raise

    def rollback_to_blue(self, 
                        deployment_id: str,
                        rollback_reason: str,
                        rolled_back_by: str) -> None:
        """
        Rollback to blue model (100% traffic).
        
        Args:
            deployment_id: Deployment identifier
            rollback_reason: Reason for rollback
            rolled_back_by: User who initiated rollback
        """
        logger.info(f"Rolling back to blue for deployment: {deployment_id}")
        
        deployment = self.get_deployment_record(deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        try:
            # Update traffic split to 100% blue
            self.update_traffic_split(deployment_id, TrafficSplit.BLUE_100)
            
            # Update deployment record
            deployment.status = DeploymentStatus.ROLLED_BACK
            deployment.rollback_reason = rollback_reason
            deployment.tags = deployment.tags or {}
            deployment.tags.update({
                "rolled_back_by": rolled_back_by,
                "rolled_back_at": datetime.now(timezone.utc).isoformat(),
                "rollback_reason": rollback_reason
            })
            self._save_deployment_record(deployment)
            
            logger.info(f"Rolled back to blue for deployment: {deployment_id}")
            
        except Exception as e:
            logger.error(f"Failed to rollback to blue: {e}")
            raise

    def monitor_deployment_health(self, deployment_id: str) -> Dict[str, Any]:
        """
        Monitor deployment health and return metrics.
        
        Args:
            deployment_id: Deployment identifier
            
        Returns:
            Dict containing health metrics
        """
        deployment = self.get_deployment_record(deployment_id)
        if not deployment:
            raise ValueError(f"Deployment {deployment_id} not found")
        
        try:
            # Get CloudWatch metrics
            end_time = datetime.now(timezone.utc)
            start_time = end_time - timedelta(minutes=10)  # Last 10 minutes
            
            # Get request count
            request_count = self._get_cloudwatch_metric(
                "AWS/SageMaker", "Invocations",
                deployment.endpoint_name, start_time, end_time
            )
            
            # Get error count
            error_count = self._get_cloudwatch_metric(
                "AWS/SageMaker", "ModelLatency",
                deployment.endpoint_name, start_time, end_time
            )
            
            # Get latency metrics
            latency_avg = self._get_cloudwatch_metric(
                "AWS/SageMaker", "ModelLatency",
                deployment.endpoint_name, start_time, end_time, "Average"
            )
            
            latency_p95 = self._get_cloudwatch_metric(
                "AWS/SageMaker", "ModelLatency",
                deployment.endpoint_name, start_time, end_time, "p95"
            )
            
            latency_p99 = self._get_cloudwatch_metric(
                "AWS/SageMaker", "ModelLatency",
                deployment.endpoint_name, start_time, end_time, "p99"
            )
            
            # Calculate success rate
            success_rate = 1.0 - (error_count / max(request_count, 1))
            
            # Create metrics
            metrics = DeploymentMetrics(
                request_count=int(request_count),
                error_count=int(error_count),
                average_latency_ms=float(latency_avg),
                p95_latency_ms=float(latency_p95),
                p99_latency_ms=float(latency_p99),
                success_rate=float(success_rate),
                timestamp=datetime.now(timezone.utc)
            )
            
            # Update deployment record
            deployment.metrics.append(metrics)
            self._save_deployment_record(deployment)
            
            return {
                "deployment_id": deployment_id,
                "endpoint_name": deployment.endpoint_name,
                "current_traffic_split": deployment.current_traffic_split.value,
                "metrics": {
                    "request_count": metrics.request_count,
                    "error_count": metrics.error_count,
                    "average_latency_ms": metrics.average_latency_ms,
                    "p95_latency_ms": metrics.p95_latency_ms,
                    "p99_latency_ms": metrics.p99_latency_ms,
                    "success_rate": metrics.success_rate,
                    "timestamp": metrics.timestamp.isoformat()
                }
            }
            
        except Exception as e:
            logger.error(f"Failed to monitor deployment health: {e}")
            raise

    def check_rollback_conditions(self, 
                                 deployment_id: str,
                                 config: DeploymentConfig) -> Tuple[bool, Optional[str]]:
        """
        Check if deployment should be rolled back based on metrics.
        
        Args:
            deployment_id: Deployment identifier
            config: Deployment configuration with thresholds
            
        Returns:
            Tuple of (should_rollback, reason)
        """
        deployment = self.get_deployment_record(deployment_id)
        if not deployment:
            return False, "Deployment not found"
        
        if not deployment.metrics:
            return False, "No metrics available"
        
        # Get latest metrics
        latest_metrics = deployment.metrics[-1]
        
        # Check error rate threshold
        if latest_metrics.success_rate < (1.0 - config.rollback_threshold_error_rate):
            return True, f"Error rate too high: {1.0 - latest_metrics.success_rate:.2%}"
        
        # Check latency threshold
        if latest_metrics.p95_latency_ms > config.rollback_threshold_latency_ms:
            return True, f"Latency too high: {latest_metrics.p95_latency_ms:.2f}ms"
        
        return False, None

    def get_deployment_record(self, deployment_id: str) -> Optional[DeploymentRecord]:
        """
        Get deployment record by ID.
        
        Args:
            deployment_id: Deployment identifier
            
        Returns:
            DeploymentRecord or None if not found
        """
        try:
            key = f"{self.deployments_prefix}/{deployment_id}/deployment.json"
            response = self.s3_client.get_object(Bucket=self.s3_bucket, Key=key)
            data = json.loads(response['Body'].read().decode('utf-8'))
            return DeploymentRecord(**data)
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                return None
            raise

    def list_deployments(self, endpoint_name: Optional[str] = None) -> List[DeploymentRecord]:
        """
        List deployment records.
        
        Args:
            endpoint_name: Optional endpoint name filter
            
        Returns:
            List of DeploymentRecord objects
        """
        deployments = []
        try:
            prefix = f"{self.deployments_prefix}/"
            response = self.s3_client.list_objects_v2(Bucket=self.s3_bucket, Prefix=prefix)
            
            for obj in response.get('Contents', []):
                if obj['Key'].endswith('/deployment.json'):
                    deployment_data = self.s3_client.get_object(
                        Bucket=self.s3_bucket, 
                        Key=obj['Key']
                    )
                    data = json.loads(deployment_data['Body'].read().decode('utf-8'))
                    deployment = DeploymentRecord(**data)
                    
                    if endpoint_name is None or deployment.endpoint_name == endpoint_name:
                        deployments.append(deployment)
            
            # Sort by start time (newest first)
            deployments.sort(key=lambda x: x.started_at, reverse=True)
            return deployments
            
        except ClientError as e:
            logger.error(f"Failed to list deployments: {e}")
            return []

    def _endpoint_exists(self, endpoint_name: str) -> bool:
        """Check if SageMaker endpoint exists."""
        try:
            self.sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == 'ValidationException':
                return False
            raise

    def _update_endpoint_with_green_variant(self, 
                                          endpoint_name: str,
                                          green_model_name: str,
                                          green_model_version: str,
                                          config: DeploymentConfig) -> None:
        """Update existing endpoint with green variant."""
        # Get current endpoint configuration
        endpoint_config = self.sagemaker_client.describe_endpoint_config(
            EndpointConfigName=f"{endpoint_name}-config"
        )
        
        # Add green variant
        production_variants = endpoint_config['ProductionVariants']
        green_variant = {
            "VariantName": config.green_variant_name,
            "ModelName": f"{green_model_name}-{green_model_version}",
            "InitialInstanceCount": config.initial_instance_count,
            "InstanceType": config.instance_type,
            "InitialVariantWeight": 0  # Start with 0% traffic
        }
        production_variants.append(green_variant)
        
        # Create new endpoint configuration
        new_config_name = f"{endpoint_name}-config-{int(time.time())}"
        self.sagemaker_client.create_endpoint_configuration(
            EndpointConfigName=new_config_name,
            ProductionVariants=production_variants
        )
        
        # Update endpoint
        self.sagemaker_client.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=new_config_name
        )

    def _create_endpoint_with_both_variants(self, 
                                          endpoint_name: str,
                                          blue_model_name: str,
                                          blue_model_version: str,
                                          green_model_name: str,
                                          green_model_version: str,
                                          config: DeploymentConfig) -> None:
        """Create new endpoint with both blue and green variants."""
        production_variants = [
            {
                "VariantName": config.blue_variant_name,
                "ModelName": f"{blue_model_name}-{blue_model_version}",
                "InitialInstanceCount": config.initial_instance_count,
                "InstanceType": config.instance_type,
                "InitialVariantWeight": 100  # Start with 100% traffic
            },
            {
                "VariantName": config.green_variant_name,
                "ModelName": f"{green_model_name}-{green_model_version}",
                "InitialInstanceCount": config.initial_instance_count,
                "InstanceType": config.instance_type,
                "InitialVariantWeight": 0  # Start with 0% traffic
            }
        ]
        
        # Create endpoint configuration
        endpoint_config_name = f"{endpoint_name}-config"
        self.sagemaker_client.create_endpoint_configuration(
            EndpointConfigName=endpoint_config_name,
            ProductionVariants=production_variants
        )
        
        # Create endpoint
        self.sagemaker_client.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name
        )

    def _wait_for_endpoint_ready(self, endpoint_name: str, timeout: int) -> None:
        """Wait for endpoint to be ready."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = self.sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
                if response['EndpointStatus'] == 'InService':
                    return
                elif response['EndpointStatus'] == 'Failed':
                    raise Exception(f"Endpoint {endpoint_name} failed to deploy")
            except ClientError as e:
                if e.response['Error']['Code'] != 'ValidationException':
                    raise
            
            time.sleep(30)  # Wait 30 seconds before checking again
        
        raise Exception(f"Endpoint {endpoint_name} did not become ready within {timeout} seconds")

    def _calculate_traffic_weights(self, traffic_split: TrafficSplit) -> Tuple[int, int]:
        """Calculate traffic weights for blue and green variants."""
        weights = {
            TrafficSplit.BLUE_100: (100, 0),
            TrafficSplit.BLUE_90_GREEN_10: (90, 10),
            TrafficSplit.BLUE_50_GREEN_50: (50, 50),
            TrafficSplit.BLUE_10_GREEN_90: (10, 90),
            TrafficSplit.GREEN_100: (0, 100)
        }
        return weights[traffic_split]

    def _get_cloudwatch_metric(self, 
                              namespace: str,
                              metric_name: str,
                              endpoint_name: str,
                              start_time: datetime,
                              end_time: datetime,
                              statistic: str = "Sum") -> float:
        """Get CloudWatch metric value."""
        try:
            response = self.cloudwatch_client.get_metric_statistics(
                Namespace=namespace,
                MetricName=metric_name,
                Dimensions=[
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                StartTime=start_time,
                EndTime=end_time,
                Period=300,  # 5 minutes
                Statistics=[statistic]
            )
            
            if response['Datapoints']:
                return response['Datapoints'][-1][statistic]
            return 0.0
            
        except Exception as e:
            logger.warning(f"Failed to get CloudWatch metric: {e}")
            return 0.0

    def _save_deployment_record(self, deployment: DeploymentRecord) -> None:
        """Save deployment record to S3."""
        key = f"{self.deployments_prefix}/{deployment.deployment_id}/deployment.json"
        data = deployment.model_dump_json(indent=2)
        
        self.s3_client.put_object(
            Bucket=self.s3_bucket,
            Key=key,
            Body=data,
            ContentType='application/json'
        )
