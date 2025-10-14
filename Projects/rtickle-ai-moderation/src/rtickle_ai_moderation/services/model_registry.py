"""Model registry service for versioning and rollback management."""

import json
import logging
import os
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

import boto3
from botocore.exceptions import ClientError
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ModelStatus(str, Enum):
    """Model status enumeration."""
    TRAINING = "training"
    TRAINED = "trained"
    VALIDATED = "validated"
    DEPLOYED = "deployed"
    DEPRECATED = "deprecated"
    FAILED = "failed"


class ModelStage(str, Enum):
    """Model stage enumeration."""
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


@dataclass
class ModelMetrics:
    """Model performance metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_roc: Optional[float] = None
    confusion_matrix: Optional[Dict[str, Any]] = None
    training_time_seconds: Optional[float] = None
    inference_time_ms: Optional[float] = None


@dataclass
class ModelMetadata:
    """Model metadata."""
    model_name: str
    version: str
    description: str
    algorithm: str
    framework: str
    created_at: datetime
    created_by: str
    tags: Dict[str, str]
    hyperparameters: Dict[str, Any]
    training_data_path: str
    validation_data_path: str
    test_data_path: str
    metrics: ModelMetrics
    status: ModelStatus
    stage: ModelStage
    s3_model_path: str
    s3_artifacts_path: str


class ModelVersion(BaseModel):
    """Model version data model."""
    model_name: str = Field(..., description="Name of the model")
    version: str = Field(..., description="Version identifier")
    description: str = Field(..., description="Model description")
    algorithm: str = Field(..., description="Algorithm used")
    framework: str = Field(..., description="ML framework")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    created_by: str = Field(..., description="Creator identifier")
    tags: Dict[str, str] = Field(default_factory=dict)
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    training_data_path: str = Field(..., description="Path to training data")
    validation_data_path: str = Field(..., description="Path to validation data")
    test_data_path: str = Field(..., description="Path to test data")
    metrics: Dict[str, float] = Field(default_factory=dict)
    status: ModelStatus = Field(default=ModelStatus.TRAINING)
    stage: ModelStage = Field(default=ModelStage.NONE)
    s3_model_path: str = Field(..., description="S3 path to model artifacts")
    s3_artifacts_path: str = Field(..., description="S3 path to additional artifacts")


class ModelRegistryService:
    """
    Service for managing model versions, deployment, and rollback.
    
    This service provides comprehensive model lifecycle management including:
    - Model versioning and metadata tracking
    - Performance metrics storage and comparison
    - Model deployment and rollback capabilities
    - Stage management (Staging, Production, Archived)
    - Model approval workflows
    """

    def __init__(self, 
                 s3_bucket: str,
                 sagemaker_role_arn: str,
                 region: str = "us-east-1"):
        """
        Initialize the model registry service.
        
        Args:
            s3_bucket: S3 bucket for storing model artifacts
            sagemaker_role_arn: SageMaker execution role ARN
            region: AWS region
        """
        self.s3_bucket = s3_bucket
        self.sagemaker_role_arn = sagemaker_role_arn
        self.region = region
        
        # Initialize AWS clients
        self.s3_client = boto3.client('s3', region_name=region)
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        
        # Model registry storage paths
        self.registry_prefix = "model-registry"
        self.models_prefix = f"{self.registry_prefix}/models"
        self.versions_prefix = f"{self.registry_prefix}/versions"
        self.metrics_prefix = f"{self.registry_prefix}/metrics"
        
        logger.info(f"ModelRegistryService initialized with bucket: {s3_bucket}")

    def register_model(self, 
                      model_name: str,
                      version: str,
                      description: str,
                      algorithm: str,
                      framework: str,
                      created_by: str,
                      training_data_path: str,
                      validation_data_path: str,
                      test_data_path: str,
                      s3_model_path: str,
                      s3_artifacts_path: str,
                      tags: Optional[Dict[str, str]] = None,
                      hyperparameters: Optional[Dict[str, Any]] = None) -> ModelVersion:
        """
        Register a new model version in the registry.
        
        Args:
            model_name: Name of the model
            version: Version identifier
            description: Model description
            algorithm: Algorithm used
            framework: ML framework
            created_by: Creator identifier
            training_data_path: Path to training data
            validation_data_path: Path to validation data
            test_data_path: Path to test data
            s3_model_path: S3 path to model artifacts
            s3_artifacts_path: S3 path to additional artifacts
            tags: Optional tags
            hyperparameters: Optional hyperparameters
            
        Returns:
            ModelVersion: Registered model version
            
        Raises:
            ValueError: If model version already exists
        """
        logger.info(f"Registering model: {model_name} version: {version}")
        
        # Check if version already exists
        if self._model_version_exists(model_name, version):
            raise ValueError(f"Model {model_name} version {version} already exists")
        
        # Create model version
        model_version = ModelVersion(
            model_name=model_name,
            version=version,
            description=description,
            algorithm=algorithm,
            framework=framework,
            created_by=created_by,
            training_data_path=training_data_path,
            validation_data_path=validation_data_path,
            test_data_path=test_data_path,
            s3_model_path=s3_model_path,
            s3_artifacts_path=s3_artifacts_path,
            tags=tags or {},
            hyperparameters=hyperparameters or {},
            status=ModelStatus.TRAINING
        )
        
        # Save to S3
        self._save_model_version(model_version)
        
        logger.info(f"Successfully registered model: {model_name} version: {version}")
        return model_version

    def update_model_metrics(self, 
                           model_name: str,
                           version: str,
                           metrics: ModelMetrics) -> None:
        """
        Update model performance metrics.
        
        Args:
            model_name: Name of the model
            version: Version identifier
            metrics: Model performance metrics
        """
        logger.info(f"Updating metrics for model: {model_name} version: {version}")
        
        model_version = self.get_model_version(model_name, version)
        if not model_version:
            raise ValueError(f"Model {model_name} version {version} not found")
        
        # Update metrics
        model_version.metrics = asdict(metrics)
        model_version.status = ModelStatus.TRAINED
        
        # Save updated version
        self._save_model_version(model_version)
        
        logger.info(f"Successfully updated metrics for model: {model_name} version: {version}")

    def validate_model(self, 
                      model_name: str,
                      version: str,
                      validation_metrics: ModelMetrics,
                      min_accuracy_threshold: float = 0.8) -> bool:
        """
        Validate model against performance thresholds.
        
        Args:
            model_name: Name of the model
            version: Version identifier
            validation_metrics: Validation metrics
            min_accuracy_threshold: Minimum accuracy threshold
            
        Returns:
            bool: True if model passes validation
        """
        logger.info(f"Validating model: {model_name} version: {version}")
        
        model_version = self.get_model_version(model_name, version)
        if not model_version:
            raise ValueError(f"Model {model_name} version {version} not found")
        
        # Check accuracy threshold
        if validation_metrics.accuracy < min_accuracy_threshold:
            logger.warning(f"Model {model_name} version {version} failed validation: "
                          f"accuracy {validation_metrics.accuracy} < {min_accuracy_threshold}")
            model_version.status = ModelStatus.FAILED
            self._save_model_version(model_version)
            return False
        
        # Update status to validated
        model_version.status = ModelStatus.VALIDATED
        model_version.metrics.update(asdict(validation_metrics))
        self._save_model_version(model_version)
        
        logger.info(f"Model {model_name} version {version} passed validation")
        return True

    def promote_model(self, 
                     model_name: str,
                     version: str,
                     target_stage: ModelStage,
                     approved_by: str) -> None:
        """
        Promote model to a specific stage.
        
        Args:
            model_name: Name of the model
            version: Version identifier
            target_stage: Target stage (Staging, Production, Archived)
            approved_by: Approver identifier
        """
        logger.info(f"Promoting model: {model_name} version: {version} to {target_stage}")
        
        model_version = self.get_model_version(model_name, version)
        if not model_version:
            raise ValueError(f"Model {model_name} version {version} not found")
        
        # Validate model is ready for promotion
        if model_version.status != ModelStatus.VALIDATED:
            raise ValueError(f"Model {model_name} version {version} must be validated before promotion")
        
        # Update stage
        model_version.stage = target_stage
        model_version.tags.update({
            "promoted_by": approved_by,
            "promoted_at": datetime.now(timezone.utc).isoformat()
        })
        
        # If promoting to production, update status
        if target_stage == ModelStage.PRODUCTION:
            model_version.status = ModelStatus.DEPLOYED
        
        self._save_model_version(model_version)
        
        logger.info(f"Successfully promoted model: {model_name} version: {version} to {target_stage}")

    def deploy_model(self, 
                    model_name: str,
                    version: str,
                    endpoint_name: str,
                    instance_type: str = "ml.m5.large",
                    initial_instance_count: int = 1) -> str:
        """
        Deploy model to SageMaker endpoint.
        
        Args:
            model_name: Name of the model
            version: Version identifier
            endpoint_name: SageMaker endpoint name
            instance_type: Instance type for deployment
            initial_instance_count: Initial instance count
            
        Returns:
            str: SageMaker endpoint ARN
        """
        logger.info(f"Deploying model: {model_name} version: {version} to endpoint: {endpoint_name}")
        
        model_version = self.get_model_version(model_name, version)
        if not model_version:
            raise ValueError(f"Model {model_name} version {version} not found")
        
        # Validate model is ready for deployment
        if model_version.stage != ModelStage.STAGING and model_version.stage != ModelStage.PRODUCTION:
            raise ValueError(f"Model {model_name} version {version} must be in Staging or Production stage")
        
        try:
            # Create SageMaker model
            model_package_name = f"{model_name}-{version}"
            model_response = self.sagemaker_client.create_model(
                ModelName=model_package_name,
                PrimaryContainer={
                    "Image": self._get_container_image(model_version.framework),
                    "ModelDataUrl": model_version.s3_model_path,
                    "Environment": {
                        "SAGEMAKER_PROGRAM": "inference.py",
                        "SAGEMAKER_SUBMIT_DIRECTORY": model_version.s3_artifacts_path
                    }
                },
                ExecutionRoleArn=self.sagemaker_role_arn
            )
            
            # Create endpoint configuration
            endpoint_config_name = f"{endpoint_name}-config"
            endpoint_config_response = self.sagemaker_client.create_endpoint_configuration(
                EndpointConfigName=endpoint_config_name,
                ProductionVariants=[{
                    "VariantName": "primary",
                    "ModelName": model_package_name,
                    "InitialInstanceCount": initial_instance_count,
                    "InstanceType": instance_type,
                    "InitialVariantWeight": 100
                }]
            )
            
            # Create or update endpoint
            try:
                endpoint_response = self.sagemaker_client.create_endpoint(
                    EndpointName=endpoint_name,
                    EndpointConfigName=endpoint_config_name
                )
            except ClientError as e:
                if "ResourceInUse" in str(e):
                    # Update existing endpoint
                    endpoint_response = self.sagemaker_client.update_endpoint(
                        EndpointName=endpoint_name,
                        EndpointConfigName=endpoint_config_name
                    )
                else:
                    raise
            
            # Update model status
            model_version.status = ModelStatus.DEPLOYED
            model_version.tags.update({
                "endpoint_name": endpoint_name,
                "deployed_at": datetime.now(timezone.utc).isoformat()
            })
            self._save_model_version(model_version)
            
            logger.info(f"Successfully deployed model: {model_name} version: {version}")
            return endpoint_response["EndpointArn"]
            
        except ClientError as e:
            logger.error(f"Failed to deploy model: {e}")
            raise

    def rollback_model(self, 
                      model_name: str,
                      target_version: str,
                      endpoint_name: str,
                      rollback_reason: str,
                      rolled_back_by: str) -> None:
        """
        Rollback to a previous model version.
        
        Args:
            model_name: Name of the model
            target_version: Target version to rollback to
            endpoint_name: SageMaker endpoint name
            rollback_reason: Reason for rollback
            rolled_back_by: User who initiated rollback
        """
        logger.info(f"Rolling back model: {model_name} to version: {target_version}")
        
        target_model = self.get_model_version(model_name, target_version)
        if not target_model:
            raise ValueError(f"Target model {model_name} version {target_version} not found")
        
        # Validate target model is ready for deployment
        if target_model.stage != ModelStage.PRODUCTION:
            raise ValueError(f"Target model {model_name} version {target_version} must be in Production stage")
        
        try:
            # Deploy target version
            self.deploy_model(model_name, target_version, endpoint_name)
            
            # Update rollback metadata
            target_model.tags.update({
                "rollback_reason": rollback_reason,
                "rolled_back_by": rolled_back_by,
                "rolled_back_at": datetime.now(timezone.utc).isoformat()
            })
            self._save_model_version(target_model)
            
            logger.info(f"Successfully rolled back model: {model_name} to version: {target_version}")
            
        except Exception as e:
            logger.error(f"Failed to rollback model: {e}")
            raise

    def get_model_version(self, model_name: str, version: str) -> Optional[ModelVersion]:
        """
        Get a specific model version.
        
        Args:
            model_name: Name of the model
            version: Version identifier
            
        Returns:
            ModelVersion or None if not found
        """
        try:
            key = f"{self.versions_prefix}/{model_name}/{version}/metadata.json"
            response = self.s3_client.get_object(Bucket=self.s3_bucket, Key=key)
            data = json.loads(response['Body'].read().decode('utf-8'))
            return ModelVersion(**data)
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                return None
            raise

    def list_model_versions(self, model_name: str) -> List[ModelVersion]:
        """
        List all versions of a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            List of ModelVersion objects
        """
        versions = []
        try:
            prefix = f"{self.versions_prefix}/{model_name}/"
            response = self.s3_client.list_objects_v2(Bucket=self.s3_bucket, Prefix=prefix)
            
            for obj in response.get('Contents', []):
                if obj['Key'].endswith('/metadata.json'):
                    version_data = self.s3_client.get_object(
                        Bucket=self.s3_bucket, 
                        Key=obj['Key']
                    )
                    data = json.loads(version_data['Body'].read().decode('utf-8'))
                    versions.append(ModelVersion(**data))
            
            # Sort by creation date (newest first)
            versions.sort(key=lambda x: x.created_at, reverse=True)
            return versions
            
        except ClientError as e:
            logger.error(f"Failed to list model versions: {e}")
            return []

    def get_production_model(self, model_name: str) -> Optional[ModelVersion]:
        """
        Get the current production model version.
        
        Args:
            model_name: Name of the model
            
        Returns:
            ModelVersion or None if no production model
        """
        versions = self.list_model_versions(model_name)
        for version in versions:
            if version.stage == ModelStage.PRODUCTION and version.status == ModelStatus.DEPLOYED:
                return version
        return None

    def compare_models(self, 
                     model_name: str,
                     version1: str,
                     version2: str) -> Dict[str, Any]:
        """
        Compare two model versions.
        
        Args:
            model_name: Name of the model
            version1: First version to compare
            version2: Second version to compare
            
        Returns:
            Dictionary with comparison results
        """
        model1 = self.get_model_version(model_name, version1)
        model2 = self.get_model_version(model_name, version2)
        
        if not model1 or not model2:
            raise ValueError("One or both model versions not found")
        
        comparison = {
            "model_name": model_name,
            "version1": version1,
            "version2": version2,
            "metrics_comparison": {},
            "metadata_comparison": {
                "algorithm": {"v1": model1.algorithm, "v2": model2.algorithm},
                "framework": {"v1": model1.framework, "v2": model2.framework},
                "created_at": {"v1": model1.created_at.isoformat(), "v2": model2.created_at.isoformat()},
                "status": {"v1": model1.status.value, "v2": model2.status.value},
                "stage": {"v1": model1.stage.value, "v2": model2.stage.value}
            }
        }
        
        # Compare metrics
        for metric in model1.metrics:
            if metric in model2.metrics:
                v1_value = model1.metrics[metric]
                v2_value = model2.metrics[metric]
                comparison["metrics_comparison"][metric] = {
                    "v1": v1_value,
                    "v2": v2_value,
                    "improvement": v2_value - v1_value if isinstance(v1_value, (int, float)) else None
                }
        
        return comparison

    def _model_version_exists(self, model_name: str, version: str) -> bool:
        """Check if model version exists."""
        return self.get_model_version(model_name, version) is not None

    def _save_model_version(self, model_version: ModelVersion) -> None:
        """Save model version to S3."""
        key = f"{self.versions_prefix}/{model_version.model_name}/{model_version.version}/metadata.json"
        data = model_version.model_dump_json(indent=2)
        
        self.s3_client.put_object(
            Bucket=self.s3_bucket,
            Key=key,
            Body=data,
            ContentType='application/json'
        )

    def _get_container_image(self, framework: str) -> str:
        """Get SageMaker container image for framework."""
        images = {
            "pytorch": "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-inference:1.12.1-cpu-py38",
            "tensorflow": "763104351884.dkr.ecr.us-east-1.amazonaws.com/tensorflow-inference:2.8.0-cpu",
            "sklearn": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:0.23-1-cpu-py3"
        }
        return images.get(framework.lower(), images["sklearn"])
