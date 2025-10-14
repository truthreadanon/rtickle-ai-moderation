"""
Challenger Model Service for AI moderation.

This service integrates with AWS SageMaker to provide custom-trained content
moderation capabilities as the challenger model in our A/B testing setup.
"""

import asyncio
import json
import time
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

import boto3
import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from pybreaker import CircuitBreaker
from botocore.exceptions import ClientError, BotoCoreError

from ..core.config import Settings, get_settings
from .champion_model import ModerationDecision, ContentType, ModerationResult

logger = structlog.get_logger(__name__)


class SageMakerModelStatus(str, Enum):
    """Status of SageMaker model endpoint."""
    CREATING = "Creating"
    IN_SERVICE = "InService"
    UPDATING = "Updating"
    FAILED = "Failed"
    DELETING = "Deleting"


@dataclass
class SageMakerPrediction:
    """Prediction result from SageMaker model."""
    prediction: float
    confidence: float
    model_version: str
    processing_time_ms: int
    metadata: Dict[str, Any]


class ChallengerModelService:
    """
    Service for content moderation using AWS SageMaker custom models.
    
    Provides challenger model capabilities with custom training and deployment.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.logger = logger.bind(service="challenger_model")
        
        # Initialize AWS clients
        self._sagemaker_client = None
        self._s3_client = None
        
        # Circuit breaker for SageMaker
        self._sagemaker_breaker = CircuitBreaker(
            fail_max=self.settings.circuit_breaker_failure_threshold,
            reset_timeout=self.settings.circuit_breaker_recovery_timeout
        )
        
        # Initialize clients
        self._initialize_clients()

    def _initialize_clients(self):
        """Initialize AWS clients."""
        try:
            if self.settings.aws_access_key_id and self.settings.aws_secret_access_key:
                # Initialize with explicit credentials
                session = boto3.Session(
                    aws_access_key_id=self.settings.aws_access_key_id,
                    aws_secret_access_key=self.settings.aws_secret_access_key,
                    region_name=self.settings.aws_region
                )
                self._sagemaker_client = session.client('sagemaker-runtime')
                self._s3_client = session.client('s3')
            else:
                # Use default credentials (IAM role, environment, etc.)
                self._sagemaker_client = boto3.client('sagemaker-runtime', region_name=self.settings.aws_region)
                self._s3_client = boto3.client('s3', region_name=self.settings.aws_region)
            
            self.logger.info("AWS clients initialized", region=self.settings.aws_region)
            
        except Exception as e:
            self.logger.error("Failed to initialize AWS clients", error=str(e))

    async def _invoke_sagemaker_endpoint(
        self, 
        text: str, 
        endpoint_name: str,
        content_type: ContentType = ContentType.TEXT
    ) -> SageMakerPrediction:
        """Invoke SageMaker endpoint for content moderation."""
        start_time = time.time()
        
        try:
            # Prepare the payload
            payload = {
                "text": text,
                "content_type": content_type.value,
                "timestamp": int(time.time())
            }
            
            # Convert to JSON
            payload_json = json.dumps(payload)
            
            # Invoke the endpoint
            response = self._sagemaker_client.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType='application/json',
                Body=payload_json
            )
            
            # Parse the response
            result = json.loads(response['Body'].read().decode('utf-8'))
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            return SageMakerPrediction(
                prediction=result.get('prediction', 0.0),
                confidence=result.get('confidence', 0.0),
                model_version=result.get('model_version', 'unknown'),
                processing_time_ms=processing_time_ms,
                metadata=result.get('metadata', {})
            )
            
        except Exception as e:
            self.logger.error("SageMaker endpoint invocation failed", error=str(e))
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((ClientError, BotoCoreError))
    )
    async def _moderate_with_sagemaker(
        self, 
        text: str, 
        content_type: ContentType = ContentType.TEXT
    ) -> ModerationResult:
        """Moderate content using SageMaker custom model."""
        if not self.settings.sagemaker_endpoint_name:
            raise ValueError("SageMaker endpoint name not configured")
        
        try:
            # Invoke SageMaker endpoint
            prediction = await self._invoke_sagemaker_endpoint(
                text, self.settings.sagemaker_endpoint_name, content_type
            )
            
            # Convert prediction to moderation decision
            decision, confidence, categories = self._interpret_prediction(prediction)
            
            # Generate reasoning
            reasoning = self._generate_sagemaker_reasoning(decision, prediction, categories)
            
            return ModerationResult(
                decision=decision,
                confidence=confidence,
                reasoning=reasoning,
                categories=categories,
                processing_time_ms=prediction.processing_time_ms,
                model_version=prediction.model_version,
                provider="sagemaker",
                metadata=prediction.metadata
            )
            
        except Exception as e:
            self.logger.error("SageMaker moderation failed", error=str(e))
            raise

    def _interpret_prediction(self, prediction: SageMakerPrediction) -> Tuple[ModerationDecision, float, List[str]]:
        """Interpret SageMaker prediction into moderation decision."""
        pred_value = prediction.prediction
        confidence = prediction.confidence
        
        # Define thresholds for decision making
        # These would typically be learned from training data
        reject_threshold = 0.8
        manual_review_threshold = 0.3
        
        # Determine decision based on prediction value
        if pred_value >= reject_threshold:
            decision = ModerationDecision.REJECTED
            categories = ["high_risk_content"]
        elif pred_value >= manual_review_threshold:
            decision = ModerationDecision.MANUAL_REVIEW
            categories = ["moderate_risk_content"]
        else:
            decision = ModerationDecision.APPROVED
            categories = ["low_risk_content"]
        
        # Adjust confidence based on prediction certainty
        final_confidence = min(confidence, 0.95)  # Cap at 95% to maintain some uncertainty
        
        return decision, final_confidence, categories

    def _generate_sagemaker_reasoning(
        self, 
        decision: ModerationDecision, 
        prediction: SageMakerPrediction, 
        categories: List[str]
    ) -> str:
        """Generate reasoning for SageMaker moderation results."""
        base_reasoning = f"Custom model prediction: {prediction.prediction:.3f}, confidence: {prediction.confidence:.3f}"
        
        if decision == ModerationDecision.APPROVED:
            return f"Content approved. {base_reasoning}"
        elif decision == ModerationDecision.REJECTED:
            return f"Content rejected due to high risk score. {base_reasoning}"
        else:
            return f"Content requires manual review due to moderate risk. {base_reasoning}"

    async def moderate_content(
        self, 
        text: str, 
        content_type: ContentType = ContentType.TEXT
    ) -> ModerationResult:
        """
        Moderate content using the challenger model (SageMaker).
        
        Args:
            text: Content to moderate
            content_type: Type of content
            
        Returns:
            ModerationResult with decision and metadata
        """
        self.logger.info(
            "Starting SageMaker content moderation",
            content_type=content_type,
            text_length=len(text),
            endpoint=self.settings.sagemaker_endpoint_name
        )
        
        try:
            result = await self._sagemaker_breaker.call_async(
                self._moderate_with_sagemaker, text, content_type
            )
            
            self.logger.info(
                "SageMaker moderation completed",
                decision=result.decision,
                confidence=result.confidence,
                processing_time_ms=result.processing_time_ms
            )
            
            return result
            
        except Exception as e:
            self.logger.error("SageMaker moderation failed", error=str(e))
            
            # Return safe default on failure
            return ModerationResult(
                decision=ModerationDecision.MANUAL_REVIEW,
                confidence=0.5,
                reasoning="SageMaker model failed, manual review required",
                categories=["model_failure"],
                processing_time_ms=0,
                model_version="unknown",
                provider="sagemaker",
                metadata={"error": str(e)}
            )

    async def get_endpoint_status(self, endpoint_name: Optional[str] = None) -> Dict[str, Any]:
        """Get the status of a SageMaker endpoint."""
        endpoint_name = endpoint_name or self.settings.sagemaker_endpoint_name
        
        if not endpoint_name:
            return {"status": "not_configured", "message": "No endpoint name provided"}
        
        try:
            response = self._sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
            
            return {
                "status": response['EndpointStatus'],
                "creation_time": response.get('CreationTime'),
                "last_modified_time": response.get('LastModifiedTime'),
                "endpoint_config_name": response.get('EndpointConfigName'),
                "production_variants": response.get('ProductionVariants', [])
            }
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'ValidationException':
                return {"status": "not_found", "message": f"Endpoint {endpoint_name} not found"}
            else:
                return {"status": "error", "message": str(e)}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    async def list_available_models(self) -> List[Dict[str, Any]]:
        """List available SageMaker models for moderation."""
        try:
            # List model packages
            response = self._sagemaker_client.list_model_packages(
                ModelPackageType='Versioned',
                ModelApprovalStatus='Approved'
            )
            
            models = []
            for package in response.get('ModelPackageSummaryList', []):
                if 'moderation' in package.get('ModelPackageDescription', '').lower():
                    models.append({
                        "model_package_arn": package['ModelPackageArn'],
                        "model_package_name": package['ModelPackageName'],
                        "model_package_version": package['ModelPackageVersion'],
                        "creation_time": package['CreationTime'],
                        "model_approval_status": package['ModelApprovalStatus']
                    })
            
            return models
            
        except Exception as e:
            self.logger.error("Failed to list SageMaker models", error=str(e))
            return []

    def is_healthy(self) -> bool:
        """Check if the service is healthy."""
        return (
            self._sagemaker_client is not None and 
            self.settings.sagemaker_endpoint_name is not None
        )

    async def health_check(self) -> Dict[str, Any]:
        """Perform a comprehensive health check."""
        health_status = {
            "service": "challenger_model",
            "healthy": False,
            "checks": {}
        }
        
        # Check AWS client initialization
        health_status["checks"]["aws_clients"] = {
            "sagemaker": self._sagemaker_client is not None,
            "s3": self._s3_client is not None
        }
        
        # Check endpoint configuration
        health_status["checks"]["endpoint_config"] = {
            "configured": self.settings.sagemaker_endpoint_name is not None,
            "endpoint_name": self.settings.sagemaker_endpoint_name
        }
        
        # Check endpoint status if configured
        if self.settings.sagemaker_endpoint_name:
            try:
                endpoint_status = await self.get_endpoint_status()
                health_status["checks"]["endpoint_status"] = endpoint_status
                
                if endpoint_status.get("status") == SageMakerModelStatus.IN_SERVICE:
                    health_status["healthy"] = True
                    
            except Exception as e:
                health_status["checks"]["endpoint_status"] = {
                    "status": "error",
                    "message": str(e)
                }
        
        return health_status
