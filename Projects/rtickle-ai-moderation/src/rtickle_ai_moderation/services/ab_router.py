"""
A/B Test Router for AI moderation.

This service implements deterministic routing between champion and challenger models
for A/B testing content moderation capabilities.
"""

import hashlib
import time
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

from ..core.config import Settings, get_settings
from .champion_model import ChampionModelService, ModerationResult, ContentType, ModerationDecision
from .challenger_model import ChallengerModelService

logger = structlog.get_logger(__name__)


class ModelType(str, Enum):
    """Enumeration of model types."""
    CHAMPION = "champion"
    CHALLENGER = "challenger"


class RoutingStrategy(str, Enum):
    """Enumeration of routing strategies."""
    DETERMINISTIC = "deterministic"  # Hash-based routing
    RANDOM = "random"  # Random routing
    WEIGHTED = "weighted"  # Weighted random routing


@dataclass
class RoutingDecision:
    """Decision about which model to route to."""
    model_type: ModelType
    routing_strategy: RoutingStrategy
    routing_key: str
    confidence: float
    metadata: Dict[str, Any]


@dataclass
class ABTestResult:
    """Result of A/B test with both models."""
    champion_result: Optional[ModerationResult]
    challenger_result: Optional[ModerationResult]
    routing_decision: RoutingDecision
    comparison_metrics: Dict[str, Any]
    processing_time_ms: int


class ModerationRequest(BaseModel):
    """Request for content moderation."""
    text: str = Field(..., min_length=1, description="Content to moderate")
    user_id: Optional[str] = Field(None, description="User ID for deterministic routing")
    community_id: Optional[str] = Field(None, description="Community ID")
    content_type: ContentType = Field(ContentType.TEXT, description="Type of content")
    request_id: Optional[str] = Field(None, description="Unique request ID")
    force_model: Optional[ModelType] = Field(None, description="Force specific model (for testing)")


class ABTestRouter:
    """
    Router for A/B testing between champion and challenger models.
    
    Implements deterministic routing based on user ID to ensure consistent
    user experience while allowing for proper A/B testing.
    """

    def __init__(
        self, 
        champion_service: Optional[ChampionModelService] = None,
        challenger_service: Optional[ChallengerModelService] = None,
        settings: Optional[Settings] = None
    ):
        self.settings = settings or get_settings()
        self.logger = logger.bind(service="ab_router")
        
        # Initialize model services
        self.champion_service = champion_service or ChampionModelService(self.settings)
        self.challenger_service = challenger_service or ChallengerModelService(self.settings)
        
        # Routing configuration
        self.champion_weight = self.settings.champion_weight
        self.challenger_weight = self.settings.challenger_weight
        
        # Validate weights
        if self.champion_weight + self.challenger_weight != 100:
            raise ValueError("Champion and challenger weights must sum to 100")
        
        self.logger.info(
            "AB Test Router initialized",
            champion_weight=self.champion_weight,
            challenger_weight=self.challenger_weight
        )

    def _generate_routing_key(self, user_id: Optional[str], community_id: Optional[str]) -> str:
        """Generate a deterministic routing key."""
        # Use user_id if available, otherwise fall back to community_id
        primary_key = user_id or community_id or "anonymous"
        
        # Add timestamp for additional entropy (optional)
        # timestamp = str(int(time.time() // 3600))  # Hour-based timestamp
        # return f"{primary_key}:{timestamp}"
        
        return primary_key

    def _deterministic_routing(self, routing_key: str) -> ModelType:
        """Perform deterministic routing based on hash of routing key."""
        # Create hash of routing key
        hash_value = hashlib.md5(routing_key.encode()).hexdigest()
        
        # Convert first 8 characters to integer
        hash_int = int(hash_value[:8], 16)
        
        # Use modulo to determine routing
        routing_value = hash_int % 100
        
        if routing_value < self.champion_weight:
            return ModelType.CHAMPION
        else:
            return ModelType.CHALLENGER

    def _calculate_routing_confidence(self, routing_key: str) -> float:
        """Calculate confidence in routing decision."""
        # For deterministic routing, confidence is always high
        return 0.95

    def route_request(self, request: ModerationRequest) -> RoutingDecision:
        """
        Route a moderation request to the appropriate model.
        
        Args:
            request: Moderation request
            
        Returns:
            RoutingDecision with model type and metadata
        """
        # Force specific model if requested (for testing)
        if request.force_model:
            return RoutingDecision(
                model_type=request.force_model,
                routing_strategy=RoutingStrategy.DETERMINISTIC,
                routing_key="forced",
                confidence=1.0,
                metadata={"forced": True, "reason": "explicit_override"}
            )
        
        # Generate routing key
        routing_key = self._generate_routing_key(request.user_id, request.community_id)
        
        # Perform deterministic routing
        model_type = self._deterministic_routing(routing_key)
        confidence = self._calculate_routing_confidence(routing_key)
        
        return RoutingDecision(
            model_type=model_type,
            routing_strategy=RoutingStrategy.DETERMINISTIC,
            routing_key=routing_key,
            confidence=confidence,
            metadata={
                "user_id": request.user_id,
                "community_id": request.community_id,
                "champion_weight": self.champion_weight,
                "challenger_weight": self.challenger_weight
            }
        )

    async def moderate_content(self, request: ModerationRequest) -> ModerationResult:
        """
        Moderate content using the routed model.
        
        Args:
            request: Moderation request
            
        Returns:
            ModerationResult from the selected model
        """
        start_time = time.time()
        
        # Route the request
        routing_decision = self.route_request(request)
        
        self.logger.info(
            "Routing moderation request",
            request_id=request.request_id,
            model_type=routing_decision.model_type,
            routing_key=routing_decision.routing_key,
            user_id=request.user_id
        )
        
        try:
            # Route to appropriate model
            if routing_decision.model_type == ModelType.CHAMPION:
                result = await self.champion_service.moderate_content(
                    request.text, request.content_type
                )
            else:
                result = await self.challenger_service.moderate_content(
                    request.text, request.content_type
                )
            
            # Add routing metadata to result
            result.metadata.update({
                "routing_decision": routing_decision.model_type,
                "routing_strategy": routing_decision.routing_strategy,
                "routing_key": routing_decision.routing_key,
                "routing_confidence": routing_decision.confidence
            })
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            result.processing_time_ms = processing_time_ms
            
            self.logger.info(
                "Moderation completed",
                request_id=request.request_id,
                model_type=routing_decision.model_type,
                decision=result.decision,
                confidence=result.confidence,
                processing_time_ms=processing_time_ms
            )
            
            return result
            
        except Exception as e:
            self.logger.error(
                "Moderation failed",
                request_id=request.request_id,
                model_type=routing_decision.model_type,
                error=str(e)
            )
            
            # Return safe default on failure
            return ModerationResult(
                decision=ModerationDecision.MANUAL_REVIEW,
                confidence=0.5,
                reasoning="Model failed, manual review required",
                categories=["model_failure"],
                processing_time_ms=int((time.time() - start_time) * 1000),
                model_version="unknown",
                provider=routing_decision.model_type,
                metadata={
                    "routing_decision": routing_decision.model_type,
                    "error": str(e)
                }
            )

    async def run_ab_test(self, request: ModerationRequest) -> ABTestResult:
        """
        Run A/B test by calling both models and comparing results.
        
        Args:
            request: Moderation request
            
        Returns:
            ABTestResult with both model results and comparison
        """
        start_time = time.time()
        
        self.logger.info(
            "Running A/B test",
            request_id=request.request_id,
            user_id=request.user_id
        )
        
        # Run both models in parallel
        champion_task = self.champion_service.moderate_content(
            request.text, request.content_type
        )
        challenger_task = self.challenger_service.moderate_content(
            request.text, request.content_type
        )
        
        try:
            champion_result, challenger_result = await asyncio.gather(
                champion_task, challenger_task, return_exceptions=True
            )
            
            # Handle exceptions
            if isinstance(champion_result, Exception):
                self.logger.error("Champion model failed", error=str(champion_result))
                champion_result = None
            
            if isinstance(challenger_result, Exception):
                self.logger.error("Challenger model failed", error=str(challenger_result))
                challenger_result = None
            
            # Generate routing decision
            routing_decision = self.route_request(request)
            
            # Calculate comparison metrics
            comparison_metrics = self._calculate_comparison_metrics(
                champion_result, challenger_result
            )
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            result = ABTestResult(
                champion_result=champion_result,
                challenger_result=challenger_result,
                routing_decision=routing_decision,
                comparison_metrics=comparison_metrics,
                processing_time_ms=processing_time_ms
            )
            
            self.logger.info(
                "A/B test completed",
                request_id=request.request_id,
                champion_decision=champion_result.decision if champion_result else None,
                challenger_decision=challenger_result.decision if challenger_result else None,
                processing_time_ms=processing_time_ms
            )
            
            return result
            
        except Exception as e:
            self.logger.error("A/B test failed", error=str(e))
            
            # Return partial result
            return ABTestResult(
                champion_result=None,
                challenger_result=None,
                routing_decision=self.route_request(request),
                comparison_metrics={"error": str(e)},
                processing_time_ms=int((time.time() - start_time) * 1000)
            )

    def _calculate_comparison_metrics(
        self, 
        champion_result: Optional[ModerationResult], 
        challenger_result: Optional[ModerationResult]
    ) -> Dict[str, Any]:
        """Calculate comparison metrics between model results."""
        metrics = {
            "champion_available": champion_result is not None,
            "challenger_available": challenger_result is not None,
            "both_available": champion_result is not None and challenger_result is not None
        }
        
        if champion_result and challenger_result:
            # Decision agreement
            metrics["decision_agreement"] = champion_result.decision == challenger_result.decision
            
            # Confidence comparison
            metrics["confidence_difference"] = abs(
                champion_result.confidence - challenger_result.confidence
            )
            
            # Processing time comparison
            metrics["processing_time_difference"] = abs(
                champion_result.processing_time_ms - challenger_result.processing_time_ms
            )
            
            # Category overlap
            champion_categories = set(champion_result.categories)
            challenger_categories = set(challenger_result.categories)
            metrics["category_overlap"] = len(champion_categories & challenger_categories)
            metrics["category_union"] = len(champion_categories | challenger_categories)
            
            # Decision breakdown
            metrics["champion_decision"] = champion_result.decision
            metrics["challenger_decision"] = challenger_result.decision
            
        elif champion_result:
            metrics["champion_decision"] = champion_result.decision
            metrics["champion_confidence"] = champion_result.confidence
            
        elif challenger_result:
            metrics["challenger_decision"] = challenger_result.decision
            metrics["challenger_confidence"] = challenger_result.confidence
        
        return metrics

    def get_routing_stats(self) -> Dict[str, Any]:
        """Get routing statistics and configuration."""
        return {
            "champion_weight": self.champion_weight,
            "challenger_weight": self.challenger_weight,
            "routing_strategy": RoutingStrategy.DETERMINISTIC,
            "champion_healthy": self.champion_service.is_healthy(),
            "challenger_healthy": self.challenger_service.is_healthy(),
            "available_providers": {
                "champion": self.champion_service.get_available_providers(),
                "challenger": ["sagemaker"] if self.challenger_service.is_healthy() else []
            }
        }

    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check."""
        health_status = {
            "service": "ab_router",
            "healthy": False,
            "checks": {}
        }
        
        # Check champion service
        try:
            champion_health = self.champion_service.is_healthy()
            health_status["checks"]["champion_service"] = {
                "healthy": champion_health,
                "providers": self.champion_service.get_available_providers()
            }
        except Exception as e:
            health_status["checks"]["champion_service"] = {
                "healthy": False,
                "error": str(e)
            }
        
        # Check challenger service
        try:
            challenger_health = self.challenger_service.is_healthy()
            health_status["checks"]["challenger_service"] = {
                "healthy": challenger_health
            }
        except Exception as e:
            health_status["checks"]["challenger_service"] = {
                "healthy": False,
                "error": str(e)
            }
        
        # Overall health
        health_status["healthy"] = (
            health_status["checks"]["champion_service"]["healthy"] or
            health_status["checks"]["challenger_service"]["healthy"]
        )
        
        return health_status
