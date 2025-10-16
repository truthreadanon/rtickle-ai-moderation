"""
Main FastAPI application for the AI moderation service.

This module provides the main FastAPI application with all endpoints,
middleware, and configuration for the AI moderation service.
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict, Any

import structlog
from fastapi import FastAPI, HTTPException, Depends, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, validator

from src.rtickle_ai_moderation.core.config import get_settings, Settings
from src.rtickle_ai_moderation.services.pii_detector import PIIDetector, RedactionStrategy, PIIType, PIIDetectionResult
from src.rtickle_ai_moderation.services.champion_model import ChampionModelService, ContentType, ModerationDecision
from src.rtickle_ai_moderation.services.challenger_model import ChallengerModelService
from src.rtickle_ai_moderation.services.ab_router import ABTestRouter, ModerationRequest as ABModerationRequest
from src.rtickle_ai_moderation.services.explainability import ModelExplainabilityService, ExplainabilityRequest, ExplainabilityMethod


# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status_code']
)

REQUEST_DURATION = Histogram(
    'http_request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'endpoint']
)

MODERATION_REQUESTS = Counter(
    'moderation_requests_total',
    'Total moderation requests',
    ['content_type', 'decision']
)

MODERATION_DURATION = Histogram(
    'moderation_duration_seconds',
    'Moderation processing duration in seconds',
    ['content_type']
)

PII_DETECTIONS = Counter(
    'pii_detections_total',
    'Total PII detections',
    ['pii_type']
)


# Pydantic models for request/response
class ModerationRequest(BaseModel):
    """Base moderation request model."""
    
    content_type: str = Field(..., description="Type of content (post, comment, message)")
    community_id: str = Field(..., description="Community ID")
    user_id: str = Field(..., description="User ID")
    
    @validator('content_type')
    def validate_content_type(cls, v):
        """Validate content type."""
        valid_types = ['post', 'comment', 'message', 'profile', 'bio']
        if v not in valid_types:
            raise ValueError(f'Content type must be one of: {valid_types}')
        return v


class TextModerationRequest(ModerationRequest):
    """Text moderation request model."""
    
    text: str = Field(..., min_length=1, max_length=100000, description="Text content to moderate")


class ImageModerationRequest(ModerationRequest):
    """Image moderation request model."""
    
    image_url: str = Field(..., description="URL of the image to moderate")
    
    @validator('image_url')
    def validate_image_url(cls, v):
        """Validate image URL format."""
        if not v.startswith(('http://', 'https://')):
            raise ValueError('Image URL must start with http:// or https://')
        return v


class VideoModerationRequest(ModerationRequest):
    """Video moderation request model."""
    
    video_url: str = Field(..., description="URL of the video to moderate")
    
    @validator('video_url')
    def validate_video_url(cls, v):
        """Validate video URL format."""
        if not v.startswith(('http://', 'https://')):
            raise ValueError('Video URL must start with http:// or https://')
        return v


class ModerationResponse(BaseModel):
    """Moderation response model."""
    
    request_id: str = Field(..., description="Unique request ID")
    decision: str = Field(..., description="Moderation decision (approved, rejected, manual_review)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    processing_time_ms: int = Field(..., description="Processing time in milliseconds")
    pii_detected: bool = Field(default=False, description="Whether PII was detected")
    pii_types: list = Field(default_factory=list, description="Types of PII detected")
    model_version: str = Field(default="1.0.0", description="Model version used")
    timestamp: float = Field(..., description="Response timestamp")


# Global service instances
_pii_detector: PIIDetector = None
_champion_service: ChampionModelService = None
_challenger_service: ChallengerModelService = None
_ab_router: ABTestRouter = None
_explainability_service: ModelExplainabilityService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _pii_detector, _champion_service, _challenger_service, _ab_router, _explainability_service
    
    # Startup
    logger.info("Starting AI Moderation Service", version="1.0.0")
    
    settings = get_settings()
    
    # Initialize PII detector
    _pii_detector = PIIDetector()
    
    # Initialize champion service
    _champion_service = ChampionModelService(settings)
    
    # Initialize challenger service
    _challenger_service = ChallengerModelService(settings)
    
    # Initialize A/B test router
    _ab_router = ABTestRouter(_champion_service, _challenger_service, settings)
    
    # Initialize explainability service
    _explainability_service = ModelExplainabilityService(settings)
    
    logger.info("AI Moderation Service started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down AI Moderation Service")


# Create FastAPI application
app = FastAPI(
    title="RTickle AI Moderation Service",
    description="AI-powered content moderation service for the RTickle platform",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# Get settings
settings = get_settings()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=settings.cors_methods,
    allow_headers=settings.cors_headers,
)

# Add trusted host middleware (disabled for development)
# if settings.is_production:
#     app.add_middleware(
#         TrustedHostMiddleware,
#         allowed_hosts=["rtickle.com", "*.rtickle.com"]
#     )


# Middleware for request logging and metrics
@app.middleware("http")
async def logging_and_metrics_middleware(request: Request, call_next):
    """Middleware for request logging and metrics collection."""
    start_time = time.time()
    
    # Log request
    logger.info(
        "Request started",
        method=request.method,
        url=str(request.url),
        client_ip=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent")
    )
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Update metrics
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status_code=response.status_code
    ).inc()
    
    REQUEST_DURATION.labels(
        method=request.method,
        endpoint=request.url.path
    ).observe(process_time)
    
    # Log response
    logger.info(
        "Request completed",
        method=request.method,
        url=str(request.url),
        status_code=response.status_code,
        process_time=process_time
    )
    
    return response


# Dependency to get PII detector
def get_pii_detector() -> PIIDetector:
    """Get PII detector instance."""
    global _pii_detector
    if _pii_detector is None:
        settings = get_settings()
        _pii_detector = PIIDetector(
            strategy=RedactionStrategy(settings.pii_redaction_strategy),
            enabled=settings.feature_pii_detection
        )
    return _pii_detector


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": "1.0.0",
        "service": "ai-moderation"
    }


# Metrics endpoint
@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


# Text moderation endpoint
@app.post("/api/v1/analyze/text", response_model=ModerationResponse)
async def analyze_text(
    request: TextModerationRequest,
    pii_detector: PIIDetector = Depends(get_pii_detector)
):
    """
    Analyze text content for moderation.
    
    This endpoint analyzes text content for inappropriate content,
    PII detection, and other moderation criteria.
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(
            "Text moderation request started",
            request_id=request_id,
            content_type=request.content_type,
            community_id=request.community_id,
            user_id=request.user_id,
            text_length=len(request.text)
        )
        
        # Detect PII
        pii_result = pii_detector.detect_pii(request.text)
        
        # Update PII metrics
        for pii in pii_result.detected_pii:
            PII_DETECTIONS.labels(pii_type=pii["type"]).inc()
        
        # TODO: Implement actual AI moderation logic
        # For now, return a mock response
        decision = "approved"
        confidence = 0.95
        
        # If PII detected, flag for manual review
        if pii_result.detected_pii:
            decision = "manual_review"
            confidence = 0.5
        
        processing_time = int((time.time() - start_time) * 1000)
        
        # Update moderation metrics
        MODERATION_REQUESTS.labels(
            content_type=request.content_type,
            decision=decision
        ).inc()
        
        MODERATION_DURATION.labels(
            content_type=request.content_type
        ).observe(time.time() - start_time)
        
        response = ModerationResponse(
            request_id=request_id,
            decision=decision,
            confidence=confidence,
            processing_time_ms=processing_time,
            pii_detected=len(pii_result.detected_pii) > 0,
            pii_types=[pii["type"] for pii in pii_result.detected_pii],
            model_version="1.0.0",
            timestamp=time.time()
        )
        
        logger.info(
            "Text moderation request completed",
            request_id=request_id,
            decision=decision,
            confidence=confidence,
            processing_time_ms=processing_time,
            pii_detected=response.pii_detected
        )
        
        return response
        
    except Exception as e:
        logger.error(
            "Text moderation request failed",
            request_id=request_id,
            error=str(e),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# Image moderation endpoint
@app.post("/api/v1/analyze/image", response_model=ModerationResponse)
async def analyze_image(
    request: ImageModerationRequest,
    pii_detector: PIIDetector = Depends(get_pii_detector)
):
    """
    Analyze image content for moderation.
    
    This endpoint analyzes image content for inappropriate content,
    violence, nudity, and other visual moderation criteria.
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(
            "Image moderation request started",
            request_id=request_id,
            content_type=request.content_type,
            community_id=request.community_id,
            user_id=request.user_id,
            image_url=request.image_url
        )
        
        # TODO: Implement actual image moderation logic
        # For now, return a mock response
        decision = "approved"
        confidence = 0.90
        
        processing_time = int((time.time() - start_time) * 1000)
        
        # Update moderation metrics
        MODERATION_REQUESTS.labels(
            content_type=request.content_type,
            decision=decision
        ).inc()
        
        MODERATION_DURATION.labels(
            content_type=request.content_type
        ).observe(time.time() - start_time)
        
        response = ModerationResponse(
            request_id=request_id,
            decision=decision,
            confidence=confidence,
            processing_time_ms=processing_time,
            pii_detected=False,
            pii_types=[],
            model_version="1.0.0",
            timestamp=time.time()
        )
        
        logger.info(
            "Image moderation request completed",
            request_id=request_id,
            decision=decision,
            confidence=confidence,
            processing_time_ms=processing_time
        )
        
        return response
        
    except Exception as e:
        logger.error(
            "Image moderation request failed",
            request_id=request_id,
            error=str(e),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Internal server error")


# Video moderation endpoint
@app.post("/api/v1/analyze/video", response_model=ModerationResponse)
async def analyze_video(
    request: VideoModerationRequest,
    pii_detector: PIIDetector = Depends(get_pii_detector)
):
    """
    Analyze video content for moderation.
    
    This endpoint analyzes video content for inappropriate content,
    violence, nudity, and other visual moderation criteria.
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(
            "Video moderation request started",
            request_id=request_id,
            content_type=request.content_type,
            community_id=request.community_id,
            user_id=request.user_id,
            video_url=request.video_url
        )
        
        # TODO: Implement actual video moderation logic
        # For now, return a mock response
        decision = "approved"
        confidence = 0.85
        
        processing_time = int((time.time() - start_time) * 1000)
        
        # Update moderation metrics
        MODERATION_REQUESTS.labels(
            content_type=request.content_type,
            decision=decision
        ).inc()
        
        MODERATION_DURATION.labels(
            content_type=request.content_type
        ).observe(time.time() - start_time)
        
        response = ModerationResponse(
            request_id=request_id,
            decision=decision,
            confidence=confidence,
            processing_time_ms=processing_time,
            pii_detected=False,
            pii_types=[],
            model_version="1.0.0",
            timestamp=time.time()
        )
        
        logger.info(
            "Video moderation request completed",
            request_id=request_id,
            decision=decision,
            confidence=confidence,
            processing_time_ms=processing_time
        )
        
        return response
        
    except Exception as e:
        logger.error(
            "Video moderation request failed",
            request_id=request_id,
            error=str(e),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/v1/moderate", response_model=ModerationResponse, summary="Moderate Content with A/B Testing")
async def moderate_content(
    request: ABModerationRequest,
    ab_router: ABTestRouter = Depends(lambda: _ab_router)
):
    """
    Moderate content using A/B testing between champion and challenger models.
    
    This endpoint routes content to either the champion (external APIs) or
    challenger (SageMaker) model based on deterministic routing.
    """
    start_time = time.time()
    request_id = request.request_id or str(uuid.uuid4())
    
    try:
        logger.info(
            "A/B moderation request started",
            request_id=request_id,
            user_id=request.user_id,
            community_id=request.community_id,
            content_type=request.content_type
        )
        
        # Route and moderate content
        result = await ab_router.moderate_content(request)
        
        # Convert to response format
        response = ModerationResponse(
            request_id=request_id,
            decision=result.decision.value,
            confidence=result.confidence,
            processing_time_ms=result.processing_time_ms,
            pii_detected=False,  # PII detection handled separately
            pii_types=[],
            model_version=result.model_version,
            timestamp=time.time()
        )
        
        logger.info(
            "A/B moderation request completed",
            request_id=request_id,
            decision=result.decision,
            confidence=result.confidence,
            provider=result.provider,
            processing_time_ms=result.processing_time_ms
        )
        
        return response
        
    except Exception as e:
        logger.error(
            "A/B moderation request failed",
            request_id=request_id,
            error=str(e),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/v1/ab-test", summary="Run A/B Test")
async def run_ab_test(
    request: ABModerationRequest,
    ab_router: ABTestRouter = Depends(lambda: _ab_router)
):
    """
    Run A/B test by calling both champion and challenger models.
    
    This endpoint is used for testing and comparison purposes.
    """
    start_time = time.time()
    request_id = request.request_id or str(uuid.uuid4())
    
    try:
        logger.info(
            "A/B test request started",
            request_id=request_id,
            user_id=request.user_id
        )
        
        # Run A/B test
        result = await ab_router.run_ab_test(request)
        
        logger.info(
            "A/B test request completed",
            request_id=request_id,
            processing_time_ms=result.processing_time_ms
        )
        
        return {
            "request_id": request_id,
            "champion_result": {
                "decision": result.champion_result.decision.value if result.champion_result else None,
                "confidence": result.champion_result.confidence if result.champion_result else None,
                "provider": result.champion_result.provider if result.champion_result else None
            } if result.champion_result else None,
            "challenger_result": {
                "decision": result.challenger_result.decision.value if result.challenger_result else None,
                "confidence": result.challenger_result.confidence if result.challenger_result else None,
                "provider": result.challenger_result.provider if result.challenger_result else None
            } if result.challenger_result else None,
            "routing_decision": {
                "model_type": result.routing_decision.model_type.value,
                "routing_strategy": result.routing_decision.routing_strategy.value,
                "routing_key": result.routing_decision.routing_key
            },
            "comparison_metrics": result.comparison_metrics,
            "processing_time_ms": result.processing_time_ms,
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(
            "A/B test request failed",
            request_id=request_id,
            error=str(e),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/v1/explain", summary="Explain Model Decision")
async def explain_decision(
    request: ExplainabilityRequest,
    explainability_service: ModelExplainabilityService = Depends(lambda: _explainability_service)
):
    """
    Explain a model decision using LIME or SHAP.
    
    This endpoint provides interpretability for moderation decisions.
    """
    start_time = time.time()
    
    try:
        logger.info(
            "Model explanation request started",
            method=request.method,
            text_length=len(request.text)
        )
        
        # Generate explanation
        explanation = await explainability_service.explain_decision(request)
        
        logger.info(
            "Model explanation request completed",
            method=explanation.method.value,
            num_features=len(explanation.features),
            processing_time_ms=explanation.processing_time_ms
        )
        
        return {
            "method": explanation.method.value,
            "explanation_type": explanation.explanation_type.value,
            "features": [
                {
                    "feature": f.feature,
                    "importance": f.importance,
                    "contribution": f.contribution,
                    "description": f.description
                }
                for f in explanation.features
            ],
            "confidence": explanation.confidence,
            "processing_time_ms": explanation.processing_time_ms,
            "metadata": explanation.metadata,
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(
            "Model explanation request failed",
            error=str(e),
            exc_info=True
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/v1/health/detailed", summary="Detailed Health Check")
async def detailed_health_check():
    """
    Perform detailed health check of all services.
    """
    try:
        health_status = {
            "service": "ai-moderation",
            "version": "1.0.0",
            "timestamp": time.time(),
            "overall_healthy": True,
            "services": {}
        }
        
        # Check PII detector
        health_status["services"]["pii_detector"] = {
            "healthy": _pii_detector is not None,
            "enabled": _pii_detector.enabled if _pii_detector else False
        }
        
        # Check champion service
        if _champion_service:
            health_status["services"]["champion_service"] = {
                "healthy": _champion_service.is_healthy(),
                "providers": _champion_service.get_available_providers()
            }
        
        # Check challenger service
        if _challenger_service:
            challenger_health = await _challenger_service.health_check()
            health_status["services"]["challenger_service"] = challenger_health
        
        # Check A/B router
        if _ab_router:
            router_health = await _ab_router.health_check()
            health_status["services"]["ab_router"] = router_health
        
        # Check explainability service
        if _explainability_service:
            explainability_health = await _explainability_service.health_check()
            health_status["services"]["explainability_service"] = explainability_health
        
        # Determine overall health
        for service_name, service_health in health_status["services"].items():
            if isinstance(service_health, dict) and not service_health.get("healthy", True):
                health_status["overall_healthy"] = False
                break
        
        return health_status
        
    except Exception as e:
        logger.error("Detailed health check failed", error=str(e))
        return {
            "service": "ai-moderation",
            "version": "1.0.0",
            "timestamp": time.time(),
            "overall_healthy": False,
            "error": str(e)
        }


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(
        "Unhandled exception",
        method=request.method,
        url=str(request.url),
        error=str(exc),
        exc_info=True
    )
    
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": str(uuid.uuid4())
        }
    )


# 404 handler
@app.exception_handler(404)
async def not_found_handler(request: Request, exc: Exception):
    """404 handler."""
    return JSONResponse(
        status_code=404,
        content={
            "detail": "Not found",
            "path": request.url.path
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    settings = get_settings()
    uvicorn.run(
        "src.rtickle_ai_moderation.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
