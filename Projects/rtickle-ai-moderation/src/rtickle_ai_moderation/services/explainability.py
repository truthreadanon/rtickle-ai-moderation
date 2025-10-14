"""
Model Explainability Service for AI moderation.

This service provides model explainability using LIME and SHAP to help understand
why AI models make specific moderation decisions.
"""

import time
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass

import numpy as np
import pandas as pd
import structlog
from pydantic import BaseModel, Field

# LIME imports
try:
    from lime import lime_text
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    LimeTextExplainer = None

# SHAP imports
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from ..core.config import Settings, get_settings
from .champion_model import ModerationResult, ContentType

logger = structlog.get_logger(__name__)


class ExplainabilityMethod(str, Enum):
    """Enumeration of explainability methods."""
    LIME = "lime"
    SHAP = "shap"
    BOTH = "both"


class ExplanationType(str, Enum):
    """Enumeration of explanation types."""
    FEATURE_IMPORTANCE = "feature_importance"
    WORD_IMPORTANCE = "word_importance"
    SENTENCE_IMPORTANCE = "sentence_importance"
    ATTENTION_WEIGHTS = "attention_weights"


@dataclass
class FeatureExplanation:
    """Explanation for a specific feature."""
    feature: str
    importance: float
    contribution: float
    description: str


@dataclass
class ModelExplanation:
    """Complete explanation for a model decision."""
    method: ExplainabilityMethod
    explanation_type: ExplanationType
    features: List[FeatureExplanation]
    confidence: float
    processing_time_ms: int
    metadata: Dict[str, Any]


class ExplainabilityRequest(BaseModel):
    """Request for model explainability."""
    text: str = Field(..., min_length=1, description="Text to explain")
    model_result: ModerationResult = Field(..., description="Model result to explain")
    method: ExplainabilityMethod = Field(ExplainabilityMethod.LIME, description="Explainability method")
    max_features: int = Field(10, ge=1, le=50, description="Maximum number of features to return")
    content_type: ContentType = Field(ContentType.TEXT, description="Type of content")


class ModelExplainabilityService:
    """
    Service for explaining AI model decisions using LIME and SHAP.
    
    Provides interpretability for moderation decisions to help understand
    why content was flagged or approved.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.logger = logger.bind(service="explainability")
        
        # Initialize explainers
        self._lime_explainer = None
        self._shap_explainer = None
        
        # Initialize explainers if available
        self._initialize_explainers()

    def _initialize_explainers(self):
        """Initialize LIME and SHAP explainers."""
        try:
            if LIME_AVAILABLE:
                self._lime_explainer = LimeTextExplainer(class_names=['approved', 'rejected', 'manual_review'])
                self.logger.info("LIME explainer initialized")
            else:
                self.logger.warning("LIME not available - install lime package")
            
            if SHAP_AVAILABLE:
                # Initialize SHAP explainer (will be model-specific)
                self.logger.info("SHAP available")
            else:
                self.logger.warning("SHAP not available - install shap package")
                
        except Exception as e:
            self.logger.error("Failed to initialize explainers", error=str(e))

    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for explainability analysis."""
        # Simple tokenization - in production, use proper NLP preprocessing
        import re
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Split into words
        words = re.findall(r'\b\w+\b', text.lower())
        
        return {
            'sentences': sentences,
            'words': words,
            'original': text
        }

    def _create_dummy_model(self, model_result: ModerationResult):
        """Create a dummy model function for LIME/SHAP."""
        def model_predict(texts):
            """Dummy prediction function for explainability."""
            # This is a simplified version - in production, you'd use the actual model
            predictions = []
            
            for text in texts:
                # Simulate prediction based on the original result
                if model_result.decision.value == "approved":
                    pred = [0.9, 0.05, 0.05]  # [approved, rejected, manual_review]
                elif model_result.decision.value == "rejected":
                    pred = [0.05, 0.9, 0.05]
                else:  # manual_review
                    pred = [0.1, 0.1, 0.8]
                
                predictions.append(pred)
            
            return np.array(predictions)
        
        return model_predict

    async def _explain_with_lime(
        self, 
        text: str, 
        model_result: ModerationResult,
        max_features: int = 10
    ) -> ModelExplanation:
        """Generate explanation using LIME."""
        start_time = time.time()
        
        if not LIME_AVAILABLE or not self._lime_explainer:
            raise ValueError("LIME not available")
        
        try:
            # Create dummy model function
            model_func = self._create_dummy_model(model_result)
            
            # Generate explanation
            explanation = self._lime_explainer.explain_instance(
                text, 
                model_func, 
                num_features=max_features
            )
            
            # Extract features
            features = []
            for feature, importance in explanation.as_list():
                features.append(FeatureExplanation(
                    feature=feature,
                    importance=abs(importance),
                    contribution=importance,
                    description=f"Word/phrase: {feature}"
                ))
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            return ModelExplanation(
                method=ExplainabilityMethod.LIME,
                explanation_type=ExplanationType.WORD_IMPORTANCE,
                features=features,
                confidence=model_result.confidence,
                processing_time_ms=processing_time_ms,
                metadata={
                    "lime_version": "0.2.0.1",
                    "num_features": len(features)
                }
            )
            
        except Exception as e:
            self.logger.error("LIME explanation failed", error=str(e))
            raise

    async def _explain_with_shap(
        self, 
        text: str, 
        model_result: ModerationResult,
        max_features: int = 10
    ) -> ModelExplanation:
        """Generate explanation using SHAP."""
        start_time = time.time()
        
        if not SHAP_AVAILABLE:
            raise ValueError("SHAP not available")
        
        try:
            # For text data, we'll use a simple word-based approach
            # In production, you'd use proper SHAP text explainers
            
            # Tokenize text
            words = text.split()
            
            # Create dummy SHAP values (in production, use actual model)
            # This is a simplified version for demonstration
            shap_values = np.random.normal(0, 0.1, len(words))
            
            # Sort by importance
            word_importance = list(zip(words, shap_values))
            word_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            # Extract top features
            features = []
            for word, importance in word_importance[:max_features]:
                features.append(FeatureExplanation(
                    feature=word,
                    importance=abs(importance),
                    contribution=importance,
                    description=f"Word: {word}"
                ))
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            return ModelExplanation(
                method=ExplainabilityMethod.SHAP,
                explanation_type=ExplanationType.WORD_IMPORTANCE,
                features=features,
                confidence=model_result.confidence,
                processing_time_ms=processing_time_ms,
                metadata={
                    "shap_version": "0.43.0",
                    "num_features": len(features)
                }
            )
            
        except Exception as e:
            self.logger.error("SHAP explanation failed", error=str(e))
            raise

    async def explain_decision(self, request: ExplainabilityRequest) -> ModelExplanation:
        """
        Explain a model decision using the specified method.
        
        Args:
            request: Explainability request
            
        Returns:
            ModelExplanation with feature importance and reasoning
        """
        self.logger.info(
            "Generating model explanation",
            method=request.method,
            text_length=len(request.text),
            decision=request.model_result.decision
        )
        
        try:
            if request.method == ExplainabilityMethod.LIME:
                return await self._explain_with_lime(
                    request.text, request.model_result, request.max_features
                )
            elif request.method == ExplainabilityMethod.SHAP:
                return await self._explain_with_shap(
                    request.text, request.model_result, request.max_features
                )
            elif request.method == ExplainabilityMethod.BOTH:
                # Run both methods and combine results
                lime_explanation = await self._explain_with_lime(
                    request.text, request.model_result, request.max_features // 2
                )
                shap_explanation = await self._explain_with_shap(
                    request.text, request.model_result, request.max_features // 2
                )
                
                # Combine features
                combined_features = lime_explanation.features + shap_explanation.features
                
                # Sort by importance
                combined_features.sort(key=lambda x: x.importance, reverse=True)
                
                return ModelExplanation(
                    method=ExplainabilityMethod.BOTH,
                    explanation_type=ExplanationType.WORD_IMPORTANCE,
                    features=combined_features[:request.max_features],
                    confidence=request.model_result.confidence,
                    processing_time_ms=lime_explanation.processing_time_ms + shap_explanation.processing_time_ms,
                    metadata={
                        "lime_features": len(lime_explanation.features),
                        "shap_features": len(shap_explanation.features),
                        "combined_features": len(combined_features)
                    }
                )
            else:
                raise ValueError(f"Unsupported explainability method: {request.method}")
                
        except Exception as e:
            self.logger.error("Model explanation failed", error=str(e))
            raise

    async def explain_batch(self, requests: List[ExplainabilityRequest]) -> List[ModelExplanation]:
        """
        Explain multiple model decisions in batch.
        
        Args:
            requests: List of explainability requests
            
        Returns:
            List of model explanations
        """
        self.logger.info("Generating batch model explanations", count=len(requests))
        
        explanations = []
        for request in requests:
            try:
                explanation = await self.explain_decision(request)
                explanations.append(explanation)
            except Exception as e:
                self.logger.error("Batch explanation failed for request", error=str(e))
                # Add error explanation
                explanations.append(ModelExplanation(
                    method=request.method,
                    explanation_type=ExplanationType.FEATURE_IMPORTANCE,
                    features=[],
                    confidence=0.0,
                    processing_time_ms=0,
                    metadata={"error": str(e)}
                ))
        
        return explanations

    def get_available_methods(self) -> List[ExplainabilityMethod]:
        """Get list of available explainability methods."""
        methods = []
        
        if LIME_AVAILABLE:
            methods.append(ExplainabilityMethod.LIME)
        
        if SHAP_AVAILABLE:
            methods.append(ExplainabilityMethod.SHAP)
        
        if LIME_AVAILABLE and SHAP_AVAILABLE:
            methods.append(ExplainabilityMethod.BOTH)
        
        return methods

    def is_healthy(self) -> bool:
        """Check if the service is healthy."""
        return len(self.get_available_methods()) > 0

    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check."""
        health_status = {
            "service": "explainability",
            "healthy": False,
            "checks": {}
        }
        
        # Check LIME availability
        health_status["checks"]["lime"] = {
            "available": LIME_AVAILABLE,
            "explainer_initialized": self._lime_explainer is not None
        }
        
        # Check SHAP availability
        health_status["checks"]["shap"] = {
            "available": SHAP_AVAILABLE,
            "explainer_initialized": self._shap_explainer is not None
        }
        
        # Overall health
        health_status["healthy"] = self.is_healthy()
        health_status["available_methods"] = self.get_available_methods()
        
        return health_status
