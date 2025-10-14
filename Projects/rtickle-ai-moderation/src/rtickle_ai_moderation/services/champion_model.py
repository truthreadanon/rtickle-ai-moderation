"""
Champion Model Service for AI moderation.

This service integrates with external AI providers (OpenAI, Google Cloud) to provide
content moderation capabilities as the champion model in our A/B testing setup.
"""

import asyncio
import hashlib
import time
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

import httpx
import openai
from google.cloud import language_v1
from google.oauth2 import service_account
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from pybreaker import CircuitBreaker

from ..core.config import Settings, get_settings

logger = structlog.get_logger(__name__)


class ModerationDecision(str, Enum):
    """Enumeration of possible moderation decisions."""
    APPROVED = "approved"
    REJECTED = "rejected"
    MANUAL_REVIEW = "manual_review"


class ContentType(str, Enum):
    """Enumeration of content types."""
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"


@dataclass
class ModerationResult:
    """Result of content moderation."""
    decision: ModerationDecision
    confidence: float
    reasoning: str
    categories: List[str]
    processing_time_ms: int
    model_version: str
    provider: str
    metadata: Dict[str, Any]


class ChampionModelService:
    """
    Service for content moderation using external AI providers as champion models.
    
    Supports multiple providers with fallback mechanisms and circuit breakers.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.logger = logger.bind(service="champion_model")
        
        # Initialize providers
        self._openai_client = None
        self._google_client = None
        
        # Circuit breakers for each provider
        self._openai_breaker = CircuitBreaker(
            fail_max=self.settings.circuit_breaker_failure_threshold,
            reset_timeout=self.settings.circuit_breaker_recovery_timeout
        )
        
        self._google_breaker = CircuitBreaker(
            fail_max=self.settings.circuit_breaker_failure_threshold,
            reset_timeout=self.settings.circuit_breaker_recovery_timeout
        )
        
        # Initialize clients
        self._initialize_clients()

    def _initialize_clients(self):
        """Initialize external API clients."""
        try:
            # Initialize OpenAI client
            if self.settings.openai_api_key:
                openai.api_key = self.settings.openai_api_key
                self._openai_client = openai
                self.logger.info("OpenAI client initialized")
            else:
                self.logger.warning("OpenAI API key not provided")
            
            # Initialize Google Cloud client
            if self.settings.google_cloud_credentials_path:
                credentials = service_account.Credentials.from_service_account_file(
                    self.settings.google_cloud_credentials_path
                )
                self._google_client = language_v1.LanguageServiceClient(credentials=credentials)
                self.logger.info("Google Cloud client initialized")
            else:
                self.logger.warning("Google Cloud credentials not provided")
                
        except Exception as e:
            self.logger.error("Failed to initialize external clients", error=str(e))

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, openai.APIError))
    )
    async def _moderate_with_openai(self, text: str, content_type: ContentType) -> ModerationResult:
        """Moderate content using OpenAI API."""
        start_time = time.time()
        
        try:
            # Prepare the moderation request
            response = await self._openai_client.Moderation.acreate(
                input=text,
                model="text-moderation-latest"
            )
            
            # Parse the response
            result = response.results[0]
            categories = [cat for cat, flagged in result.categories.__dict__.items() if flagged]
            
            # Determine decision based on OpenAI's categories
            if result.flagged:
                decision = ModerationDecision.REJECTED
                confidence = max(result.category_scores.__dict__.values())
            else:
                decision = ModerationDecision.APPROVED
                confidence = 1.0 - max(result.category_scores.__dict__.values())
            
            # Generate reasoning
            reasoning = self._generate_reasoning(decision, categories, result.category_scores.__dict__)
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            return ModerationResult(
                decision=decision,
                confidence=confidence,
                reasoning=reasoning,
                categories=categories,
                processing_time_ms=processing_time_ms,
                model_version="text-moderation-latest",
                provider="openai",
                metadata={
                    "flagged": result.flagged,
                    "category_scores": result.category_scores.__dict__
                }
            )
            
        except Exception as e:
            self.logger.error("OpenAI moderation failed", error=str(e))
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(Exception)
    )
    async def _moderate_with_google(self, text: str, content_type: ContentType) -> ModerationResult:
        """Moderate content using Google Cloud Natural Language API."""
        start_time = time.time()
        
        try:
            # Prepare the document
            document = language_v1.Document(
                content=text,
                type_=language_v1.Document.Type.PLAIN_TEXT
            )
            
            # Analyze sentiment and entities
            sentiment_response = self._google_client.analyze_sentiment(
                request={'document': document}
            )
            
            entities_response = self._google_client.analyze_entities(
                request={'document': document}
            )
            
            # Determine decision based on sentiment and entities
            sentiment_score = sentiment_response.document_sentiment.score
            sentiment_magnitude = sentiment_response.document_sentiment.magnitude
            
            # Check for potentially harmful entities
            harmful_entities = self._check_harmful_entities(entities_response.entities)
            
            # Make decision
            if harmful_entities or sentiment_score < -0.8:
                decision = ModerationDecision.REJECTED
                confidence = 0.9
            elif sentiment_score < -0.5 or sentiment_magnitude > 0.8:
                decision = ModerationDecision.MANUAL_REVIEW
                confidence = 0.7
            else:
                decision = ModerationDecision.APPROVED
                confidence = 0.9
            
            # Generate categories and reasoning
            categories = []
            if harmful_entities:
                categories.extend(["harmful_entities"])
            if sentiment_score < -0.5:
                categories.append("negative_sentiment")
            if sentiment_magnitude > 0.8:
                categories.append("high_emotion")
            
            reasoning = self._generate_google_reasoning(
                decision, sentiment_score, sentiment_magnitude, harmful_entities
            )
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            return ModerationResult(
                decision=decision,
                confidence=confidence,
                reasoning=reasoning,
                categories=categories,
                processing_time_ms=processing_time_ms,
                model_version="google-natural-language-v1",
                provider="google",
                metadata={
                    "sentiment_score": sentiment_score,
                    "sentiment_magnitude": sentiment_magnitude,
                    "harmful_entities": harmful_entities,
                    "entity_count": len(entities_response.entities)
                }
            )
            
        except Exception as e:
            self.logger.error("Google Cloud moderation failed", error=str(e))
            raise

    def _check_harmful_entities(self, entities: List[Any]) -> List[str]:
        """Check for potentially harmful entities in the text."""
        harmful_keywords = [
            "violence", "hate", "harassment", "threat", "abuse",
            "discrimination", "extremism", "terrorism", "weapon",
            "drug", "illegal", "fraud", "scam"
        ]
        
        harmful_entities = []
        for entity in entities:
            entity_name = entity.name.lower()
            entity_type = entity.type_.name.lower()
            
            # Check if entity name contains harmful keywords
            for keyword in harmful_keywords:
                if keyword in entity_name:
                    harmful_entities.append(f"{entity_type}:{entity_name}")
                    break
            
            # Check for specific entity types that might be concerning
            if entity_type in ["person", "organization"] and entity.salience > 0.1:
                # High salience person or organization might need review
                if any(keyword in entity_name for keyword in ["politician", "celebrity", "public"]):
                    harmful_entities.append(f"high_salience_{entity_type}:{entity_name}")
        
        return harmful_entities

    def _generate_reasoning(self, decision: ModerationDecision, categories: List[str], scores: Dict[str, float]) -> str:
        """Generate human-readable reasoning for the moderation decision."""
        if decision == ModerationDecision.APPROVED:
            return "Content appears safe and appropriate."
        
        if decision == ModerationDecision.REJECTED:
            if categories:
                return f"Content flagged for: {', '.join(categories)}. Scores: {scores}"
            else:
                return "Content flagged by AI moderation system."
        
        return "Content requires manual review due to uncertain classification."

    def _generate_google_reasoning(
        self, 
        decision: ModerationDecision, 
        sentiment_score: float, 
        sentiment_magnitude: float, 
        harmful_entities: List[str]
    ) -> str:
        """Generate reasoning for Google Cloud moderation results."""
        if decision == ModerationDecision.APPROVED:
            return f"Content approved. Sentiment: {sentiment_score:.2f}, Magnitude: {sentiment_magnitude:.2f}"
        
        if decision == ModerationDecision.REJECTED:
            reasons = []
            if harmful_entities:
                reasons.append(f"Harmful entities detected: {', '.join(harmful_entities)}")
            if sentiment_score < -0.8:
                reasons.append(f"Very negative sentiment: {sentiment_score:.2f}")
            return "; ".join(reasons)
        
        reasons = []
        if sentiment_score < -0.5:
            reasons.append(f"Negative sentiment: {sentiment_score:.2f}")
        if sentiment_magnitude > 0.8:
            reasons.append(f"High emotional intensity: {sentiment_magnitude:.2f}")
        if harmful_entities:
            reasons.append(f"Potentially concerning entities: {', '.join(harmful_entities)}")
        
        return f"Manual review recommended: {'; '.join(reasons)}"

    async def moderate_content(
        self, 
        text: str, 
        content_type: ContentType = ContentType.TEXT,
        provider: Optional[str] = None
    ) -> ModerationResult:
        """
        Moderate content using the champion model.
        
        Args:
            text: Content to moderate
            content_type: Type of content
            provider: Specific provider to use (optional)
            
        Returns:
            ModerationResult with decision and metadata
        """
        self.logger.info(
            "Starting content moderation",
            content_type=content_type,
            text_length=len(text),
            provider=provider
        )
        
        # Try providers in order of preference
        providers_to_try = []
        
        if provider:
            providers_to_try = [provider]
        else:
            # Default order: OpenAI first, then Google
            if self._openai_client:
                providers_to_try.append("openai")
            if self._google_client:
                providers_to_try.append("google")
        
        last_error = None
        
        for provider_name in providers_to_try:
            try:
                if provider_name == "openai":
                    result = await self._openai_breaker.call_async(
                        self._moderate_with_openai, text, content_type
                    )
                elif provider_name == "google":
                    result = await self._google_breaker.call_async(
                        self._moderate_with_google, text, content_type
                    )
                else:
                    continue
                
                self.logger.info(
                    "Content moderation completed",
                    provider=provider_name,
                    decision=result.decision,
                    confidence=result.confidence,
                    processing_time_ms=result.processing_time_ms
                )
                
                return result
                
            except Exception as e:
                last_error = e
                self.logger.warning(
                    "Provider failed, trying next",
                    provider=provider_name,
                    error=str(e)
                )
                continue
        
        # If all providers failed, return a safe default
        self.logger.error("All providers failed, returning safe default", error=str(last_error))
        
        return ModerationResult(
            decision=ModerationDecision.MANUAL_REVIEW,
            confidence=0.5,
            reasoning="All AI providers failed, manual review required",
            categories=["provider_failure"],
            processing_time_ms=0,
            model_version="fallback",
            provider="none",
            metadata={"error": str(last_error) if last_error else "Unknown error"}
        )

    def get_available_providers(self) -> List[str]:
        """Get list of available providers."""
        providers = []
        if self._openai_client:
            providers.append("openai")
        if self._google_client:
            providers.append("google")
        return providers

    def is_healthy(self) -> bool:
        """Check if the service is healthy."""
        return len(self.get_available_providers()) > 0
