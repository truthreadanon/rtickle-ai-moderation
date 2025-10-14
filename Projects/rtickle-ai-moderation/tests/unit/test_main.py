"""
Unit tests for the main FastAPI application.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from src.rtickle_ai_moderation.main import app, get_pii_detector
from src.rtickle_ai_moderation.services.pii_detector import PIIDetector, PIIDetectionResult


class TestMainApp:
    """Test cases for the main FastAPI application."""

    def test_app_creation(self):
        """Test that the FastAPI app is created correctly."""
        assert app is not None
        assert app.title == "RTickle AI Moderation Service"
        assert app.version == "1.0.0"

    def test_health_endpoint(self):
        """Test the health check endpoint."""
        client = TestClient(app)
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "version" in data
        assert data["version"] == "1.0.0"

    def test_metrics_endpoint(self):
        """Test the metrics endpoint."""
        client = TestClient(app)
        response = client.get("/metrics")
        
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

    def test_docs_endpoint(self):
        """Test the OpenAPI documentation endpoint."""
        client = TestClient(app)
        response = client.get("/docs")
        
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_openapi_endpoint(self):
        """Test the OpenAPI schema endpoint."""
        client = TestClient(app)
        response = client.get("/openapi.json")
        
        assert response.status_code == 200
        data = response.json()
        assert data["info"]["title"] == "RTickle AI Moderation Service"
        assert data["info"]["version"] == "1.0.0"

    def test_cors_headers(self):
        """Test that CORS headers are properly set."""
        client = TestClient(app)
        response = client.options("/health")
        
        assert response.status_code == 200
        assert "access-control-allow-origin" in response.headers
        assert "access-control-allow-methods" in response.headers
        assert "access-control-allow-headers" in response.headers

    def test_analyze_text_endpoint_exists(self):
        """Test that the text analysis endpoint exists."""
        client = TestClient(app)
        
        # Test with valid request
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": "This is a test message",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != 404

    def test_analyze_image_endpoint_exists(self):
        """Test that the image analysis endpoint exists."""
        client = TestClient(app)
        
        # Test with valid request
        response = client.post(
            "/api/v1/analyze/image",
            json={
                "image_url": "https://example.com/image.jpg",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != 404

    def test_analyze_video_endpoint_exists(self):
        """Test that the video analysis endpoint exists."""
        client = TestClient(app)
        
        # Test with valid request
        response = client.post(
            "/api/v1/analyze/video",
            json={
                "video_url": "https://example.com/video.mp4",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != 404

    def test_invalid_endpoint_returns_404(self):
        """Test that invalid endpoints return 404."""
        client = TestClient(app)
        response = client.get("/invalid-endpoint")
        
        assert response.status_code == 404

    def test_request_validation(self):
        """Test that request validation works correctly."""
        client = TestClient(app)
        
        # Test with missing required fields
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": "This is a test message"
                # Missing content_type, community_id, user_id
            }
        )
        
        assert response.status_code == 422  # Validation error

    def test_request_logging_middleware(self):
        """Test that request logging middleware is working."""
        client = TestClient(app)
        
        with patch('src.rtickle_ai_moderation.main.logger') as mock_logger:
            response = client.get("/health")
            
            # Should log the request
            assert mock_logger.info.called

    def test_error_handling_middleware(self):
        """Test that error handling middleware works."""
        client = TestClient(app)
        
        # This should trigger an error (invalid endpoint)
        response = client.get("/invalid-endpoint")
        
        assert response.status_code == 404
        data = response.json()
        assert "detail" in data

    def test_prometheus_metrics_integration(self):
        """Test that Prometheus metrics are integrated."""
        client = TestClient(app)
        
        # Make a request to generate metrics
        response = client.get("/health")
        assert response.status_code == 200
        
        # Check metrics endpoint
        response = client.get("/metrics")
        assert response.status_code == 200
        
        # Should contain some basic metrics
        metrics_text = response.text
        assert "http_requests_total" in metrics_text or "requests_total" in metrics_text


class TestGetPIIDetector:
    """Test cases for the PII detector dependency."""

    def test_get_pii_detector_returns_instance(self):
        """Test that get_pii_detector returns a PII detector instance."""
        detector = get_pii_detector()
        
        assert isinstance(detector, PIIDetector)
        assert detector.enabled is True
        assert detector.redaction_strategy.value == "hash"

    def test_get_pii_detector_singleton(self):
        """Test that get_pii_detector returns the same instance."""
        detector1 = get_pii_detector()
        detector2 = get_pii_detector()
        
        assert detector1 is detector2

    def test_get_pii_detector_with_custom_config(self):
        """Test PII detector with custom configuration."""
        with patch('src.rtickle_ai_moderation.main.get_settings') as mock_settings:
            mock_settings.return_value.pii_detection_enabled = False
            mock_settings.return_value.pii_redaction_strategy = "mask"
            
            detector = get_pii_detector()
            
            assert detector.enabled is False
            assert detector.redaction_strategy.value == "mask"


class TestTextAnalysisEndpoint:
    """Test cases for the text analysis endpoint."""

    def test_analyze_text_success(self):
        """Test successful text analysis."""
        client = TestClient(app)
        
        with patch('src.rtickle_ai_moderation.main.get_pii_detector') as mock_get_detector:
            mock_detector = MagicMock()
            mock_detector.detect_pii.return_value = PIIDetectionResult(
                original_text="Contact me at john@example.com",
                redacted_text="Contact me at [EMAIL]",
                detected_pii=[{
                    "type": "email",
                    "value": "john@example.com",
                    "start": 14,
                    "end": 30
                }],
                redaction_strategy="hash"
            )
            mock_get_detector.return_value = mock_detector
            
            response = client.post(
                "/api/v1/analyze/text",
                json={
                    "text": "Contact me at john@example.com",
                    "content_type": "post",
                    "community_id": "test-community",
                    "user_id": "test-user"
                }
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "request_id" in data
            assert "decision" in data
            assert "confidence" in data
            assert "processing_time_ms" in data

    def test_analyze_text_empty_text(self):
        """Test text analysis with empty text."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": "",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 422  # Validation error

    def test_analyze_text_missing_fields(self):
        """Test text analysis with missing required fields."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": "This is a test message"
                # Missing content_type, community_id, user_id
            }
        )
        
        assert response.status_code == 422  # Validation error

    def test_analyze_text_invalid_content_type(self):
        """Test text analysis with invalid content type."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": "This is a test message",
                "content_type": "invalid_type",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 422  # Validation error

    def test_analyze_text_large_text(self):
        """Test text analysis with large text."""
        client = TestClient(app)
        
        large_text = "This is a test message. " * 1000  # ~25KB of text
        
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": large_text,
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        # Should handle large text gracefully
        assert response.status_code in [200, 413]  # OK or Payload Too Large

    def test_analyze_text_special_characters(self):
        """Test text analysis with special characters."""
        client = TestClient(app)
        
        special_text = "Test with special chars: !@#$%^&*()_+-=[]{}|;':\",./<>?`~"
        
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": special_text,
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 200

    def test_analyze_text_unicode_characters(self):
        """Test text analysis with Unicode characters."""
        client = TestClient(app)
        
        unicode_text = "Test with Unicode: 你好世界 🌍 émojis and ñ accents"
        
        response = client.post(
            "/api/v1/analyze/text",
            json={
                "text": unicode_text,
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 200


class TestImageAnalysisEndpoint:
    """Test cases for the image analysis endpoint."""

    def test_analyze_image_success(self):
        """Test successful image analysis."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/image",
            json={
                "image_url": "https://example.com/image.jpg",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != 404

    def test_analyze_image_invalid_url(self):
        """Test image analysis with invalid URL."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/image",
            json={
                "image_url": "not-a-valid-url",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 422  # Validation error

    def test_analyze_image_missing_url(self):
        """Test image analysis with missing URL."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/image",
            json={
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 422  # Validation error


class TestVideoAnalysisEndpoint:
    """Test cases for the video analysis endpoint."""

    def test_analyze_video_success(self):
        """Test successful video analysis."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/video",
            json={
                "video_url": "https://example.com/video.mp4",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != 404

    def test_analyze_video_invalid_url(self):
        """Test video analysis with invalid URL."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/video",
            json={
                "video_url": "not-a-valid-url",
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 422  # Validation error

    def test_analyze_video_missing_url(self):
        """Test video analysis with missing URL."""
        client = TestClient(app)
        
        response = client.post(
            "/api/v1/analyze/video",
            json={
                "content_type": "post",
                "community_id": "test-community",
                "user_id": "test-user"
            }
        )
        
        assert response.status_code == 422  # Validation error
