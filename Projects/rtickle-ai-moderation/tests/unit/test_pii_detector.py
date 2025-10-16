"""
Unit tests for PII detection and redaction.
"""

import pytest
from unittest.mock import patch, MagicMock

from src.rtickle_ai_moderation.services.pii_detector import (
    PIIDetector,
    PIIType,
    RedactionStrategy,
    PIIDetectionResult,
)


class TestPIIType:
    """Test cases for PII type enumeration."""

    def test_pii_type_values(self):
        """Test that PII type has expected values."""
        assert PIIType.EMAIL == "email"
        assert PIIType.PHONE == "phone"
        assert PIIType.SSN == "ssn"
        assert PIIType.CREDIT_CARD == "credit_card"
        assert PIIType.IP_ADDRESS == "ip_address"
        assert PIIType.NAME == "name"
        assert PIIType.ADDRESS == "address"


class TestRedactionStrategy:
    """Test cases for redaction strategy enumeration."""

    def test_redaction_strategy_values(self):
        """Test that redaction strategy has expected values."""
        assert RedactionStrategy.HASH == "hash"
        assert RedactionStrategy.MASK == "mask"
        assert RedactionStrategy.REMOVE == "remove"


class TestPIIDetectionResult:
    """Test cases for PII detection result."""

    def test_pii_detection_result_creation(self):
        """Test PII detection result creation."""
        result = PIIDetectionResult(
            original_text="Contact me at john@example.com",
            redacted_text="Contact me at [EMAIL]",
            detected_pii=[{"type": "email", "value": "john@example.com", "start": 14, "end": 30}],
            redaction_strategy="hash"
        )
        
        assert result.original_text == "Contact me at john@example.com"
        assert result.redacted_text == "Contact me at [EMAIL]"
        assert len(result.detected_pii) == 1
        assert result.detected_pii[0]["type"] == "email"
        assert result.detected_pii[0]["value"] == "john@example.com"
        assert result.redaction_strategy == "hash"

    def test_pii_detection_result_no_pii(self):
        """Test PII detection result with no PII detected."""
        result = PIIDetectionResult(
            original_text="This is a normal text",
            redacted_text="This is a normal text",
            detected_pii=[],
            redaction_strategy="hash"
        )
        
        assert result.original_text == "This is a normal text"
        assert result.redacted_text == "This is a normal text"
        assert len(result.detected_pii) == 0


class TestPIIDetector:
    """Test cases for PII detector."""

    def test_pii_detector_initialization(self):
        """Test PII detector initialization."""
        detector = PIIDetector()
        
        assert detector.redaction_strategy == RedactionStrategy.HASH
        assert detector.enabled is True

    def test_pii_detector_initialization_with_strategy(self):
        """Test PII detector initialization with custom strategy."""
        detector = PIIDetector(strategy=RedactionStrategy.MASK)
        
        assert detector.redaction_strategy == RedactionStrategy.MASK

    def test_pii_detector_initialization_disabled(self):
        """Test PII detector initialization when disabled."""
        detector = PIIDetector(enabled=False)
        
        assert detector.enabled is False

    def test_detect_email_addresses(self):
        """Test email address detection."""
        detector = PIIDetector()
        
        test_cases = [
            ("Contact me at john@example.com", [{"type": "email", "value": "john@example.com", "start": 14, "end": 30}]),
            ("Email: user.name+tag@domain.co.uk", [{"type": "email", "value": "user.name+tag@domain.co.uk", "start": 7, "end": 33}]),
            ("Multiple emails: test1@test.com and test2@test.org", [
                {"type": "email", "value": "test1@test.com", "start": 17, "end": 31},
                {"type": "email", "value": "test2@test.org", "start": 36, "end": 50}
            ]),
            ("No email here", []),
            ("Invalid email: not-an-email", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_emails(text)
            assert result == expected

    def test_detect_phone_numbers(self):
        """Test phone number detection."""
        detector = PIIDetector()
        
        test_cases = [
            ("Call me at (555) 123-4567", [{"type": "phone", "value": "(555) 123-4567", "start": 12, "end": 26}]),
            ("Phone: +1-555-123-4567", [{"type": "phone", "value": "+1-555-123-4567", "start": 7, "end": 22}]),
            ("Mobile: 555.123.4567", [{"type": "phone", "value": "555.123.4567", "start": 8, "end": 20}]),
            ("International: +44 20 7946 0958", [{"type": "phone", "value": "+44 20 7946 0958", "start": 15, "end": 30}]),
            ("No phone here", []),
            ("Invalid: 123", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_phone_numbers(text)
            assert result == expected

    def test_detect_ssn(self):
        """Test SSN detection."""
        detector = PIIDetector()
        
        test_cases = [
            ("SSN: 123-45-6789", [{"type": "ssn", "value": "123-45-6789", "start": 5, "end": 16}]),
            ("Social Security: 123 45 6789", [{"type": "ssn", "value": "123 45 6789", "start": 17, "end": 28}]),
            ("SSN: 123456789", [{"type": "ssn", "value": "123456789", "start": 5, "end": 14}]),
            ("No SSN here", []),
            ("Invalid: 12-34-567", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_ssn(text)
            assert result == expected

    def test_detect_credit_cards(self):
        """Test credit card detection."""
        detector = PIIDetector()
        
        test_cases = [
            ("Card: 4111 1111 1111 1111", [{"type": "credit_card", "value": "4111 1111 1111 1111", "start": 6, "end": 25}]),
            ("Credit card: 4111-1111-1111-1111", [{"type": "credit_card", "value": "4111-1111-1111-1111", "start": 13, "end": 32}]),
            ("Card number: 4111111111111111", [{"type": "credit_card", "value": "4111111111111111", "start": 13, "end": 29}]),
            ("No card here", []),
            ("Invalid: 1234 5678 9012", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_credit_cards(text)
            assert result == expected

    def test_detect_ip_addresses(self):
        """Test IP address detection."""
        detector = PIIDetector()
        
        test_cases = [
            ("IP: 192.168.1.1", [{"type": "ip_address", "value": "192.168.1.1", "start": 4, "end": 15}]),
            ("Server: 10.0.0.1", [{"type": "ip_address", "value": "10.0.0.1", "start": 8, "end": 16}]),
            ("IPv6: 2001:0db8:85a3:0000:0000:8a2e:0370:7334", [{"type": "ip_address", "value": "2001:0db8:85a3:0000:0000:8a2e:0370:7334", "start": 6, "end": 43}]),
            ("No IP here", []),
            ("Invalid: 999.999.999.999", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_ip_addresses(text)
            assert result == expected

    def test_detect_names(self):
        """Test name detection (basic patterns)."""
        detector = PIIDetector()
        
        test_cases = [
            ("My name is John Smith", [{"type": "name", "value": "John Smith", "start": 11, "end": 21}]),
            ("Contact: Jane Doe", [{"type": "name", "value": "Jane Doe", "start": 9, "end": 17}]),
            ("Dr. Robert Johnson", [{"type": "name", "value": "Dr. Robert Johnson", "start": 0, "end": 18}]),
            ("No name here", []),
            ("Single word", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_names(text)
            assert result == expected

    def test_detect_addresses(self):
        """Test address detection (basic patterns)."""
        detector = PIIDetector()
        
        test_cases = [
            ("Address: 123 Main St, Anytown, NY 12345", [{"type": "address", "value": "123 Main St, Anytown, NY 12345", "start": 9, "end": 42}]),
            ("Live at 456 Oak Avenue, Springfield, IL 62701", [{"type": "address", "value": "456 Oak Avenue, Springfield, IL 62701", "start": 7, "end": 44}]),
            ("No address here", []),
            ("Just a street name: Main Street", []),
        ]
        
        for text, expected in test_cases:
            result = detector._detect_addresses(text)
            assert result == expected

    def test_detect_all_pii_types(self):
        """Test detection of all PII types in one text."""
        detector = PIIDetector()
        
        text = "Contact John Smith at john@example.com or call (555) 123-4567. SSN: 123-45-6789. Card: 4111 1111 1111 1111. IP: 192.168.1.1. Address: 123 Main St, Anytown, NY 12345"
        
        result = detector.detect_pii(text)
        
        assert len(result.detected_pii) == 6
        pii_types = [pii["type"] for pii in result.detected_pii]
        assert "email" in pii_types
        assert "phone" in pii_types
        assert "ssn" in pii_types
        assert "credit_card" in pii_types
        assert "ip_address" in pii_types
        assert "address" in pii_types

    def test_redact_with_hash_strategy(self):
        """Test redaction with hash strategy."""
        detector = PIIDetector(strategy=RedactionStrategy.HASH)
        
        text = "Contact me at john@example.com"
        result = detector.detect_pii(text)
        
        assert result.original_text == text
        assert "[EMAIL]" in result.redacted_text
        assert "john@example.com" not in result.redacted_text

    def test_redact_with_mask_strategy(self):
        """Test redaction with mask strategy."""
        detector = PIIDetector(strategy=RedactionStrategy.MASK)
        
        text = "Contact me at john@example.com"
        result = detector.detect_pii(text)
        
        assert result.original_text == text
        assert "***@***.***" in result.redacted_text
        assert "john@example.com" not in result.redacted_text

    def test_redact_with_remove_strategy(self):
        """Test redaction with remove strategy."""
        detector = PIIDetector(strategy=RedactionStrategy.REMOVE)
        
        text = "Contact me at john@example.com for more info"
        result = detector.detect_pii(text)
        
        assert result.original_text == text
        assert "john@example.com" not in result.redacted_text
        assert "Contact me at  for more info" in result.redacted_text

    def test_detect_pii_disabled(self):
        """Test that PII detection is skipped when disabled."""
        detector = PIIDetector(enabled=False)
        
        text = "Contact me at john@example.com"
        result = detector.detect_pii(text)
        
        assert result.original_text == text
        assert result.redacted_text == text
        assert len(result.detected_pii) == 0

    def test_detect_pii_no_pii_found(self):
        """Test detection when no PII is found."""
        detector = PIIDetector()
        
        text = "This is a normal text with no personal information"
        result = detector.detect_pii(text)
        
        assert result.original_text == text
        assert result.redacted_text == text
        assert len(result.detected_pii) == 0

    def test_detect_pii_overlapping_matches(self):
        """Test handling of overlapping PII matches."""
        detector = PIIDetector()
        
        # This is a complex case where multiple patterns might overlap
        text = "Email: test@example.com and phone: (555) 123-4567"
        result = detector.detect_pii(text)
        
        # Should detect both email and phone without conflicts
        assert len(result.detected_pii) == 2
        pii_types = [pii["type"] for pii in result.detected_pii]
        assert "email" in pii_types
        assert "phone" in pii_types

    def test_detect_pii_case_insensitive(self):
        """Test that PII detection is case insensitive."""
        detector = PIIDetector()
        
        text = "EMAIL: JOHN@EXAMPLE.COM"
        result = detector.detect_pii(text)
        
        assert len(result.detected_pii) == 1
        assert result.detected_pii[0]["type"] == "email"
        assert result.detected_pii[0]["value"] == "JOHN@EXAMPLE.COM"

    def test_detect_pii_multiple_occurrences(self):
        """Test detection of multiple occurrences of the same PII type."""
        detector = PIIDetector()
        
        text = "Emails: john@example.com and jane@test.org"
        result = detector.detect_pii(text)
        
        assert len(result.detected_pii) == 2
        assert all(pii["type"] == "email" for pii in result.detected_pii)

    def test_detect_pii_performance(self):
        """Test PII detection performance with large text."""
        detector = PIIDetector()
        
        # Create a large text with some PII
        large_text = "This is a large text. " * 1000 + "Contact me at john@example.com"
        
        import time
        start_time = time.time()
        result = detector.detect_pii(large_text)
        end_time = time.time()
        
        # Should complete within reasonable time (less than 1 second)
        assert (end_time - start_time) < 1.0
        assert len(result.detected_pii) == 1
        assert result.detected_pii[0]["type"] == "email"

    def test_detect_pii_edge_cases(self):
        """Test PII detection with edge cases."""
        detector = PIIDetector()
        
        edge_cases = [
            ("", []),  # Empty string
            ("   ", []),  # Whitespace only
            ("@", []),  # Just @ symbol
            ("email@", []),  # Incomplete email
            ("@domain.com", []),  # Incomplete email
            ("123", []),  # Just numbers
            ("abc", []),  # Just letters
        ]
        
        for text, expected_count in edge_cases:
            result = detector.detect_pii(text)
            assert len(result.detected_pii) == expected_count

    def test_detect_pii_special_characters(self):
        """Test PII detection with special characters."""
        detector = PIIDetector()
        
        text = "Email: test+tag@example-domain.co.uk with special chars: !@#$%^&*()"
        result = detector.detect_pii(text)
        
        assert len(result.detected_pii) == 1
        assert result.detected_pii[0]["type"] == "email"
        assert result.detected_pii[0]["value"] == "test+tag@example-domain.co.uk"
