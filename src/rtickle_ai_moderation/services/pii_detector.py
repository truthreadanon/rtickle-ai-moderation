"""
PII (Personally Identifiable Information) detection and redaction service.

This module provides comprehensive PII detection and redaction capabilities
for content moderation, ensuring privacy and compliance.
"""

import hashlib
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional


class PIIType(str, Enum):
    """Enumeration of PII types that can be detected."""

    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    IP_ADDRESS = "ip_address"
    NAME = "name"
    ADDRESS = "address"


class RedactionStrategy(str, Enum):
    """Enumeration of redaction strategies."""

    HASH = "hash"
    MASK = "mask"
    REMOVE = "remove"


@dataclass
class PIIDetectionResult:
    """Result of PII detection and redaction."""

    original_text: str
    redacted_text: str
    detected_pii: List[Dict[str, Any]]
    redaction_strategy: str


class PIIDetector:
    """
    PII detection and redaction service.

    This class provides comprehensive PII detection using regex patterns
    and multiple redaction strategies for privacy protection.
    """

    def __init__(
        self,
        strategy: RedactionStrategy = RedactionStrategy.HASH,
        enabled: bool = True
    ):
        """
        Initialize PII detector.

        Args:
            strategy: Redaction strategy to use
            enabled: Whether PII detection is enabled
        """
        self.redaction_strategy = strategy
        self.enabled = enabled

        # Compiled regex patterns for better performance
        self._email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            re.IGNORECASE
        )
        
        self._phone_pattern = re.compile(
            r'(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})'
            r'|(?:\+?[1-9]\d{1,14})'
            r'|(?:\+?44\s?[1-9]\d{8,9})'
            r'|(?:\+?49\s?[1-9]\d{8,9})'
        )
        
        self._ssn_pattern = re.compile(
            r'\b(?!000|666|9\d{2})\d{3}[-.\s]?(?!00)\d{2}[-.\s]?(?!0000)\d{4}\b'
        )
        
        self._credit_card_pattern = re.compile(
            r'\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|3[0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b'
        )
        
        self._ipv4_pattern = re.compile(
            r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
        )
        
        self._ipv6_pattern = re.compile(
            r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'
        )
        
        # Basic name pattern (first name + last name)
        self._name_pattern = re.compile(
            r'\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.)?\s*[A-Z][a-z]+\s+[A-Z][a-z]+\b'
        )
        
        # Basic address pattern (street number + street name + city, state zip)
        self._address_pattern = re.compile(
            r'\b\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd|Way|Circle|Cir|Court|Ct),?\s+[A-Za-z\s]+,?\s+[A-Z]{2}\s+\d{5}(?:-\d{4})?\b'
        )

    def detect_pii(self, text: str) -> PIIDetectionResult:
        """
        Detect and redact PII in the given text.

        Args:
            text: Input text to analyze

        Returns:
            PIIDetectionResult containing original text, redacted text, and detected PII
        """
        if not self.enabled:
            return PIIDetectionResult(
                original_text=text,
                redacted_text=text,
                detected_pii=[],
                redaction_strategy=self.redaction_strategy.value
            )

        if not text or not text.strip():
            return PIIDetectionResult(
                original_text=text,
                redacted_text=text,
                detected_pii=[],
                redaction_strategy=self.redaction_strategy.value
            )

        # Detect all PII types
        all_detected_pii = []
        all_detected_pii.extend(self._detect_emails(text))
        all_detected_pii.extend(self._detect_phone_numbers(text))
        all_detected_pii.extend(self._detect_ssn(text))
        all_detected_pii.extend(self._detect_credit_cards(text))
        all_detected_pii.extend(self._detect_ip_addresses(text))
        all_detected_pii.extend(self._detect_names(text))
        all_detected_pii.extend(self._detect_addresses(text))

        # Sort by start position to handle overlapping matches
        all_detected_pii.sort(key=lambda x: x["start"])

        # Remove overlapping matches (keep the first one)
        filtered_pii = self._remove_overlapping_matches(all_detected_pii)

        # Redact the text
        redacted_text = self._redact_text(text, filtered_pii)

        return PIIDetectionResult(
            original_text=text,
            redacted_text=redacted_text,
            detected_pii=filtered_pii,
            redaction_strategy=self.redaction_strategy.value
        )

    def _detect_emails(self, text: str) -> List[Dict[str, Any]]:
        """Detect email addresses in text."""
        matches = []
        for match in self._email_pattern.finditer(text):
            matches.append({
                "type": PIIType.EMAIL.value,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        return matches

    def _detect_phone_numbers(self, text: str) -> List[Dict[str, Any]]:
        """Detect phone numbers in text."""
        matches = []
        for match in self._phone_pattern.finditer(text):
            matches.append({
                "type": PIIType.PHONE.value,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        return matches

    def _detect_ssn(self, text: str) -> List[Dict[str, Any]]:
        """Detect Social Security Numbers in text."""
        matches = []
        for match in self._ssn_pattern.finditer(text):
            matches.append({
                "type": PIIType.SSN.value,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        return matches

    def _detect_credit_cards(self, text: str) -> List[Dict[str, Any]]:
        """Detect credit card numbers in text."""
        matches = []
        for match in self._credit_card_pattern.finditer(text):
            # Additional validation using Luhn algorithm
            if self._is_valid_credit_card(match.group()):
                matches.append({
                    "type": PIIType.CREDIT_CARD.value,
                    "value": match.group(),
                    "start": match.start(),
                    "end": match.end()
                })
        return matches

    def _detect_ip_addresses(self, text: str) -> List[Dict[str, Any]]:
        """Detect IP addresses in text."""
        matches = []
        
        # IPv4 addresses
        for match in self._ipv4_pattern.finditer(text):
            matches.append({
                "type": PIIType.IP_ADDRESS.value,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        
        # IPv6 addresses
        for match in self._ipv6_pattern.finditer(text):
            matches.append({
                "type": PIIType.IP_ADDRESS.value,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        
        return matches

    def _detect_names(self, text: str) -> List[Dict[str, Any]]:
        """Detect names in text (basic pattern matching)."""
        matches = []
        for match in self._name_pattern.finditer(text):
            matches.append({
                "type": PIIType.NAME.value,
                "value": match.group().strip(),
                "start": match.start(),
                "end": match.end()
            })
        return matches

    def _detect_addresses(self, text: str) -> List[Dict[str, Any]]:
        """Detect addresses in text (basic pattern matching)."""
        matches = []
        for match in self._address_pattern.finditer(text):
            matches.append({
                "type": PIIType.ADDRESS.value,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
        return matches

    def _is_valid_credit_card(self, card_number: str) -> bool:
        """
        Validate credit card number using Luhn algorithm.

        Args:
            card_number: Credit card number to validate

        Returns:
            True if valid, False otherwise
        """
        # Remove spaces and dashes
        card_number = re.sub(r'[-\s]', '', card_number)
        
        if not card_number.isdigit():
            return False
        
        # Luhn algorithm
        def luhn_checksum(card_num):
            def digits_of(n):
                return [int(d) for d in str(n)]
            
            digits = digits_of(card_num)
            odd_digits = digits[-1::-2]
            even_digits = digits[-2::-2]
            checksum = sum(odd_digits)
            for d in even_digits:
                checksum += sum(digits_of(d * 2))
            return checksum % 10
        
        return luhn_checksum(card_number) == 0

    def _remove_overlapping_matches(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove overlapping PII matches, keeping the first occurrence.

        Args:
            matches: List of detected PII matches

        Returns:
            List of non-overlapping PII matches
        """
        if not matches:
            return matches

        filtered_matches = [matches[0]]
        
        for match in matches[1:]:
            last_match = filtered_matches[-1]
            # Check if current match overlaps with the last added match
            if match["start"] >= last_match["end"]:
                filtered_matches.append(match)
        
        return filtered_matches

    def _redact_text(self, text: str, detected_pii: List[Dict[str, Any]]) -> str:
        """
        Redact detected PII from text using the configured strategy.

        Args:
            text: Original text
            detected_pii: List of detected PII matches

        Returns:
            Redacted text
        """
        if not detected_pii:
            return text

        # Sort matches by start position in reverse order to avoid index shifting
        sorted_matches = sorted(detected_pii, key=lambda x: x["start"], reverse=True)
        
        redacted_text = text
        
        for match in sorted_matches:
            start = match["start"]
            end = match["end"]
            pii_type = match["type"]
            
            if self.redaction_strategy == RedactionStrategy.HASH:
                replacement = f"[{pii_type.upper()}]"
            elif self.redaction_strategy == RedactionStrategy.MASK:
                replacement = self._mask_pii(match["value"], pii_type)
            elif self.redaction_strategy == RedactionStrategy.REMOVE:
                replacement = ""
            else:
                replacement = f"[{pii_type.upper()}]"
            
            redacted_text = redacted_text[:start] + replacement + redacted_text[end:]
        
        return redacted_text

    def _mask_pii(self, value: str, pii_type: str) -> str:
        """
        Mask PII value based on type.

        Args:
            value: PII value to mask
            pii_type: Type of PII

        Returns:
            Masked PII value
        """
        if pii_type == PIIType.EMAIL.value:
            # Mask email: show first 2 chars and domain
            parts = value.split('@')
            if len(parts) == 2:
                username = parts[0]
                domain = parts[1]
                if len(username) > 2:
                    masked_username = username[:2] + '*' * (len(username) - 2)
                else:
                    masked_username = '*' * len(username)
                return f"{masked_username}@{domain}"
            return '*' * len(value)
        
        elif pii_type == PIIType.PHONE.value:
            # Mask phone: show last 4 digits
            digits = re.sub(r'[^\d]', '', value)
            if len(digits) >= 4:
                return '*' * (len(digits) - 4) + digits[-4:]
            return '*' * len(value)
        
        elif pii_type == PIIType.SSN.value:
            # Mask SSN: show last 4 digits
            digits = re.sub(r'[^\d]', '', value)
            if len(digits) == 9:
                return '***-**-' + digits[-4:]
            return '*' * len(value)
        
        elif pii_type == PIIType.CREDIT_CARD.value:
            # Mask credit card: show last 4 digits
            digits = re.sub(r'[^\d]', '', value)
            if len(digits) >= 4:
                return '*' * (len(digits) - 4) + digits[-4:]
            return '*' * len(value)
        
        elif pii_type == PIIType.IP_ADDRESS.value:
            # Mask IP: show first and last octet
            if '.' in value:  # IPv4
                parts = value.split('.')
                if len(parts) == 4:
                    return f"{parts[0]}.***.***.{parts[3]}"
            return '*' * len(value)
        
        elif pii_type == PIIType.NAME.value:
            # Mask name: show first letter of each word
            words = value.split()
            masked_words = []
            for word in words:
                if len(word) > 1:
                    masked_words.append(word[0] + '*' * (len(word) - 1))
                else:
                    masked_words.append('*')
            return ' '.join(masked_words)
        
        elif pii_type == PIIType.ADDRESS.value:
            # Mask address: show first few characters
            if len(value) > 10:
                return value[:5] + '*' * (len(value) - 5)
            return '*' * len(value)
        
        else:
            # Default masking
            return '*' * len(value)

    def get_detection_stats(self, detected_pii: List[Dict[str, Any]]) -> Dict[str, int]:
        """
        Get statistics about detected PII.

        Args:
            detected_pii: List of detected PII matches

        Returns:
            Dictionary with PII type counts
        """
        stats = {}
        for pii in detected_pii:
            pii_type = pii["type"]
            stats[pii_type] = stats.get(pii_type, 0) + 1
        return stats
