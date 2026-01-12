"""
Keyword Detection Module

This module handles detection of keywords in transcribed text, including:
- Names (proper nouns)
- Addresses (street addresses)
- License plate numbers (via letters, numbers, and phonetic alphabet)
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class KeywordType(Enum):
    """Types of keywords that can be detected."""
    NAME = "name"
    ADDRESS = "address"
    LICENSE_PLATE = "license_plate"
    PHONETIC = "phonetic"
    UNIT_ID = "unit_id"
    CUSTOM = "custom"


@dataclass
class DetectedKeyword:
    """Represents a detected keyword in transcribed text."""
    keyword_type: KeywordType
    value: str
    original_text: str
    confidence: float
    start_pos: int
    end_pos: int
    metadata: dict = field(default_factory=dict)


# NATO/Police Phonetic Alphabet mappings
PHONETIC_ALPHABET = {
    # NATO phonetic alphabet
    "alpha": "A", "alfa": "A",
    "bravo": "B",
    "charlie": "C",
    "delta": "D",
    "echo": "E",
    "foxtrot": "F",
    "golf": "G",
    "hotel": "H",
    "india": "I",
    "juliet": "J", "juliett": "J",
    "kilo": "K",
    "lima": "L",
    "mike": "M",
    "november": "N",
    "oscar": "O",
    "papa": "P",
    "quebec": "Q",
    "romeo": "R",
    "sierra": "S",
    "tango": "T",
    "uniform": "U",
    "victor": "V",
    "whiskey": "W",
    "x-ray": "X", "xray": "X",
    "yankee": "Y",
    "zulu": "Z",
    # LAPD/Police phonetic alphabet (commonly used in US police)
    "adam": "A",
    "boy": "B",
    "charles": "C", "cat": "C",
    "david": "D", "dog": "D",
    "edward": "E", "easy": "E",
    "frank": "F", "fox": "F",
    "george": "G",
    "henry": "H",
    "ida": "I",
    "john": "J",
    "king": "K",
    "lincoln": "L",
    "mary": "M",
    "nora": "N",
    "ocean": "O",
    "paul": "P", "peter": "P",
    "queen": "Q",
    "robert": "R",
    "sam": "S",
    "tom": "T",
    "union": "U",
    "william": "W",
    "young": "Y",
    "zebra": "Z",
    # Numbers (spoken)
    "zero": "0",
    "one": "1",
    "two": "2", "to": "2", "too": "2",
    "three": "3",
    "four": "4", "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9", "niner": "9",
}

# Common street suffixes
STREET_SUFFIXES = {
    "street", "st", "avenue", "ave", "boulevard", "blvd", "road", "rd",
    "drive", "dr", "lane", "ln", "way", "court", "ct", "circle", "cir",
    "place", "pl", "terrace", "ter", "highway", "hwy", "freeway", "fwy",
    "parkway", "pkwy", "alley", "aly", "trail", "trl", "loop"
}

# Common directional prefixes/suffixes
DIRECTIONS = {"north", "south", "east", "west", "n", "s", "e", "w", "ne", "nw", "se", "sw"}


class KeywordDetector:
    """
    Detects keywords in transcribed text including names, addresses,
    and license plate numbers.
    """
    
    def __init__(
        self,
        custom_keywords: list[str] = None,
        detect_names: bool = True,
        detect_addresses: bool = True,
        detect_license_plates: bool = True,
        detect_phonetics: bool = True,
        detect_unit_ids: bool = True
    ):
        """
        Initialize the keyword detector.
        
        Args:
            custom_keywords: List of custom keywords to detect
            detect_names: Whether to detect names
            detect_addresses: Whether to detect addresses
            detect_license_plates: Whether to detect license plate references
            detect_phonetics: Whether to detect and decode phonetic alphabet
            detect_unit_ids: Whether to detect unit/radio IDs
        """
        self.custom_keywords = [k.lower() for k in (custom_keywords or [])]
        self.detect_names = detect_names
        self.detect_addresses = detect_addresses
        self.detect_license_plates = detect_license_plates
        self.detect_phonetics = detect_phonetics
        self.detect_unit_ids = detect_unit_ids
        
        # Compile regex patterns
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for detection."""
        # Address pattern: number + street name + suffix
        # e.g., "123 Main Street", "1500 North Oak Avenue"
        direction_pattern = f"({'|'.join(DIRECTIONS)})"
        suffix_pattern = f"({'|'.join(STREET_SUFFIXES)})"
        self.address_pattern = re.compile(
            rf"\b(\d+)\s+({direction_pattern}\s+)?(\w+(?:\s+\w+)?)\s+{suffix_pattern}\b",
            re.IGNORECASE
        )
        
        # License plate pattern - alphanumeric sequences
        # Common formats: ABC-123, ABC 123, 1ABC234, etc.
        self.plate_pattern = re.compile(
            r"\b([A-Z]{1,3}[\s\-]?\d{1,4}[\s\-]?[A-Z]{0,3}|\d{1,2}[\s\-]?[A-Z]{2,3}[\s\-]?\d{2,4})\b",
            re.IGNORECASE
        )
        
        # Unit/radio ID patterns (e.g., "Unit 51", "Adam 12", "3-Adam-15")
        self.unit_pattern = re.compile(
            r"\b(unit|car|squad|engine|truck|ambulance|medic|rescue|ladder|battalion|chief)?\s*"
            r"(\d{1,4}[\s\-]?(?:adam|baker|charlie|david|edward|frank|george|henry)?\s*\d{0,4})\b",
            re.IGNORECASE
        )
        
        # Phonetic sequence pattern - detect sequences of phonetic words
        phonetic_words = "|".join(PHONETIC_ALPHABET.keys())
        self.phonetic_pattern = re.compile(
            rf"\b((?:(?:{phonetic_words})\s*)+)\b",
            re.IGNORECASE
        )
    
    def detect_all(self, text: str) -> list[DetectedKeyword]:
        """
        Detect all types of keywords in the text.
        
        Args:
            text: Transcribed text to analyze
            
        Returns:
            List of DetectedKeyword objects
        """
        keywords = []
        
        if self.detect_addresses:
            keywords.extend(self._detect_addresses(text))
        
        if self.detect_license_plates:
            keywords.extend(self._detect_license_plates(text))
        
        if self.detect_phonetics:
            keywords.extend(self._detect_phonetics(text))
        
        if self.detect_unit_ids:
            keywords.extend(self._detect_unit_ids(text))
        
        if self.detect_names:
            keywords.extend(self._detect_names(text))
        
        if self.custom_keywords:
            keywords.extend(self._detect_custom_keywords(text))
        
        # Sort by position in text
        keywords.sort(key=lambda k: k.start_pos)
        
        return keywords
    
    def _detect_addresses(self, text: str) -> list[DetectedKeyword]:
        """Detect street addresses in text."""
        keywords = []
        
        for match in self.address_pattern.finditer(text):
            keywords.append(DetectedKeyword(
                keyword_type=KeywordType.ADDRESS,
                value=match.group(0),
                original_text=match.group(0),
                confidence=0.8,
                start_pos=match.start(),
                end_pos=match.end(),
                metadata={
                    "number": match.group(1),
                    "direction": match.group(2),
                    "street_name": match.group(4) if match.group(4) else match.group(3),
                    "suffix": match.group(5) if match.lastindex >= 5 else ""
                }
            ))
        
        return keywords
    
    def _detect_license_plates(self, text: str) -> list[DetectedKeyword]:
        """Detect potential license plate numbers in text."""
        keywords = []
        
        for match in self.plate_pattern.finditer(text):
            plate_value = match.group(1).upper().replace(" ", "").replace("-", "")
            
            # Filter out common false positives
            if len(plate_value) >= 4 and len(plate_value) <= 8:
                keywords.append(DetectedKeyword(
                    keyword_type=KeywordType.LICENSE_PLATE,
                    value=plate_value,
                    original_text=match.group(0),
                    confidence=0.6,  # Lower confidence - needs verification
                    start_pos=match.start(),
                    end_pos=match.end()
                ))
        
        return keywords
    
    def _detect_phonetics(self, text: str) -> list[DetectedKeyword]:
        """Detect and decode phonetic alphabet sequences."""
        keywords = []
        
        # Find sequences of phonetic words
        words = text.lower().split()
        current_sequence = []
        sequence_start = 0
        pos = 0
        
        for i, word in enumerate(words):
            # Clean the word
            clean_word = re.sub(r'[^\w\-]', '', word.lower())
            
            if clean_word in PHONETIC_ALPHABET:
                if not current_sequence:
                    # Calculate approximate position
                    sequence_start = text.lower().find(word, pos)
                current_sequence.append((clean_word, word))
            else:
                # End of sequence
                if len(current_sequence) >= 2:  # At least 2 phonetic words
                    decoded = "".join(PHONETIC_ALPHABET[w[0]] for w in current_sequence)
                    original = " ".join(w[1] for w in current_sequence)
                    end_pos = sequence_start + len(original)
                    
                    keywords.append(DetectedKeyword(
                        keyword_type=KeywordType.PHONETIC,
                        value=decoded,
                        original_text=original,
                        confidence=0.9,
                        start_pos=sequence_start,
                        end_pos=end_pos,
                        metadata={"decoded_from": [w[0] for w in current_sequence]}
                    ))
                
                current_sequence = []
            
            pos = text.lower().find(word, pos) + len(word)
        
        # Handle sequence at end of text
        if len(current_sequence) >= 2:
            decoded = "".join(PHONETIC_ALPHABET[w[0]] for w in current_sequence)
            original = " ".join(w[1] for w in current_sequence)
            
            keywords.append(DetectedKeyword(
                keyword_type=KeywordType.PHONETIC,
                value=decoded,
                original_text=original,
                confidence=0.9,
                start_pos=sequence_start,
                end_pos=sequence_start + len(original),
                metadata={"decoded_from": [w[0] for w in current_sequence]}
            ))
        
        return keywords
    
    def _detect_unit_ids(self, text: str) -> list[DetectedKeyword]:
        """Detect unit/radio identification numbers."""
        keywords = []
        
        for match in self.unit_pattern.finditer(text):
            if match.group(2):  # Must have a number
                keywords.append(DetectedKeyword(
                    keyword_type=KeywordType.UNIT_ID,
                    value=match.group(0).strip(),
                    original_text=match.group(0),
                    confidence=0.7,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    metadata={
                        "unit_type": match.group(1) if match.group(1) else "unit",
                        "identifier": match.group(2)
                    }
                ))
        
        return keywords
    
    def _detect_names(self, text: str) -> list[DetectedKeyword]:
        """
        Detect potential names in text using capitalization patterns.
        
        Note: This is a heuristic approach. For better accuracy,
        consider using a Named Entity Recognition (NER) model.
        """
        keywords = []
        
        # Keywords that often precede names
        name_indicators = [
            "named", "name", "called", "known as", "suspect", "victim", 
            "witness", "driver", "passenger", "subject", "individual", 
            "person", "male", "female", "man", "woman", "mr", "mrs", 
            "ms", "miss", "dr", "officer"
        ]
        
        # Pattern to find indicator word followed by capitalized name(s)
        for indicator in name_indicators:
            # Match indicator followed by 1-3 capitalized words
            pattern = re.compile(
                rf'\b{re.escape(indicator)}\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){{0,2}})',
                re.IGNORECASE
            )
            
            for match in pattern.finditer(text):
                keywords.append(DetectedKeyword(
                    keyword_type=KeywordType.NAME,
                    value=match.group(1),
                    original_text=match.group(0),
                    confidence=0.5,  # Lower confidence - needs context
                    start_pos=match.start(),
                    end_pos=match.end(),
                    metadata={"indicator": indicator}
                ))
        
        return keywords
    
    def _detect_custom_keywords(self, text: str) -> list[DetectedKeyword]:
        """Detect custom keywords in text."""
        keywords = []
        text_lower = text.lower()
        
        for keyword in self.custom_keywords:
            start = 0
            while True:
                pos = text_lower.find(keyword, start)
                if pos == -1:
                    break
                
                keywords.append(DetectedKeyword(
                    keyword_type=KeywordType.CUSTOM,
                    value=keyword,
                    original_text=text[pos:pos + len(keyword)],
                    confidence=1.0,
                    start_pos=pos,
                    end_pos=pos + len(keyword)
                ))
                
                start = pos + 1
        
        return keywords
    
    def decode_phonetic_sequence(self, text: str) -> str:
        """
        Decode a phonetic alphabet sequence to letters/numbers.
        
        Args:
            text: Text containing phonetic words
            
        Returns:
            Decoded string
        """
        result = []
        for word in text.lower().split():
            clean_word = re.sub(r'[^\w\-]', '', word)
            if clean_word in PHONETIC_ALPHABET:
                result.append(PHONETIC_ALPHABET[clean_word])
        return "".join(result)


class KeywordAlert:
    """
    Manages alerts based on detected keywords.
    """
    
    def __init__(
        self,
        alert_on_types: list[KeywordType] = None,
        min_confidence: float = 0.5,
        callback=None
    ):
        """
        Initialize the keyword alert system.
        
        Args:
            alert_on_types: List of KeywordTypes to alert on (default: all)
            min_confidence: Minimum confidence threshold for alerts
            callback: Optional callback function for alerts
        """
        self.alert_on_types = alert_on_types or list(KeywordType)
        self.min_confidence = min_confidence
        self.callback = callback
    
    def check_keywords(self, keywords: list[DetectedKeyword]) -> list[DetectedKeyword]:
        """
        Check detected keywords against alert criteria.
        
        Args:
            keywords: List of detected keywords
            
        Returns:
            List of keywords that triggered alerts
        """
        alerts = []
        
        for keyword in keywords:
            if (keyword.keyword_type in self.alert_on_types and 
                keyword.confidence >= self.min_confidence):
                alerts.append(keyword)
                
                if self.callback:
                    self.callback(keyword)
        
        return alerts
