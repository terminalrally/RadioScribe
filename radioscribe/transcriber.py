"""
Audio Transcription Module

This module handles speech-to-text transcription of audio recordings
using various transcription backends (Whisper, etc.).
"""

import io
import logging
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    """Result of audio transcription."""
    text: str
    confidence: float
    language: str
    duration: float
    segments: list  # List of segment dicts with timing info
    
    def __str__(self):
        return self.text


class TranscriptionBackend(ABC):
    """Abstract base class for transcription backends."""
    
    @abstractmethod
    def transcribe(self, audio_data: bytes, audio_format: str = "m4a") -> TranscriptionResult:
        """
        Transcribe audio data to text.
        
        Args:
            audio_data: Raw audio file bytes
            audio_format: Format of the audio file (e.g., "m4a", "mp3", "wav")
            
        Returns:
            TranscriptionResult with the transcribed text
        """
        pass


class WhisperBackend(TranscriptionBackend):
    """
    OpenAI Whisper-based transcription backend.
    
    Uses the faster-whisper library for efficient CPU/GPU inference.
    """
    
    def __init__(
        self, 
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "en"
    ):
        """
        Initialize the Whisper transcription backend.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large-v2, large-v3)
            device: Device to run on ("cpu", "cuda", or "auto")
            compute_type: Compute type ("int8", "float16", "float32", or "auto")
            language: Language code (default: "en" for English)
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.model = None
        
    def _load_model(self):
        """Lazy-load the Whisper model."""
        if self.model is None:
            try:
                from faster_whisper import WhisperModel
                
                logger.info(f"Loading Whisper model: {self.model_size}")
                
                # Determine compute type
                if self.compute_type == "auto":
                    if self.device == "cuda":
                        compute_type = "float16"
                    else:
                        compute_type = "int8"
                else:
                    compute_type = self.compute_type
                
                # Determine device
                device = self.device
                if device == "auto":
                    try:
                        import torch
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                    except ImportError:
                        device = "cpu"
                
                self.model = WhisperModel(
                    self.model_size,
                    device=device,
                    compute_type=compute_type
                )
                logger.info(f"Whisper model loaded on {device}")
                
            except ImportError:
                raise ImportError(
                    "faster-whisper is required. Install with: pip install faster-whisper"
                )
    
    def transcribe(self, audio_data: bytes, audio_format: str = "m4a") -> TranscriptionResult:
        """Transcribe audio data using Whisper, with fallback to default language if detection is low confidence."""
        self._load_model()

        def run_transcription(language_override=None):
            # Write audio to a temporary file (faster-whisper needs a file path)
            with tempfile.NamedTemporaryFile(suffix=f".{audio_format}", delete=False) as f:
                f.write(audio_data)
                temp_path = f.name
            try:
                segments, info = self.model.transcribe(
                    temp_path,
                    language=language_override or self.language,
                    beam_size=5,
                    best_of=5,
                    vad_filter=True,  # Filter out silence
                    vad_parameters=dict(
                        min_silence_duration_ms=500,
                        speech_pad_ms=200
                    )
                )
                # Collect segments
                segment_list = []
                full_text_parts = []
                for segment in segments:
                    segment_dict = {
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text.strip(),
                        "confidence": segment.avg_logprob
                    }
                    segment_list.append(segment_dict)
                    full_text_parts.append(segment.text.strip())
                full_text = " ".join(full_text_parts)
                # Calculate average confidence
                if segment_list:
                    avg_confidence = sum(s["confidence"] for s in segment_list) / len(segment_list)
                    # Convert log probability to approximate confidence score (0-1)
                    avg_confidence = min(1.0, max(0.0, 1.0 + (avg_confidence / 4.0)))
                else:
                    avg_confidence = 0.0
                return TranscriptionResult(
                    text=full_text,
                    confidence=avg_confidence,
                    language=info.language or language_override or self.language or "unknown",
                    duration=info.duration,
                    segments=segment_list
                ), getattr(info, "language_probability", 1.0)
            finally:
                # Clean up temp file
                os.unlink(temp_path)

        # First pass: try with language detection
        result, lang_prob = run_transcription(language_override=None)
        # If language probability is available and low, fallback to default language
        # Threshold can be adjusted; 0.7 is a reasonable default
        if lang_prob is not None and lang_prob < 0.7:
            logger.warning(f"Low language detection confidence ({lang_prob:.2f}) for language '{result.language}'. Retrying with default language '{self.language}'.")
            result, _ = run_transcription(language_override=self.language)
        return result


class OpenAIWhisperBackend(TranscriptionBackend):
    """
    OpenAI API-based Whisper transcription backend.
    
    Uses the OpenAI API for cloud-based transcription.
    Requires an OpenAI API key.
    """
    
    def __init__(self, api_key: str = None, model: str = "whisper-1"):
        """
        Initialize the OpenAI Whisper API backend.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model to use (currently only "whisper-1" is available)
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self.client = None
        
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
    
    def _get_client(self):
        """Get or create the OpenAI client."""
        if self.client is None:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError(
                    "openai package is required. Install with: pip install openai"
                )
        return self.client
    
    def transcribe(self, audio_data: bytes, audio_format: str = "m4a") -> TranscriptionResult:
        """Transcribe audio data using OpenAI API."""
        client = self._get_client()
        
        # Create a file-like object
        audio_file = io.BytesIO(audio_data)
        audio_file.name = f"audio.{audio_format}"
        
        # Call the API
        response = client.audio.transcriptions.create(
            model=self.model,
            file=audio_file,
            response_format="verbose_json"
        )
        
        # Parse response
        segments = []
        if hasattr(response, "segments") and response.segments:
            for seg in response.segments:
                segments.append({
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                    "text": seg.get("text", "").strip(),
                    "confidence": seg.get("avg_logprob", 0)
                })
        
        return TranscriptionResult(
            text=response.text,
            confidence=0.9,  # API doesn't provide overall confidence
            language=getattr(response, "language", "en"),
            duration=getattr(response, "duration", 0),
            segments=segments
        )


class Transcriber:
    """
    Main transcription interface that wraps various backends.
    """
    
    def __init__(self, backend: TranscriptionBackend = None):
        """
        Initialize the transcriber.
        
        Args:
            backend: Transcription backend to use. Defaults to WhisperBackend.
        """
        self.backend = backend or WhisperBackend()
    
    @classmethod
    def from_config(cls, config: dict) -> "Transcriber":
        """
        Create a Transcriber from configuration dictionary.
        
        Args:
            config: Configuration dict with keys like:
                - backend: "whisper" or "openai"
                - model_size: Whisper model size (for local whisper)
                - api_key: OpenAI API key (for OpenAI backend)
                - device: Device to run on
                
        Returns:
            Configured Transcriber instance
        """
        backend_type = config.get("backend", "whisper").lower()
        
        if backend_type == "openai":
            backend = OpenAIWhisperBackend(
                api_key=config.get("api_key"),
                model=config.get("model", "whisper-1")
            )
        else:  # Default to local Whisper
            backend = WhisperBackend(
                model_size=config.get("model_size", "base"),
                device=config.get("device", "auto"),
                compute_type=config.get("compute_type", "auto"),
                language=config.get("language", "en")
            )
        
        return cls(backend=backend)
    
    def transcribe(self, audio_data: bytes, audio_format: str = "m4a") -> TranscriptionResult:
        """
        Transcribe audio data.
        
        Args:
            audio_data: Raw audio file bytes
            audio_format: Format of the audio (e.g., "m4a", "mp3", "wav")
            
        Returns:
            TranscriptionResult with the transcribed text
        """
        logger.debug(f"Transcribing {len(audio_data)} bytes of {audio_format} audio")
        result = self.backend.transcribe(audio_data, audio_format)
        logger.debug(f"Transcription complete: {len(result.text)} characters")
        return result
