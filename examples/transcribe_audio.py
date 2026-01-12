#!/usr/bin/env python3
"""
Example: Standalone Transcription

This example shows how to transcribe a single audio file
or audio from a URL without using the full monitoring system.
"""

import sys
from pathlib import Path

from radioscribe.transcriber import Transcriber, WhisperBackend
from radioscribe.keyword_detector import KeywordDetector


def transcribe_file(audio_path: str):
    """Transcribe a local audio file."""
    
    print(f"Loading audio from: {audio_path}")
    
    # Read the audio file
    with open(audio_path, "rb") as f:
        audio_data = f.read()
    
    # Determine format from extension
    suffix = Path(audio_path).suffix.lower().lstrip(".")
    audio_format = suffix if suffix in ["m4a", "mp3", "wav", "flac", "ogg"] else "m4a"
    
    # Create transcriber
    transcriber = Transcriber(
        backend=WhisperBackend(
            model_size="base",
            language="en"
        )
    )
    
    print("Transcribing...")
    result = transcriber.transcribe(audio_data, audio_format)
    
    print(f"\n{'='*60}")
    print("TRANSCRIPTION")
    print(f"{'='*60}")
    print(f"\n{result.text}\n")
    print(f"Duration: {result.duration:.2f}s")
    print(f"Confidence: {result.confidence:.2%}")
    print(f"Language: {result.language}")
    
    # Detect keywords
    if result.text:
        print(f"\n{'='*60}")
        print("DETECTED KEYWORDS")
        print(f"{'='*60}\n")
        
        detector = KeywordDetector()
        keywords = detector.detect_all(result.text)
        
        if keywords:
            for kw in keywords:
                print(f"  [{kw.keyword_type.value}] {kw.value}")
                if kw.value != kw.original_text:
                    print(f"      Original: '{kw.original_text}'")
        else:
            print("  No keywords detected")
    
    return result


def transcribe_url(url: str):
    """Download and transcribe audio from a URL."""
    import requests
    
    print(f"Downloading audio from: {url}")
    
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    audio_data = response.content
    
    # Guess format from URL
    if ".mp3" in url.lower():
        audio_format = "mp3"
    elif ".wav" in url.lower():
        audio_format = "wav"
    else:
        audio_format = "m4a"
    
    # Create transcriber
    transcriber = Transcriber(
        backend=WhisperBackend(
            model_size="base",
            language="en"
        )
    )
    
    print("Transcribing...")
    result = transcriber.transcribe(audio_data, audio_format)
    
    print(f"\n{'='*60}")
    print("TRANSCRIPTION")
    print(f"{'='*60}")
    print(f"\n{result.text}\n")
    print(f"Duration: {result.duration:.2f}s")
    print(f"Confidence: {result.confidence:.2%}")
    
    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe_audio.py <audio_file_or_url>")
        print("\nExamples:")
        print("  python transcribe_audio.py recording.m4a")
        print("  python transcribe_audio.py https://example.com/audio.mp3")
        sys.exit(1)
    
    source = sys.argv[1]
    
    if source.startswith("http://") or source.startswith("https://"):
        transcribe_url(source)
    else:
        transcribe_file(source)


if __name__ == "__main__":
    main()
