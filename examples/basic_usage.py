#!/usr/bin/env python3
"""
Example: Basic RadioScribe Usage

This example demonstrates how to use RadioScribe to monitor
a radio system, transcribe calls, and detect keywords.
"""

import logging
import signal
import sys

from radioscribe.monitor import RadioScribeMonitor, CallRecord
from radioscribe.transcriber import Transcriber, WhisperBackend
from radioscribe.keyword_detector import KeywordDetector, DetectedKeyword, KeywordType


def main():
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    
    # Configure transcription
    # Using 'base' model for balance of speed and accuracy
    # Options: tiny, base, small, medium, large-v2, large-v3
    transcriber = Transcriber(
        backend=WhisperBackend(
            model_size="base",
            device="auto",  # Uses GPU if available, else CPU
            language="en"   # Force English for better accuracy
        )
    )
    
    # Configure keyword detection
    keyword_detector = KeywordDetector(
        custom_keywords=["pursuit", "shots fired", "officer down", "code 3"],
        detect_names=True,
        detect_addresses=True,
        detect_license_plates=True,
        detect_phonetics=True,  # Decode Alpha Bravo Charlie -> ABC
        detect_unit_ids=True
    )
    
    # Callback when a call is fully processed
    def on_call_processed(record: CallRecord):
        tg_name = record.talkgroup.alpha_tag if record.talkgroup else f"TG{record.call.talkgroup_num}"
        print(f"\n{'='*60}")
        print(f"📻 {tg_name} | {record.call.time.strftime('%H:%M:%S')}")
        print(f"Duration: {record.call.length:.1f}s | Freq: {record.call.freq/1e6:.4f} MHz")
        print(f"\n📝 {record.transcription.text if record.transcription else '(no transcription)'}")
        
        if record.keywords:
            print(f"\n🔍 Detected Keywords:")
            for kw in record.keywords:
                print(f"   • {kw.keyword_type.value}: {kw.value}")
    
    # Callback when a keyword is detected (for alerts)
    def on_keyword_alert(record: CallRecord, keyword: DetectedKeyword):
        # Example: Send alert for high-priority keywords
        high_priority = [KeywordType.LICENSE_PLATE, KeywordType.PHONETIC, KeywordType.ADDRESS]
        
        if keyword.keyword_type in high_priority:
            print(f"\n⚠️  ALERT: {keyword.keyword_type.value.upper()} detected!")
            print(f"   Value: {keyword.value}")
            print(f"   Original: '{keyword.original_text}'")
            # Here you could send notifications, log to database, etc.
    
    # Create the monitor
    # Replace 'chi_cpd' with your preferred system
    # Use --list-systems to see available systems
    monitor = RadioScribeMonitor(
        system_short_name="chi_cpd",  # Chicago Police Department
        transcriber=transcriber,
        keyword_detector=keyword_detector,
        poll_interval=10.0,  # Check for new calls every 10 seconds
        output_dir="./transcripts",  # Save transcripts here
        on_call_processed=on_call_processed,
        on_keyword_alert=on_keyword_alert,
        # Optional: Filter to specific talkgroups
        # talkgroup_filter=[1234, 5678]
    )
    
    # Handle Ctrl+C gracefully
    def signal_handler(signum, frame):
        print("\n\nShutting down...")
        monitor.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("="*60)
    print("RadioScribe - OpenMHz Audio Monitor & Transcriber")
    print("="*60)
    print(f"\nMonitoring system: {monitor.system_short_name}")
    print("Press Ctrl+C to stop\n")
    
    # Start monitoring (blocking)
    monitor.start(blocking=True)


if __name__ == "__main__":
    main()
