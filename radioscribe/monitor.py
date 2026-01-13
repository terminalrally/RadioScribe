"""
RadioScribe Monitor

Main application that monitors OpenMHz for new audio recordings,
transcribes them, and detects keywords.
"""

import json
import logging
import os
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from typing import Callable, Optional

from .keyword_detector import DetectedKeyword, KeywordAlert, KeywordDetector, KeywordType
from .openmhz_client import Call, OpenMHZClient, System, Talkgroup
from .transcriber import Transcriber, TranscriptionResult

# Optional Elasticsearch support
try:
    from .elasticsearch_output import ElasticsearchConfig, ElasticsearchOutput
    ELASTICSEARCH_AVAILABLE = True
except ImportError:
    ELASTICSEARCH_AVAILABLE = False
    ElasticsearchConfig = None
    ElasticsearchOutput = None

logger = logging.getLogger(__name__)


class CallRecord:
    """Extended call record with transcription and keyword data."""
    
    def __init__(
        self,
        call: Call,
        transcription: TranscriptionResult = None,
        keywords: list[DetectedKeyword] = None,
        talkgroup: Talkgroup = None
    ):
        self.call = call
        self.transcription = transcription
        self.keywords = keywords or []
        self.talkgroup = talkgroup
        self.processed_at = datetime.now()
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "call_id": self.call.id,
            "short_name": self.call.short_name,
            "talkgroup_num": self.call.talkgroup_num,
            "talkgroup_name": self.talkgroup.alpha_tag if self.talkgroup else None,
            "time": self.call.time.isoformat() if self.call.time else None,
            "duration": self.call.length,
            "frequency": self.call.freq,
            "audio_url": self.call.url,
            "transcription": {
                "text": self.transcription.text if self.transcription else None,
                "confidence": self.transcription.confidence if self.transcription else None,
                "language": self.transcription.language if self.transcription else None,
            } if self.transcription else None,
            "keywords": [
                {
                    "type": kw.keyword_type.value,
                    "value": kw.value,
                    "original_text": kw.original_text,
                    "confidence": kw.confidence
                }
                for kw in self.keywords
            ],
            "processed_at": self.processed_at.isoformat()
        }
    
    def __str__(self):
        tg_name = self.talkgroup.alpha_tag if self.talkgroup else f"TG{self.call.talkgroup_num}"
        return f"[{self.call.time}] {tg_name}: {self.transcription.text if self.transcription else '(no transcription)'}"


class RadioScribeMonitor:
    """
    Main monitoring application that orchestrates:
    - Fetching new calls from OpenMHz
    - Downloading and transcribing audio
    - Detecting keywords
    - Outputting results
    """
    
    def __init__(
        self,
        system_short_name: str,
        transcriber: Transcriber = None,
        keyword_detector: KeywordDetector = None,
        openmhz_client: OpenMHZClient = None,
        poll_interval: float = 10.0,
        output_dir: str = None,
        on_call_processed: Callable[[CallRecord], None] = None,
        on_keyword_alert: Callable[[CallRecord, DetectedKeyword], None] = None,
        talkgroup_filter: list[int] = None,
        elasticsearch_config: "ElasticsearchConfig" = None
    ):
        """
        Initialize the RadioScribe monitor.
        
        Args:
            system_short_name: OpenMHz system short name to monitor
            transcriber: Transcriber instance (defaults to WhisperBackend)
            keyword_detector: KeywordDetector instance
            openmhz_client: OpenMHZClient instance
            poll_interval: Seconds between polling for new calls
            output_dir: Directory to save transcription logs
            on_call_processed: Callback when a call is processed
            on_keyword_alert: Callback when a keyword alert is triggered
            talkgroup_filter: Optional list of talkgroup numbers to monitor
            elasticsearch_config: Optional ElasticsearchConfig for ES output
        """
        self.system_short_name = system_short_name.lower()
        self.poll_interval = poll_interval
        self.output_dir = Path(output_dir) if output_dir else None
        self.on_call_processed = on_call_processed
        self.on_keyword_alert = on_keyword_alert
        self.talkgroup_filter = set(talkgroup_filter) if talkgroup_filter else None
        
        # Initialize components
        self.client = openmhz_client or OpenMHZClient()
        self.transcriber = transcriber or Transcriber()
        self.keyword_detector = keyword_detector or KeywordDetector()
        
        # Initialize Elasticsearch output if configured
        self.elasticsearch_output = None
        if elasticsearch_config:
            if not ELASTICSEARCH_AVAILABLE:
                raise ImportError(
                    "elasticsearch package is required for Elasticsearch output. "
                    "Install it with: pip install 'radioscribe[elasticsearch]'"
                )
            self.elasticsearch_output = ElasticsearchOutput(elasticsearch_config)
            logger.info(f"Elasticsearch output enabled: {elasticsearch_config.index_name}")
        
        # State
        self._stop_event = Event()
        self._last_call_time = None
        self._processed_call_ids = set()
        self._talkgroups = {}  # num -> Talkgroup
        self._system_info = None
        
        # Create output directory
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _load_talkgroups(self):
        """Load talkgroup information for the system."""
        try:
            talkgroups = self.client.get_talkgroups(self.system_short_name)
            self._talkgroups = {tg.num: tg for tg in talkgroups}
            logger.info(f"Loaded {len(self._talkgroups)} talkgroups")
        except Exception as e:
            logger.warning(f"Failed to load talkgroups: {e}")
    
    def _load_system_info(self):
        """Load system information."""
        try:
            systems = self.client.get_systems()
            for system in systems:
                if system.short_name.lower() == self.system_short_name:
                    self._system_info = system
                    logger.info(f"Monitoring system: {system.name} ({system.short_name})")
                    return
            logger.warning(f"System '{self.system_short_name}' not found")
        except Exception as e:
            logger.warning(f"Failed to load system info: {e}")
    
    def _should_process_call(self, call: Call) -> bool:
        """Check if a call should be processed."""
        # Skip already processed calls
        if call.id in self._processed_call_ids:
            return False
        
        # Apply talkgroup filter if set
        if self.talkgroup_filter and call.talkgroup_num not in self.talkgroup_filter:
            return False
        
        # Skip very short calls (less than 1 second)
        if call.length < 1.0:
            return False
        
        return True
    
    def _process_call(self, call: Call) -> Optional[CallRecord]:
        """
        Process a single call: download, transcribe, and detect keywords.
        
        Args:
            call: The Call to process
            
        Returns:
            CallRecord with transcription and keywords, or None on failure
        """
        logger.info(f"Processing call {call.id} from TG{call.talkgroup_num}")
        
        try:
            # Download audio
            audio_data = self.client.download_audio(call)
            
            # Determine audio format from URL
            audio_format = "m4a"
            if call.url:
                if ".mp3" in call.url.lower():
                    audio_format = "mp3"
                elif ".wav" in call.url.lower():
                    audio_format = "wav"
            
            # Transcribe
            transcription = self.transcriber.transcribe(audio_data, audio_format)
            
            # Detect keywords
            keywords = []
            if transcription.text:
                keywords = self.keyword_detector.detect_all(transcription.text)
            
            # Get talkgroup info
            talkgroup = self._talkgroups.get(call.talkgroup_num)
            
            # Create record
            record = CallRecord(
                call=call,
                transcription=transcription,
                keywords=keywords,
                talkgroup=talkgroup
            )
            
            # Mark as processed
            self._processed_call_ids.add(call.id)
            
            # Limit the size of processed IDs set
            if len(self._processed_call_ids) > 10000:
                # Remove oldest entries (approximately)
                self._processed_call_ids = set(list(self._processed_call_ids)[-5000:])
            
            return record
            
        except Exception as e:
            logger.error(f"Error processing call {call.id}: {e}")
            return None
    
    def _handle_processed_call(self, record: CallRecord):
        """Handle a processed call record."""
        # Log the transcription
        tg_num = record.call.talkgroup_num
        tg_name = record.talkgroup.alpha_tag if record.talkgroup else ""
        if tg_name:
            tg_label = f"{tg_name} ({tg_num})"
        else:
            tg_label = f"TG{tg_num}"
        logger.info(f"[{tg_label}] {record.transcription.text if record.transcription else '(empty)'}")
        
        # Log keywords
        if record.keywords:
            for kw in record.keywords:
                logger.info(f"  -> {kw.keyword_type.value}: {kw.value}")
                
                # Trigger keyword alert callback
                if self.on_keyword_alert:
                    self.on_keyword_alert(record, kw)
        
        # Call the processed callback
        if self.on_call_processed:
            self.on_call_processed(record)
        
        # Save to output file if configured
        if self.output_dir:
            self._save_record(record)
        
        # Index to Elasticsearch if configured
        if self.elasticsearch_output:
            try:
                self.elasticsearch_output.index_call_record(record)
            except Exception as e:
                logger.error(f"Failed to index to Elasticsearch: {e}")
    
    def _save_record(self, record: CallRecord):
        """Save a call record to the output directory."""
        # Create daily log file
        date_str = record.call.time.strftime("%Y-%m-%d")
        log_file = self.output_dir / f"transcripts_{date_str}.jsonl"
        
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
    
    def _poll_loop(self):
        """Main polling loop."""
        logger.info(f"Starting polling loop (interval: {self.poll_interval}s)")
        
        while not self._stop_event.is_set():
            try:
                # Fetch new calls
                if self._last_call_time:
                    calls = self.client.get_newer_calls(
                        self.system_short_name,
                        self._last_call_time
                    )
                else:
                    # Initial fetch - get latest calls
                    calls = self.client.get_calls(self.system_short_name)
                
                # Process calls (oldest first)
                calls.sort(key=lambda c: c.time)
                
                for call in calls:
                    if self._stop_event.is_set():
                        break
                    
                    if self._should_process_call(call):
                        record = self._process_call(call)
                        if record:
                            self._handle_processed_call(record)
                    
                    # Update last call time
                    call_time_ms = int(call.time.timestamp() * 1000)
                    if self._last_call_time is None or call_time_ms > self._last_call_time:
                        self._last_call_time = call_time_ms
                
            except Exception as e:
                logger.error(f"Error in poll loop: {e}")
            
            # Wait for next poll
            self._stop_event.wait(self.poll_interval)
    
    def start(self, blocking: bool = True):
        """
        Start the monitoring loop.
        
        Args:
            blocking: If True, blocks until stop() is called.
                      If False, runs in a background thread.
        """
        logger.info(f"Starting RadioScribe monitor for system: {self.system_short_name}")
        
        # Load system info and talkgroups
        self._load_system_info()
        self._load_talkgroups()
        
        self._stop_event.clear()
        
        if blocking:
            self._poll_loop()
        else:
            self._thread = Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
    
    def stop(self):
        """Stop the monitoring loop."""
        logger.info("Stopping RadioScribe monitor")
        self._stop_event.set()
        
        # Close Elasticsearch connection
        if self.elasticsearch_output:
            self.elasticsearch_output.close()


def create_monitor_from_config(config: dict) -> RadioScribeMonitor:
    """
    Create a RadioScribeMonitor from a configuration dictionary.
    
    Args:
        config: Configuration dictionary with keys:
            - system: System short name (required)
            - poll_interval: Polling interval in seconds
            - output_dir: Output directory path
            - transcription: Transcription config dict
            - keywords: Keyword detection config dict
            - talkgroups: List of talkgroup numbers to filter
            - elasticsearch: Elasticsearch config dict with keys:
                - enabled: Whether to enable Elasticsearch output
                - hosts: List of Elasticsearch hosts
                - index_name: Index name (default: "radioscribe")
                - username: Basic auth username
                - password: Basic auth password
                - api_key: API key for authentication
                - cloud_id: Elastic Cloud ID
                - ca_certs: Path to CA certificates
                - verify_certs: Whether to verify SSL certs
            
    Returns:
        Configured RadioScribeMonitor instance
    """
    # Create transcriber
    transcriber_config = config.get("transcription", {})
    transcriber = Transcriber.from_config(transcriber_config)
    
    # Create keyword detector
    keyword_config = config.get("keywords", {})
    keyword_detector = KeywordDetector(
        custom_keywords=keyword_config.get("custom_keywords", []),
        detect_names=keyword_config.get("detect_names", True),
        detect_addresses=keyword_config.get("detect_addresses", True),
        detect_license_plates=keyword_config.get("detect_license_plates", True),
        detect_phonetics=keyword_config.get("detect_phonetics", True),
        detect_unit_ids=keyword_config.get("detect_unit_ids", True)
    )
    
    # Create client
    client_config = config.get("client", {})
    client = OpenMHZClient(
        base_url=client_config.get("base_url"),
        request_delay=client_config.get("request_delay", 1.0)
    )
    
    # Create Elasticsearch config if enabled
    elasticsearch_config = None
    es_config = config.get("elasticsearch", {})
    if es_config.get("enabled", False):
        if not ELASTICSEARCH_AVAILABLE:
            logger.warning(
                "Elasticsearch output enabled in config but elasticsearch package not installed. "
                "Install it with: pip install 'radioscribe[elasticsearch]'"
            )
        else:
            elasticsearch_config = ElasticsearchConfig.from_dict(es_config)
    
    # Create monitor
    monitor = RadioScribeMonitor(
        system_short_name=config["system"],
        transcriber=transcriber,
        keyword_detector=keyword_detector,
        openmhz_client=client,
        poll_interval=config.get("poll_interval", 10.0),
        output_dir=config.get("output_dir"),
        talkgroup_filter=config.get("talkgroups"),
        elasticsearch_config=elasticsearch_config
    )
    
    return monitor


def main():
    """Main entry point for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="RadioScribe - Monitor and transcribe OpenMHz audio"
    )
    parser.add_argument(
        "system",
        nargs="?",  # Make optional for --list-systems
        help="OpenMHz system short name to monitor"
    )
    parser.add_argument(
        "-c", "--config",
        help="Path to configuration file (JSON)"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output directory for transcripts"
    )
    parser.add_argument(
        "-i", "--interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds (default: 10)"
    )
    parser.add_argument(
        "-m", "--model",
        default="base",
        help="Whisper model size (tiny, base, small, medium, large-v2, large-v3)"
    )
    parser.add_argument(
        "-t", "--talkgroups",
        nargs="+",
        type=int,
        help="Talkgroup numbers to monitor (space-separated)"
    )
    parser.add_argument(
        "-k", "--keywords",
        nargs="+",
        help="Custom keywords to detect (space-separated)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--openai",
        action="store_true",
        help="Use OpenAI Whisper API instead of local model"
    )
    parser.add_argument(
        "--list-systems",
        action="store_true",
        help="List available systems and exit"
    )
    parser.add_argument(
        "--list-talkgroups",
        action="store_true",
        help="List talkgroups for the specified system and exit"
    )
    
    # Elasticsearch arguments
    parser.add_argument(
        "--elasticsearch",
        nargs="+",
        metavar="HOST",
        help="Elasticsearch host(s) to output to (e.g., http://localhost:9200)"
    )
    parser.add_argument(
        "--es-index",
        default="radioscribe",
        help="Elasticsearch index name (default: radioscribe)"
    )
    parser.add_argument(
        "--es-user",
        help="Elasticsearch username for basic auth"
    )
    parser.add_argument(
        "--es-password",
        help="Elasticsearch password for basic auth"
    )
    parser.add_argument(
        "--es-api-key",
        help="Elasticsearch API key for authentication"
    )
    parser.add_argument(
        "--es-cloud-id",
        help="Elastic Cloud ID for cloud deployments"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # List systems if requested
    if args.list_systems:
        client = OpenMHZClient()
        systems = client.get_systems()
        print("\nAvailable OpenMHz Systems:")
        print("-" * 60)
        for system in sorted(systems, key=lambda s: s.short_name):
            print(f"  {system.short_name:20} - {system.name}")
        print()
        return
    
    # List talkgroups if requested
    if args.list_talkgroups:
        if not args.system:
            parser.error("--list-talkgroups requires a system name")
        client = OpenMHZClient()
        talkgroups = client.get_talkgroups(args.system)
        print(f"\nTalkgroups for system '{args.system}':")
        print("-" * 80)
        print(f"  {'NUM':<10} {'ALPHA TAG':<25} {'GROUP':<20} {'DESCRIPTION'}")
        print("-" * 80)
        for tg in sorted(talkgroups, key=lambda t: t.num):
            print(f"  {tg.num:<10} {tg.alpha_tag:<25} {tg.group:<20} {tg.description}")
        print(f"\nTotal: {len(talkgroups)} talkgroups")
        print()
        return
    
    # Require system argument if not listing systems
    if not args.system:
        parser.error("the following arguments are required: system")
    
    # Load config file if provided
    config = {}
    if args.config:
        with open(args.config) as f:
            config = json.load(f)
    
    # Override config with command-line arguments
    config["system"] = args.system
    config["poll_interval"] = args.interval
    
    if args.output:
        config["output_dir"] = args.output
    
    if args.talkgroups:
        config["talkgroups"] = args.talkgroups
    
    # Transcription config
    if "transcription" not in config:
        config["transcription"] = {}
    
    if args.openai:
        config["transcription"]["backend"] = "openai"
    else:
        config["transcription"]["backend"] = "whisper"
        config["transcription"]["model_size"] = args.model
    
    # Keyword config
    if args.keywords:
        if "keywords" not in config:
            config["keywords"] = {}
        config["keywords"]["custom_keywords"] = args.keywords
    
    # Elasticsearch config
    if args.elasticsearch or args.es_cloud_id:
        if "elasticsearch" not in config:
            config["elasticsearch"] = {}
        config["elasticsearch"]["enabled"] = True
        if args.elasticsearch:
            config["elasticsearch"]["hosts"] = args.elasticsearch
        if args.es_index:
            config["elasticsearch"]["index_name"] = args.es_index
        if args.es_user:
            config["elasticsearch"]["username"] = args.es_user
        if args.es_password:
            config["elasticsearch"]["password"] = args.es_password
        if args.es_api_key:
            config["elasticsearch"]["api_key"] = args.es_api_key
        if args.es_cloud_id:
            config["elasticsearch"]["cloud_id"] = args.es_cloud_id
    
    # Create and run monitor
    monitor = create_monitor_from_config(config)
    
    # Handle graceful shutdown
    def signal_handler(signum, frame):
        print("\nShutting down...")
        monitor.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Print callback for console output
    def on_keyword_alert(record: CallRecord, keyword: DetectedKeyword):
        print(f"\n⚠️  KEYWORD ALERT: {keyword.keyword_type.value.upper()}")
        print(f"   Value: {keyword.value}")
        print(f"   Original: {keyword.original_text}")
        tg = record.talkgroup.alpha_tag if record.talkgroup else f"TG{record.call.talkgroup_num}"
        print(f"   Talkgroup: {tg}")
        print(f"   Time: {record.call.time}")
        print()
    
    monitor.on_keyword_alert = on_keyword_alert
    
    print(f"Starting RadioScribe monitor for system: {args.system}")
    print("Press Ctrl+C to stop\n")
    
    monitor.start(blocking=True)


if __name__ == "__main__":
    main()
