#!/usr/bin/env python3
"""
Example: Elasticsearch Output

This example demonstrates how to output transcriptions to Elasticsearch
for indexing and searching radio communications.
"""

import logging
from datetime import datetime, timedelta

# Note: Requires elasticsearch optional dependency
# Install with: pip install 'radioscribe[elasticsearch]'

from radioscribe.elasticsearch_output import ElasticsearchConfig, ElasticsearchOutput
from radioscribe.monitor import RadioScribeMonitor, create_monitor_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


def example_with_config():
    """
    Example using configuration dictionary.
    """
    config = {
        "system": "chi_cpd",
        "poll_interval": 10.0,
        "transcription": {
            "backend": "whisper",
            "model_size": "base"
        },
        "elasticsearch": {
            "enabled": True,
            "hosts": ["http://localhost:9200"],
            "index_name": "radioscribe",
            # Optional authentication:
            # "username": "elastic",
            # "password": "changeme",
            # Or API key:
            # "api_key": "your-api-key",
            # For Elastic Cloud:
            # "cloud_id": "your-cloud-id",
        }
    }
    
    monitor = create_monitor_from_config(config)
    
    print("Starting monitor with Elasticsearch output...")
    print("Transcriptions will be indexed to: radioscribe")
    print("Press Ctrl+C to stop\n")
    
    try:
        monitor.start(blocking=True)
    except KeyboardInterrupt:
        monitor.stop()


def example_direct_elasticsearch():
    """
    Example using ElasticsearchOutput directly.
    """
    # Create Elasticsearch config
    es_config = ElasticsearchConfig(
        hosts=["http://localhost:9200"],
        index_name="radioscribe-demo",
        # For authentication:
        # username="elastic",
        # password="changeme",
    )
    
    # Create Elasticsearch output
    es_output = ElasticsearchOutput(es_config)
    
    # Example: Search for transcriptions
    print("Searching for transcriptions...")
    
    # Search by text
    results = es_output.search(query="fire")
    print(f"Found {len(results)} results containing 'fire'")
    
    # Search by talkgroup
    results = es_output.search(talkgroup_num=12521)
    print(f"Found {len(results)} results from talkgroup 12521")
    
    # Search by time range
    yesterday = datetime.now() - timedelta(days=1)
    results = es_output.search(start_time=yesterday)
    print(f"Found {len(results)} results from the last 24 hours")
    
    # Search for keyword alerts
    results = es_output.search(keyword_type="name")
    print(f"Found {len(results)} results with detected names")
    
    # Combined search
    results = es_output.search(
        query="rescue",
        talkgroup_num=12521,
        start_time=yesterday
    )
    print(f"Found {len(results)} combined results")
    
    # Print sample results
    if results:
        print("\nSample transcription:")
        sample = results[0]
        print(f"  Time: {sample.get('time')}")
        print(f"  Talkgroup: {sample.get('talkgroup_name')} ({sample.get('talkgroup_num')})")
        if sample.get('transcription'):
            print(f"  Text: {sample['transcription'].get('text')}")
    
    es_output.close()


def example_command_line():
    """
    Example command-line invocation:
    
    # Basic usage with local Elasticsearch
    radioscribe chi_cpd --elasticsearch http://localhost:9200
    
    # With custom index name
    radioscribe chi_cpd --elasticsearch http://localhost:9200 --es-index radio-transcripts
    
    # With basic authentication
    radioscribe chi_cpd --elasticsearch http://localhost:9200 --es-user elastic --es-password changeme
    
    # With API key
    radioscribe chi_cpd --elasticsearch http://localhost:9200 --es-api-key your-api-key
    
    # With Elastic Cloud
    radioscribe chi_cpd --es-cloud-id your-cloud-id --es-api-key your-api-key
    
    # Multiple hosts
    radioscribe chi_cpd --elasticsearch http://node1:9200 http://node2:9200 http://node3:9200
    
    # Combined with other options
    radioscribe chi_cpd -m medium -t 12521 12283 --elasticsearch http://localhost:9200
    """
    pass


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "search":
        # Run search example
        example_direct_elasticsearch()
    else:
        # Run monitor example
        example_with_config()
