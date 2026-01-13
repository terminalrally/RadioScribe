"""
RadioScribe - OpenMHz Audio Monitor and Transcription System

This application monitors audio from OpenMHz, transcribes recordings,
and detects keywords including names, addresses, and license plate numbers.
"""

__version__ = "1.0.0"
__author__ = "RadioScribe"

# Optional Elasticsearch exports
try:
    from .elasticsearch_output import ElasticsearchConfig, ElasticsearchOutput
except ImportError:
    ElasticsearchConfig = None
    ElasticsearchOutput = None
