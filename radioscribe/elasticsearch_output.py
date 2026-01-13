"""
Elasticsearch Output Module

This module handles outputting transcriptions and metadata to Elasticsearch.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ElasticsearchConfig:
    """Configuration for Elasticsearch connection."""
    hosts: list[str]
    index_name: str = "radioscribe"
    username: Optional[str] = None
    password: Optional[str] = None
    api_key: Optional[str] = None
    cloud_id: Optional[str] = None
    ca_certs: Optional[str] = None
    verify_certs: bool = True
    ssl_show_warn: bool = True
    
    @classmethod
    def from_dict(cls, config: dict) -> "ElasticsearchConfig":
        """Create config from dictionary."""
        return cls(
            hosts=config.get("hosts", ["http://localhost:9200"]),
            index_name=config.get("index_name", "radioscribe"),
            username=config.get("username"),
            password=config.get("password"),
            api_key=config.get("api_key"),
            cloud_id=config.get("cloud_id"),
            ca_certs=config.get("ca_certs"),
            verify_certs=config.get("verify_certs", True),
            ssl_show_warn=config.get("ssl_show_warn", True),
        )


class ElasticsearchOutput:
    """
    Handles outputting transcription data to Elasticsearch.
    
    Creates an index with appropriate mappings for radio transcription data
    and indexes call records as they are processed.
    """
    
    # Index mapping for radioscribe data
    INDEX_MAPPING = {
        "mappings": {
            "properties": {
                "call_id": {"type": "keyword"},
                "short_name": {"type": "keyword"},
                "talkgroup_num": {"type": "integer"},
                "talkgroup_name": {"type": "keyword"},
                "talkgroup_group": {"type": "keyword"},
                "time": {"type": "date"},
                "duration": {"type": "float"},
                "frequency": {"type": "long"},
                "audio_url": {"type": "keyword"},
                "transcription": {
                    "properties": {
                        "text": {"type": "text", "analyzer": "english"},
                        "confidence": {"type": "float"},
                        "language": {"type": "keyword"},
                    }
                },
                "keywords": {
                    "type": "nested",
                    "properties": {
                        "type": {"type": "keyword"},
                        "value": {"type": "keyword"},
                        "original_text": {"type": "text"},
                        "confidence": {"type": "float"},
                    }
                },
                "has_keywords": {"type": "boolean"},
                "keyword_types": {"type": "keyword"},
                "processed_at": {"type": "date"},
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "index": {
                "refresh_interval": "5s"
            }
        }
    }
    
    def __init__(self, config: ElasticsearchConfig):
        """
        Initialize Elasticsearch output.
        
        Args:
            config: ElasticsearchConfig with connection settings
        """
        self.config = config
        self._client = None
        self._index_created = False
    
    def _get_client(self):
        """Lazy-load and return Elasticsearch client."""
        if self._client is None:
            try:
                from elasticsearch import Elasticsearch
            except ImportError:
                raise ImportError(
                    "elasticsearch package is required for Elasticsearch output. "
                    "Install it with: pip install elasticsearch"
                )
            
            # Build connection kwargs
            kwargs = {}
            
            if self.config.cloud_id:
                kwargs["cloud_id"] = self.config.cloud_id
            else:
                kwargs["hosts"] = self.config.hosts
            
            # Authentication
            if self.config.api_key:
                kwargs["api_key"] = self.config.api_key
            elif self.config.username and self.config.password:
                kwargs["basic_auth"] = (self.config.username, self.config.password)
            
            # SSL/TLS settings
            if self.config.ca_certs:
                kwargs["ca_certs"] = self.config.ca_certs
            kwargs["verify_certs"] = self.config.verify_certs
            kwargs["ssl_show_warn"] = self.config.ssl_show_warn
            
            self._client = Elasticsearch(**kwargs)
            
            # Test connection
            if not self._client.ping():
                raise ConnectionError("Failed to connect to Elasticsearch")
            
            logger.info(f"Connected to Elasticsearch: {self.config.hosts}")
        
        return self._client
    
    def _ensure_index(self):
        """Create the index if it doesn't exist."""
        if self._index_created:
            return
        
        client = self._get_client()
        index_name = self.config.index_name
        
        if not client.indices.exists(index=index_name):
            logger.info(f"Creating Elasticsearch index: {index_name}")
            client.indices.create(index=index_name, body=self.INDEX_MAPPING)
        else:
            logger.debug(f"Elasticsearch index already exists: {index_name}")
        
        self._index_created = True
    
    def index_call_record(self, record: "CallRecord") -> str:
        """
        Index a call record to Elasticsearch.
        
        Args:
            record: CallRecord to index
            
        Returns:
            Document ID of the indexed record
        """
        self._ensure_index()
        client = self._get_client()
        
        # Build document
        doc = self._record_to_document(record)
        
        # Index the document
        response = client.index(
            index=self.config.index_name,
            id=record.call.id,
            document=doc
        )
        
        logger.debug(f"Indexed call {record.call.id} to Elasticsearch")
        return response["_id"]
    
    def _record_to_document(self, record: "CallRecord") -> dict[str, Any]:
        """
        Convert a CallRecord to an Elasticsearch document.
        
        Args:
            record: CallRecord to convert
            
        Returns:
            Dictionary suitable for Elasticsearch indexing
        """
        doc = {
            "call_id": record.call.id,
            "short_name": record.call.short_name,
            "talkgroup_num": record.call.talkgroup_num,
            "talkgroup_name": record.talkgroup.alpha_tag if record.talkgroup else None,
            "talkgroup_group": record.talkgroup.group if record.talkgroup else None,
            "time": record.call.time.isoformat() if record.call.time else None,
            "duration": record.call.length,
            "frequency": record.call.freq,
            "audio_url": record.call.url,
            "processed_at": record.processed_at.isoformat(),
        }
        
        # Add transcription data
        if record.transcription:
            doc["transcription"] = {
                "text": record.transcription.text,
                "confidence": record.transcription.confidence,
                "language": record.transcription.language,
            }
        
        # Add keywords
        if record.keywords:
            doc["keywords"] = [
                {
                    "type": kw.keyword_type.value,
                    "value": kw.value,
                    "original_text": kw.original_text,
                    "confidence": kw.confidence,
                }
                for kw in record.keywords
            ]
            doc["has_keywords"] = True
            doc["keyword_types"] = list(set(kw.keyword_type.value for kw in record.keywords))
        else:
            doc["has_keywords"] = False
            doc["keyword_types"] = []
        
        return doc
    
    def bulk_index(self, records: list["CallRecord"]) -> dict:
        """
        Bulk index multiple call records.
        
        Args:
            records: List of CallRecords to index
            
        Returns:
            Bulk indexing response summary
        """
        if not records:
            return {"indexed": 0, "errors": 0}
        
        self._ensure_index()
        client = self._get_client()
        
        try:
            from elasticsearch.helpers import bulk
        except ImportError:
            raise ImportError("elasticsearch package is required for bulk indexing")
        
        # Build bulk actions
        actions = []
        for record in records:
            doc = self._record_to_document(record)
            action = {
                "_index": self.config.index_name,
                "_id": record.call.id,
                "_source": doc,
            }
            actions.append(action)
        
        # Perform bulk indexing
        success, failed = bulk(client, actions, raise_on_error=False)
        
        logger.info(f"Bulk indexed {success} records, {len(failed) if isinstance(failed, list) else failed} failures")
        
        return {
            "indexed": success,
            "errors": len(failed) if isinstance(failed, list) else failed
        }
    
    def search(
        self,
        query: str = None,
        talkgroup_num: int = None,
        talkgroup_name: str = None,
        keyword_type: str = None,
        start_time: datetime = None,
        end_time: datetime = None,
        size: int = 100,
    ) -> list[dict]:
        """
        Search for transcription records.
        
        Args:
            query: Text search query
            talkgroup_num: Filter by talkgroup number
            talkgroup_name: Filter by talkgroup name
            keyword_type: Filter by keyword type
            start_time: Filter by start time
            end_time: Filter by end time
            size: Maximum number of results
            
        Returns:
            List of matching documents
        """
        self._ensure_index()
        client = self._get_client()
        
        # Build query
        must_clauses = []
        
        if query:
            must_clauses.append({
                "match": {
                    "transcription.text": query
                }
            })
        
        if talkgroup_num is not None:
            must_clauses.append({
                "term": {"talkgroup_num": talkgroup_num}
            })
        
        if talkgroup_name:
            must_clauses.append({
                "term": {"talkgroup_name": talkgroup_name}
            })
        
        if keyword_type:
            must_clauses.append({
                "term": {"keyword_types": keyword_type}
            })
        
        # Time range filter
        if start_time or end_time:
            time_range = {}
            if start_time:
                time_range["gte"] = start_time.isoformat()
            if end_time:
                time_range["lte"] = end_time.isoformat()
            must_clauses.append({
                "range": {"time": time_range}
            })
        
        # Build the query body
        if must_clauses:
            query_body = {
                "query": {
                    "bool": {
                        "must": must_clauses
                    }
                },
                "sort": [{"time": "desc"}],
                "size": size
            }
        else:
            query_body = {
                "query": {"match_all": {}},
                "sort": [{"time": "desc"}],
                "size": size
            }
        
        response = client.search(index=self.config.index_name, body=query_body)
        
        return [hit["_source"] for hit in response["hits"]["hits"]]
    
    def close(self):
        """Close the Elasticsearch connection."""
        if self._client:
            self._client.close()
            self._client = None
            self._index_created = False
            logger.debug("Closed Elasticsearch connection")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
