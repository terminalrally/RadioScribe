"""
OpenMHz API Client

This module provides functionality to interact with the OpenMHz API
to fetch systems, talkgroups, and call recordings.
"""

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin

import requests

logger = logging.getLogger(__name__)


@dataclass
class Call:
    """Represents a radio call/transmission from OpenMHz."""
    id: str
    talkgroup_num: int
    url: str
    filename: str
    time: datetime
    freq: float
    length: float
    src_list: list
    star: int = 0
    short_name: str = ""
    
    @classmethod
    def from_dict(cls, data: dict, short_name: str = "") -> "Call":
        """Create a Call instance from API response dictionary."""
        return cls(
            id=data.get("_id", ""),
            talkgroup_num=data.get("talkgroupNum", 0),
            url=data.get("url", ""),
            filename=data.get("filename", ""),
            time=datetime.fromisoformat(data.get("time", "").replace("Z", "+00:00")) 
                 if data.get("time") else datetime.now(),
            freq=data.get("freq", 0.0),
            length=data.get("len", 0.0),
            src_list=data.get("srcList", []),
            star=data.get("star", 0),
            short_name=short_name
        )


@dataclass
class System:
    """Represents a radio system on OpenMHz."""
    short_name: str
    name: str
    description: str
    city: str
    state: str
    county: str
    
    @classmethod
    def from_dict(cls, data: dict) -> "System":
        """Create a System instance from API response dictionary."""
        return cls(
            short_name=data.get("shortName", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            city=data.get("city", ""),
            state=data.get("state", ""),
            county=data.get("county", "")
        )


@dataclass
class Talkgroup:
    """Represents a talkgroup within a system."""
    num: int
    alpha_tag: str
    description: str
    group: str
    mode: str
    
    @classmethod
    def from_dict(cls, data: dict) -> "Talkgroup":
        """Create a Talkgroup instance from API response dictionary."""
        return cls(
            num=data.get("num", 0),
            alpha_tag=data.get("alpha", "") or data.get("alphaTag", ""),
            description=data.get("description", ""),
            group=data.get("group", "") or data.get("tag", ""),
            mode=data.get("mode", "")
        )


class OpenMHZClient:
    """
    Client for interacting with the OpenMHz API.
    
    Note: The OpenMHz API is primarily designed for the website frontend
    and is not officially documented as a public API. This client implements
    the endpoints based on reverse engineering of the frontend.
    """
    
    BASE_URL = "https://api.openmhz.com"
    
    def __init__(
        self, 
        base_url: str = None,
        request_delay: float = 1.0,
        timeout: int = 30
    ):
        """
        Initialize the OpenMHz client.
        
        Args:
            base_url: Override the default API base URL
            request_delay: Minimum delay between API requests (seconds)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url or self.BASE_URL
        self.request_delay = request_delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "RadioScribe/1.0",
            "Accept": "application/json"
        })
        self._last_request_time = 0
    
    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)
        self._last_request_time = time.time()
    
    def _make_request(self, endpoint: str, params: dict = None) -> dict:
        """Make a rate-limited request to the API."""
        self._rate_limit()
        
        url = urljoin(self.base_url, endpoint)
        logger.debug(f"Making request to: {url} with params: {params}")
        
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise
    
    def get_systems(self) -> list[System]:
        """Fetch all available systems from OpenMHz."""
        data = self._make_request("/systems")
        systems_data = data.get("systems", [])
        return [System.from_dict(s) for s in systems_data]
    
    def get_talkgroups(self, short_name: str) -> list[Talkgroup]:
        """Fetch talkgroups for a specific system."""
        data = self._make_request(f"/{short_name}/talkgroups")
        talkgroups_data = data.get("talkgroups", {})
        # API returns dict keyed by talkgroup number, not a list
        if isinstance(talkgroups_data, dict):
            return [Talkgroup.from_dict(tg) for tg in talkgroups_data.values()]
        return [Talkgroup.from_dict(tg) for tg in talkgroups_data]
    
    def get_calls(
        self, 
        short_name: str,
        filter_type: Optional[str] = None,
        filter_code: Optional[str] = None,
        time_stamp: Optional[int] = None,
        direction: str = "older"
    ) -> list[Call]:
        """
        Fetch calls for a specific system.
        
        Args:
            short_name: The system's short name identifier
            filter_type: Optional filter type ("group" or "talkgroup")
            filter_code: Optional filter code (group ID or talkgroup numbers)
            time_stamp: Unix timestamp to fetch calls around
            direction: "older", "newer", or "date"
            
        Returns:
            List of Call objects
        """
        endpoint = f"/{short_name}/calls"
        if direction and time_stamp:
            endpoint = f"/{short_name}/calls/{direction}"
        
        params = {}
        if filter_type:
            params["filter-type"] = filter_type
        if filter_code:
            params["filter-code"] = filter_code
        if time_stamp:
            params["time"] = time_stamp
            
        data = self._make_request(endpoint, params)
        calls_data = data.get("calls", [])
        return [Call.from_dict(c, short_name) for c in calls_data]
    
    def get_latest_calls(self, short_name: str) -> list[Call]:
        """Fetch the most recent calls for a system."""
        data = self._make_request(f"/{short_name}/calls/latest")
        calls_data = data.get("calls", [])
        return [Call.from_dict(c, short_name) for c in calls_data]
    
    def get_newer_calls(self, short_name: str, since_time: int) -> list[Call]:
        """
        Fetch calls newer than the specified timestamp.
        
        Args:
            short_name: The system's short name identifier
            since_time: Unix timestamp in milliseconds
            
        Returns:
            List of Call objects newer than the specified time
        """
        params = {"time": since_time}
        data = self._make_request(f"/{short_name}/calls/newer", params)
        calls_data = data.get("calls", [])
        return [Call.from_dict(c, short_name) for c in calls_data]
    
    def download_audio(self, call: Call, save_path: str = None) -> bytes:
        """
        Download the audio file for a call.
        
        Args:
            call: The Call object to download audio for
            save_path: Optional path to save the audio file
            
        Returns:
            Audio file contents as bytes
        """
        self._rate_limit()
        
        # The URL in the call object is the direct S3/storage URL
        url = call.url
        if not url:
            raise ValueError("Call has no audio URL")
        
        logger.debug(f"Downloading audio from: {url}")
        
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        
        audio_data = response.content
        
        if save_path:
            with open(save_path, "wb") as f:
                f.write(audio_data)
            logger.info(f"Saved audio to: {save_path}")
        
        return audio_data
