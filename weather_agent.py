#!/usr/bin/env python3
"""
WeatherAgent

Fetches live weather data from Open-Meteo and answers natural language queries
using the qwen3-6 model hosted on vLLM.

Can be used standalone (imported directly) or wrapped in an A2A server.
"""
import json

import httpx
import requests
from openai import OpenAI

LLM_BASE_URL = (
    "https://vllm-qwen3-6-route-dsp-genai.apps.lan-dev-dc1-ocp.yapikredi.com.tr/v1"
)
LLM_MODEL = "qwen3-6"

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
DEFAULT_LAT = 41.01  # Istanbul
DEFAULT_LON = 28.97
DEFAULT_CITY = "Istanbul"


class WeatherAgent:
    """Calls Open-Meteo for live weather data and uses qwen3-6 to answer queries."""

    def __init__(self) -> None:
        self.client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key="dummy",  # vLLM does not require a real key
            http_client=httpx.Client(verify=False),  # self-signed cert on internal network
        )

    # ------------------------------------------------------------------
    # Location helpers
    # ------------------------------------------------------------------

    def extract_city(self, prompt: str) -> str | None:
        """Use the LLM to extract a destination city name from the prompt.

        Returns the city name string, or None if no city is mentioned.
        Handles typos and varied phrasing robustly.
        """
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=16,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract the DESTINATION city name from the user's question. "
                        "If travel is mentioned (e.g. 'from X to Y'), return the DESTINATION city Y, not the origin X. "
                        "If only one city is mentioned, return that city. "
                        "Reply with ONLY the city name in English (e.g. 'Istanbul', 'Paris', 'London'). "
                        "If no city is mentioned, reply with exactly: NONE"
                    ),
                },
                # Sadece ilk 300 karakteri gönder — uzun zincir promptu LLM'i şaşırtıyor
                {"role": "user", "content": prompt[:300]},
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        result = response.choices[0].message.content.strip()
        return None if result.upper() == "NONE" else result

    @staticmethod
    def geocode(city: str) -> tuple[float, float, str]:
        """Return (lat, lon, resolved_name) for a city using Open-Meteo geocoding.

        Raises RuntimeError if the city is not found or the request fails.
        """
        try:
            resp = requests.get(
                OPEN_METEO_GEO_URL,
                params={"name": city, "count": 1, "language": "en", "format": "json"},
                timeout=10,
                verify=False,  # self-signed cert on internal network
            )
            resp.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Geocoding request failed: {exc}") from exc

        results = resp.json().get("results")
        if not results:
            raise RuntimeError(f"City not found: {city!r}")

        hit = results[0]
        return hit["latitude"], hit["longitude"], hit["name"]

    # ------------------------------------------------------------------
    # Weather fetch
    # ------------------------------------------------------------------

    @staticmethod
    def fetch_weather(lat: float, lon: float) -> dict:
        """Fetch current and hourly weather from Open-Meteo."""
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,wind_speed_10m,relative_humidity_2m,weather_code",
            "hourly": "temperature_2m",
            "forecast_days": 1,
        }
        try:
            resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=10, verify=False)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Failed to fetch weather data: {exc}") from exc

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def answer_query(self, prompt: str) -> str:
        """Resolve location from prompt, fetch weather, answer via LLM."""
        # 1. Detect city in prompt; fall back to Istanbul
        city_hint = self.extract_city(prompt)
        try:
            if city_hint:
                lat, lon, resolved_name = self.geocode(city_hint)
            else:
                lat, lon, resolved_name = DEFAULT_LAT, DEFAULT_LON, DEFAULT_CITY
        except RuntimeError as exc:
            return f"[Location error] {exc}"

        # 2. Fetch live weather for the resolved location
        try:
            data = self.fetch_weather(lat, lon)
        except RuntimeError as exc:
            return f"[Weather data unavailable] {exc}"

        # 3. Ask the LLM to answer the user's question using the fetched data
        weather_context = json.dumps(data, indent=2)
        system_message = (
            "You are a weather assistant. "
            "Use the provided real-time weather data to answer questions accurately. "
            "Always complete your sentences fully — never cut off mid-sentence. "
            "If the information is not in the data, say so.\n\n"
            f"CURRENT WEATHER DATA (Open-Meteo — {resolved_name}, "
            f"lat={lat}, lon={lon}):\n{weather_context}"
        )
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return response.choices[0].message.content
