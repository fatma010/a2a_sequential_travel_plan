#!/usr/bin/env python3
"""
HotelAgent

Fetches live hotel offers from LiteAPI and answers natural language queries
using the qwen3-6 model hosted on vLLM.

Can be used standalone (imported directly) or wrapped in an A2A server.

LiteAPI search flow:
  1. LLM extracts city, country_code, check_in, check_out, guests from prompt
  2. GET /data/hotels?countryCode=TR&cityName=Istanbul  → hotel ID listesi
  3. POST /hotels/rates  → ID'ler için gerçek zamanlı fiyat + müsaitlik
  4. LLM sonuçları yorumlar ve cevap üretir
"""
import json
import os
import time
from datetime import datetime, timedelta

import httpx
from openai import OpenAI

LLM_BASE_URL = (
    "https://vllm-qwen3-6-route-dsp-genai.apps.lan-dev-dc1-ocp.yapikredi.com.tr/v1"
)
LLM_MODEL = "qwen3-6"

LITEAPI_KEY = os.getenv("LITEAPI_KEY", "sand_xxxxxxxxxxxx")  # sandbox key buraya
LITEAPI_URL = "https://api.liteapi.travel/v3.0"

DEFAULT_CITY = "Istanbul"
DEFAULT_COUNTRY = "TR"
DEFAULT_GUESTS = 1


class HotelAgent:
    """Calls LiteAPI for live hotel offers and uses qwen3-6 to answer queries."""

    def __init__(self) -> None:
        self.llm = OpenAI(
            base_url=LLM_BASE_URL,
            api_key="dummy",  # vLLM does not require a real key
            http_client=httpx.Client(verify=False),  # self-signed cert on internal network
        )

    # ------------------------------------------------------------------
    # Parameter extraction
    # ------------------------------------------------------------------

    def extract_hotel_params(self, prompt: str) -> dict:
        """Use the LLM to extract hotel search parameters from the prompt."""
        check_in_default = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
        check_out_default = (datetime.now() + timedelta(days=10)).strftime("%Y-%m-%d")

        response = self.llm.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=128,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract hotel search parameters from the user's question. "
                        "Reply with ONLY a valid JSON object with these keys:\n"
                        "  city        : city name in English (e.g. 'Istanbul', 'Paris', 'London')\n"
                        "  country_code: ISO 2-letter country code (e.g. 'TR', 'FR', 'GB')\n"
                        "  check_in    : date in YYYY-MM-DD format\n"
                        "  check_out   : date in YYYY-MM-DD format\n"
                        "  guests      : number of adult guests (integer)\n"
                        "If a value is not mentioned use exactly: NONE\n"
                        "Return only the JSON, no explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        raw = response.choices[0].message.content.strip()

        try:
            params = json.loads(raw)
        except json.JSONDecodeError:
            params = {}

        def resolve(val, default):
            return default if not val or str(val).upper() == "NONE" else val

        return {
            "city": resolve(params.get("city"), DEFAULT_CITY),
            "country_code": resolve(params.get("country_code"), DEFAULT_COUNTRY),
            "check_in": resolve(params.get("check_in"), check_in_default),
            "check_out": resolve(params.get("check_out"), check_out_default),
            "guests": int(resolve(params.get("guests"), DEFAULT_GUESTS)),
        }

    # ------------------------------------------------------------------
    # LiteAPI calls — direkt httpx, SDK yok (Python 3.13 uyumsuzluğu)
    # ------------------------------------------------------------------

    def _headers(self, content_type: bool = False) -> dict:
        """LiteAPI için ortak header'ları döndür."""
        token = os.getenv("LITEAPI_KEY", LITEAPI_KEY)
        h = {
            "accept": "application/json",
            "X-API-Key": token,
        }
        if content_type:
            h["content-type"] = "application/json"
        return h

    def fetch_hotel_ids(self, country_code: str, city_name: str, limit: int = 20) -> list[str]:
        """Fetch hotel IDs for a city from LiteAPI."""
        with httpx.Client(verify=False, timeout=15) as http:
            resp = http.get(
                f"{LITEAPI_URL}/data/hotels",
                headers=self._headers(),
                params={"countryCode": country_code, "cityName": city_name, "limit": limit},
            )

        if not resp.is_success:
            raise RuntimeError(f"Hotel list error {resp.status_code}: {resp.text}")

        hotels = resp.json().get("data", [])
        if not hotels:
            raise RuntimeError(f"No hotels found in {city_name}, {country_code}")

        return [h["id"] for h in hotels if "id" in h]

    def fetch_rates(
        self,
        hotel_ids: list[str],
        check_in: str,
        check_out: str,
        guests: int = 1,
        currency: str = "USD",
        max_retries: int = 3,
    ) -> list[dict]:
        """Fetch real-time rates for given hotel IDs from LiteAPI."""
        payload = {
            "hotelIds": hotel_ids,
            "checkin": check_in,
            "checkout": check_out,
            "occupancies": [{"adults": guests}],
            "currency": currency,
            "guestNationality": "TR",
            "timeout": 10,
        }

        for attempt in range(max_retries):
            with httpx.Client(verify=False, timeout=30) as http:
                resp = http.post(
                    f"{LITEAPI_URL}/hotels/rates",
                    headers=self._headers(content_type=True),
                    json=payload,
                )

            if resp.is_success:
                return resp.json().get("data", [])

            if resp.status_code == 429 and attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"[hotel_agent] Rate limit hit, retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise RuntimeError(f"Rates error {resp.status_code}: {resp.text}")

        return []

    # ------------------------------------------------------------------
    # Format results
    # ------------------------------------------------------------------

    @staticmethod
    def format_results(rates: list[dict], max_results: int = 5) -> list[dict]:
        """Extract the most relevant fields from raw LiteAPI rate response."""
        simplified = []

        for hotel in rates[:max_results]:
            try:
                room_types = hotel.get("roomTypes", [])
                if not room_types:
                    continue

                cheapest_room = min(
                    room_types,
                    key=lambda r: float(
                        r.get("rates", [{}])[0]
                        .get("retailRate", {})
                        .get("total", [{}])[0]
                        .get("amount", 999999)
                    ),
                )
                rate = cheapest_room.get("rates", [{}])[0]
                retail = rate.get("retailRate", {}).get("total", [{}])[0]

                simplified.append({
                    "name": hotel.get("name", "Unknown"),
                    "stars": hotel.get("starRating", "?"),
                    "address": hotel.get("address", ""),
                    "city": hotel.get("city", ""),
                    "cheapest_room": cheapest_room.get("name", "?"),
                    "price": f"{retail.get('amount', '?')} {retail.get('currency', 'USD')}",
                    "refundable": rate.get("refundable", False),
                    "board_type": rate.get("boardType", ""),
                    "hotel_id": hotel.get("hotelId", ""),
                })
            except (KeyError, IndexError, TypeError, ValueError):
                continue

        return simplified

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def answer_query(self, prompt: str) -> str:
        """Extract hotel params, search LiteAPI, answer via LLM."""

        # 1. Parametreleri çıkar
        params = self.extract_hotel_params(prompt)
        print(f"[hotel_agent] Extracted params: {params}")

        # 2. Hotel ID listesini çek
        try:
            hotel_ids = self.fetch_hotel_ids(
                country_code=params["country_code"],
                city_name=params["city"],
                limit=20,
            )
        except RuntimeError as exc:
            return f"[Hotel search error] {exc}"

        print(f"[hotel_agent] Found {len(hotel_ids)} hotels, fetching rates...")

        # 3. Gerçek zamanlı fiyatları çek
        try:
            rates = self.fetch_rates(
                hotel_ids=hotel_ids,
                check_in=params["check_in"],
                check_out=params["check_out"],
                guests=params["guests"],
            )
        except RuntimeError as exc:
            return f"[Hotel rates error] {exc}"

        # 4. Sadeleştir
        results = self.format_results(rates, max_results=5)
        if not results:
            return (
                f"No available hotels found in {params['city']} for "
                f"{params['check_in']} → {params['check_out']}."
            )

        # 5. LLM'e gönder
        hotel_context = json.dumps(results, indent=2, ensure_ascii=False)
        nights = (
            datetime.strptime(params["check_out"], "%Y-%m-%d")
            - datetime.strptime(params["check_in"], "%Y-%m-%d")
        ).days

        system_message = (
            "You are a hotel search assistant. "
            "Use the provided real-time hotel data to answer questions accurately. "
            "Present options clearly: hotel name, star rating, price, "
            "room type, refundable policy, and board type. "
            "If the information is not in the data, say so.\n\n"
            f"HOTEL OFFERS (LiteAPI — {params['city']}, {params['country_code']}, "
            f"{params['check_in']} → {params['check_out']}, "
            f"{nights} night(s), {params['guests']} guest(s)):\n{hotel_context}"
        )

        response = self.llm.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=512,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return response.choices[0].message.content
