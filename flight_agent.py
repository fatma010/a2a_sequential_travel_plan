#!/usr/bin/env python3
"""
FlightAgent

Fetches live flight offers from Duffel API and answers natural language queries
using the qwen3-6 model hosted on vLLM.

Can be used standalone (imported directly) or wrapped in an A2A server.
"""
import json
import os
from datetime import datetime, timedelta

import httpx
from openai import OpenAI

LLM_BASE_URL = (
    "https://vllm-qwen3-6-route-dsp-genai.apps.lan-dev-dc1-ocp.yapikredi.com.tr/v1"
)
LLM_MODEL = "qwen3-6"

DUFFEL_API_URL = "https://api.duffel.com"
DUFFEL_ACCESS_TOKEN = os.getenv("DUFFEL_ACCESS_TOKEN", "")

DEFAULT_ORIGIN = "IST"
DEFAULT_DESTINATION = "LHR"
DEFAULT_CABIN = "economy"


class FlightAgent:
    """Calls Duffel API for live flight offers and uses qwen3-6 to answer queries."""

    def __init__(self) -> None:
        self.llm = OpenAI(
            base_url=LLM_BASE_URL,
            api_key="dummy",  # vLLM does not require a real key
            http_client=httpx.Client(verify=False),  # self-signed cert on internal network
        )
        # SSL verify=False — kurumsal proxy sertifika sorunu
        self.http = httpx.Client(
            verify=False,
            headers={
                "Authorization": f"Bearer {DUFFEL_ACCESS_TOKEN}",
                "Duffel-Version": "v2",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

    # ------------------------------------------------------------------
    # Flight parameter extraction helpers
    # ------------------------------------------------------------------

    def extract_flight_params(self, prompt: str) -> dict:
        """Use the LLM to extract flight search parameters from the prompt.

        Returns a dict with keys: origin, destination, departure_date, cabin_class.
        Falls back to defaults for any missing field.
        """
        tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

        response = self.llm.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=128,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract flight search parameters from the user's question. "
                        "Reply with ONLY a valid JSON object with these keys:\n"
                        "  origin        : IATA airport code (e.g. 'IST', 'LHR')\n"
                        "  destination   : IATA airport code\n"
                        "  departure_date: date in YYYY-MM-DD format\n"
                        "  cabin_class   : one of economy / premium_economy / business / first\n"
                        "If a value is not mentioned use exactly: NONE\n"
                        "Return only the JSON, no explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        raw = response.choices[0].message.content.strip()

        # JSON parse — hata olursa default'lara dön
        try:
            params = json.loads(raw)
        except json.JSONDecodeError:
            params = {}

        def resolve(val, default):
            return default if not val or str(val).upper() == "NONE" else val

        return {
            "origin": resolve(params.get("origin"), DEFAULT_ORIGIN),
            "destination": resolve(params.get("destination"), DEFAULT_DESTINATION),
            "departure_date": resolve(params.get("departure_date"), tomorrow),
            "cabin_class": resolve(params.get("cabin_class"), DEFAULT_CABIN),
        }

    # ------------------------------------------------------------------
    # Duffel API
    # ------------------------------------------------------------------

    def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        cabin_class: str = "economy",
        adults: int = 1,
    ) -> dict:
        """Search for flight offers via Duffel API.

        Returns the parsed JSON response from Duffel.
        Raises RuntimeError on network or API errors.
        """
        payload = {
            "data": {
                "cabin_class": cabin_class,
                "slices": [
                    {
                        "origin": origin,
                        "destination": destination,
                        "departure_date": departure_date,
                    }
                ],
                "passengers": [{"type": "adult"} for _ in range(adults)],
            }
        }

        try:
            resp = self.http.post(
                f"{DUFFEL_API_URL}/air/offer_requests?return_offers=true",
                json=payload,
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Duffel API error {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Duffel request failed: {exc}") from exc

    @staticmethod
    def format_offers(data: dict, max_offers: int = 5) -> list[dict]:
        """Extract the most relevant fields from raw Duffel offer response.

        Returns a list of simplified offer dicts (at most max_offers).
        """
        offers = data.get("data", {}).get("offers", [])
        simplified = []

        for offer in offers[:max_offers]:
            try:
                slices = offer.get("slices", [])
                first_slice = slices[0] if slices else {}
                segments = first_slice.get("segments", [])
                first_seg = segments[0] if segments else {}

                simplified.append({
                    "airline": offer.get("owner", {}).get("name", "Unknown"),
                    "total_price": f"{offer.get('total_amount', '?')} {offer.get('total_currency', '')}",
                    "cabin_class": offer.get("cabin_class", "?"),
                    "duration": first_slice.get("duration", "?"),
                    "departure": first_seg.get("departing_at", "?"),
                    "arrival": first_seg.get("arriving_at", "?"),
                    "origin": first_seg.get("origin", {}).get("iata_code", "?"),
                    "destination": first_seg.get("destination", {}).get("iata_code", "?"),
                    "stops": len(segments) - 1,
                    "offer_id": offer.get("id", ""),
                })
            except (KeyError, IndexError):
                continue

        return simplified

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def answer_query(self, prompt: str) -> str:
        """Extract flight params from prompt, search Duffel, answer via LLM."""

        # 1. Uçuş parametrelerini prompttan çıkar
        params = self.extract_flight_params(prompt)
        print(f"[flight_agent] Extracted params: {params}")

        # 2. Duffel'dan uçuş tekliflerini çek
        try:
            raw_data = self.search_flights(
                origin=params["origin"],
                destination=params["destination"],
                departure_date=params["departure_date"],
                cabin_class=params["cabin_class"],
            )
        except RuntimeError as exc:
            return f"[Flight search error] {exc}"

        # 3. Sonuçları sadeleştir
        offers = self.format_offers(raw_data, max_offers=5)
        if not offers:
            return (
                f"No flights found from {params['origin']} to {params['destination']} "
                f"on {params['departure_date']}."
            )

        # 4. LLM'e bağlam + prompt gönder, yanıtı döndür
        flight_context = json.dumps(offers, indent=2, ensure_ascii=False)
        system_message = (
            "You are a flight search assistant. "
            "Use the provided real-time flight offer data to answer questions accurately. "
            "Present options clearly: airline, price, duration, stops, departure/arrival times. "
            "If the information is not in the data, say so.\n\n"
            f"FLIGHT OFFERS (Duffel API — {params['origin']} → {params['destination']}, "
            f"{params['departure_date']}, {params['cabin_class']}):\n{flight_context}"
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
