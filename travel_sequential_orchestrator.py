#!/usr/bin/env python3
"""
Travel Sequential Orchestrator

Notebook'taki SequentialAgent mantığını a2a-sdk ile uygular.
Kullanıcının seyahat sorgusunu sırasıyla şu agent'lara gönderir:

  1. 🌤️  Weather Agent  (port 8001) — varış noktasının hava durumu
  2. 🏨  Hotel Agent    (port 8003) — otel önerileri
  3. ✈️  Flight Agent   (port 8002) — uçuş seçenekleri

Her agent'ın cevabı bir sonrakinin promptuna eklenir (zincir hafızası).

Başlatmadan önce 3 server'ın da çalıştığından emin ol:
    python a2a_weather_agent_server.py   # port 8001
    python a2a_hotel_agent_server.py     # port 8003
    python a2a_flight_agent_server.py    # port 8002

Kullanım:
    python travel_sequential_orchestrator.py
    python travel_sequential_orchestrator.py --prompt "İstanbul'dan Paris'e Eylül başı seyahat planla"
    python travel_sequential_orchestrator.py --quiet
"""
import asyncio
import argparse
import time
from datetime import datetime
from dataclasses import dataclass

import httpx

from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers import get_stream_response_text, new_text_message
from a2a.types.a2a_pb2 import Role, SendMessageRequest

# ---------------------------------------------------------------------------
# Agent tanımları — notebook'taki RemoteA2aAgent karşılığı
# ---------------------------------------------------------------------------

@dataclass
class RemoteAgent:
    name: str
    host: str
    port: int
    description: str

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


WEATHER_AGENT = RemoteAgent(
    name="Weather Agent",
    host="localhost",
    port=8001,
    description="Hava durumu bilgisi",
)

HOTEL_AGENT = RemoteAgent(
    name="Hotel Agent",
    host="localhost",
    port=8003,
    description="Otel önerileri",
)

FLIGHT_AGENT = RemoteAgent(
    name="Flight Agent",
    host="localhost",
    port=8002,
    description="Uçuş seçenekleri",
)

# Sıralı zincir — Weather → Hotel → Flight
SEQUENTIAL_CHAIN = [WEATHER_AGENT, HOTEL_AGENT, FLIGHT_AGENT]


# ---------------------------------------------------------------------------
# Tek bir agent'a mesaj gönder ve cevabı topla
# ---------------------------------------------------------------------------

async def call_agent(
    agent: RemoteAgent,
    prompt: str,
    httpx_client: httpx.AsyncClient,
    verbose: bool = True,
) -> str:
    """Agent'a prompt gönder, stream'i topla ve cevap string'ini döndür."""

    def log(msg: str) -> None:
        if not verbose:
            return
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"  [{ts}] {msg}")

    log(f"AgentCard alınıyor → {agent.url}")
    resolver = A2ACardResolver(httpx_client, agent.url)
    await resolver.get_agent_card()
    log("AgentCard alındı ✓")

    factory = ClientFactory(ClientConfig(httpx_client=httpx_client))
    client = await factory.create_from_url(agent.url)
    log("A2A client oluşturuldu ✓")

    # Gönderilen promptun ilk 120 karakterini logla
    prompt_preview = prompt.replace("\n", " ")[:120]
    log(f"Prompt gönderiliyor → \"{prompt_preview}...\"")

    message = new_text_message(prompt, role=Role.ROLE_USER)
    request = SendMessageRequest()
    request.message.CopyFrom(message)

    text_content = ""
    event_count = 0
    chunk_count = 0

    async for response in client.send_message(request):
        event_count += 1
        chunk = get_stream_response_text(response)
        if chunk:
            chunk_count += 1
            text_content += chunk
            # Her chunk'ı anlık yazdır (streaming etkisi)
            if verbose:
                preview = chunk.replace("\n", " ")[:80]
                ts = datetime.now().strftime("%H:%M:%S")
                print(f"  [{ts}] 📨 chunk #{chunk_count} ({len(chunk)} kar) → {preview}")

    log(f"Stream tamamlandı — {event_count} event, {chunk_count} chunk, toplam {len(text_content)} karakter ✓")
    return text_content


# ---------------------------------------------------------------------------
# Sequential orchestrator — notebook'taki SequentialAgent + InMemoryRunner
# ---------------------------------------------------------------------------

async def run_sequential_chain(
    user_prompt: str,
    verbose: bool = True,
) -> dict[str, str]:
    """
    Tüm agent'ları sırasıyla çağır.

    Her agent şunları alır:
      - Kullanıcının orijinal promptu
      - Önceki agent'ların birleşik çıktısı (zincir hafızası)

    Returns:
        {agent_name: response_text} sözlüğü
    """
    results: dict[str, str] = {}
    chain_context = ""  # önceki agent çıktıları birikir

    print("\n" + "=" * 65)
    print("🗺️  TRAVEL SEQUENTIAL ORCHESTRATOR")
    print("=" * 65)
    print(f"Kullanıcı promptu : {user_prompt}")
    print(f"Zincir            : {' → '.join(a.name for a in SEQUENTIAL_CHAIN)}")
    print("=" * 65)

    started_total = time.perf_counter()

    async with httpx.AsyncClient(timeout=120.0) as httpx_client:
        for step, agent in enumerate(SEQUENTIAL_CHAIN, start=1):
            print(f"\n{'─' * 65}")
            print(f"  Adım {step}/{len(SEQUENTIAL_CHAIN)}: {agent.name}  ({agent.description})")
            print(f"{'─' * 65}")

            # Zincir promptu: orijinal sorgu + önceki çıktılar
            if chain_context:
                enriched_prompt = (
                    f"{user_prompt}\n\n"
                    f"--- Önceki agent'lardan gelen bilgiler ---\n"
                    f"{chain_context}"
                )
            else:
                enriched_prompt = user_prompt

            started_step = time.perf_counter()

            try:
                response = await call_agent(
                    agent=agent,
                    prompt=enriched_prompt,
                    httpx_client=httpx_client,
                    verbose=verbose,
                )
            except Exception as exc:
                response = f"[{agent.name} hatası] {type(exc).__name__}: {exc}"
                print(f"  ⚠️  {response}")

            elapsed_step = time.perf_counter() - started_step
            results[agent.name] = response

            # Sonraki agent için context'e ekle
            chain_context += f"\n[{agent.name}]:\n{response}\n"

            print(f"\n  ✅ {agent.name} tamamlandı ({elapsed_step:.1f}s)")

    elapsed_total = time.perf_counter() - started_total

    # ---------------------------------------------------------------------------
    # Nihai rapor
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("📋  SEYAHAT PLANI — ÖZET RAPOR")
    print("=" * 65)

    for agent in SEQUENTIAL_CHAIN:
        icon = {"Weather Agent": "🌤️", "Hotel Agent": "🏨", "Flight Agent": "✈️"}.get(
            agent.name, "🔹"
        )
        print(f"\n{icon}  {agent.name.upper()}")
        print("─" * 65)
        print(results.get(agent.name, "(yanıt yok)"))

    print("\n" + "=" * 65)
    print(f"⏱️  Toplam süre: {elapsed_total:.1f}s")
    print("=" * 65)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequential Travel Orchestrator — Weather → Hotel → Flight"
    )
    parser.add_argument(
        "--prompt",
        default=(
            "İstanbul'dan Paris'e Eylül 2026 başında 2 kişilik seyahat planlamak istiyorum. "
            "Hava durumu nasıl olur, hangi otelleri ve uçuşları önerirsinn?"
        ),
        help="Seyahat sorusu",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Agent içi log mesajlarını gizle",
    )
    args = parser.parse_args()

    asyncio.run(run_sequential_chain(args.prompt, verbose=not args.quiet))


if __name__ == "__main__":
    main()
