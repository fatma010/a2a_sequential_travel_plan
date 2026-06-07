#!/usr/bin/env python3
"""
A2A Flight Client

Connects to a running a2a_flight_agent_server.py and sends flight queries.

Start the server first:
    python a2a_flight_agent_server.py

Then run this client:
    python a2a_flight_client.py
    python a2a_flight_client.py --prompt "Find flights from Istanbul to London tomorrow"
    python a2a_flight_client.py --prompt "Cheapest economy flight from IST to CDG next week"
    python a2a_flight_client.py --quiet
"""
import asyncio
import argparse
import time
from datetime import datetime

import httpx

from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers import get_stream_response_text, new_text_message
from a2a.helpers.agent_card import display_agent_card
from a2a.types.a2a_pb2 import Role, SendMessageRequest

AGENT_HOST = "localhost"
AGENT_PORT = 8002  # flight agent runs on 8002


def log_detail(message: str, verbose: bool) -> None:
    if not verbose:
        return
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {message}")


def get_event_type(response) -> str:
    if response.HasField("message"):
        return "message"
    if response.HasField("task"):
        return "task"
    if response.HasField("status_update"):
        return "status_update"
    if response.HasField("artifact_update"):
        return "artifact_update"
    return "unknown"


async def run_client(prompt: str, verbose: bool = True) -> None:
    agent_url = f"http://{AGENT_HOST}:{AGENT_PORT}"
    started_at = time.perf_counter()

    log_detail(f"Agent URL      : {agent_url}", verbose)
    log_detail(f"Agent card URL : {agent_url}/.well-known/agent-card.json", verbose)
    log_detail("HTTP timeout   : 120s", verbose)

    async with httpx.AsyncClient(timeout=120.0) as httpx_client:
        # Step 1: discover and display the AgentCard
        log_detail("Fetching AgentCard...", verbose)
        resolver = A2ACardResolver(httpx_client, agent_url)
        agent_card = await resolver.get_agent_card()
        log_detail(
            f"AgentCard received. Interfaces: {len(agent_card.supported_interfaces)}",
            verbose,
        )
        display_agent_card(agent_card)

        # Step 2: create the A2A client
        log_detail("Creating A2A client...", verbose)
        factory = ClientFactory(ClientConfig(httpx_client=httpx_client))
        client = await factory.create_from_url(agent_url)
        log_detail("A2A client ready.", verbose)

        # Step 3: build and send the message
        message = new_text_message(prompt, role=Role.ROLE_USER)
        request = SendMessageRequest()
        request.message.CopyFrom(message)
        log_detail(f"message_id : {request.message.message_id or '(none)'}", verbose)
        log_detail(f"prompt len : {len(prompt)} chars", verbose)

        print(f"\nSending prompt: {prompt}")
        print("Waiting for response...\n")

        # Step 4: stream and collect the response
        text_content = ""
        event_count = 0
        async for response in client.send_message(request):
            event_count += 1
            event_type = get_event_type(response)
            chunk = get_stream_response_text(response)
            log_detail(
                f"Event #{event_count}: type={event_type}, chunk_len={len(chunk)}",
                verbose,
            )
            if chunk and verbose:
                preview = chunk.replace("\n", " ")[:160]
                log_detail(f"Chunk preview: {preview}", verbose)
            if chunk:
                text_content += chunk

        elapsed = time.perf_counter() - started_at
        log_detail(f"Total events   : {event_count}", verbose)
        log_detail(f"Response length: {len(text_content)} chars", verbose)
        log_detail(f"Elapsed        : {elapsed:.2f}s", verbose)

    print("=" * 60)
    print("FINAL AGENT RESPONSE")
    print("=" * 60)
    print(text_content or "(empty response)")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="A2A Flight client")
    parser.add_argument(
        "--prompt",
        default="Find me economy flights from Istanbul to London tomorrow.",
        help="Flight query to send to the flight agent",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed call logs",
    )
    args = parser.parse_args()
    asyncio.run(run_client(args.prompt, verbose=not args.quiet))


if __name__ == "__main__":
    main()
