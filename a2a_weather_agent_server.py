#!/usr/bin/env python3
"""
A2A Weather Agent Server

Wraps WeatherAgent in an A2A server using a2a-sdk.
Fetches live weather data from Open-Meteo and answers questions via qwen3-6.

Usage:
    source /storage/t0100347/stt/qwen3-1.7b/t0100347-fatma/bin/activate
    python a2a_weather_agent_server.py

    pkill -f "a2a_weather_agent" 2>/dev/null
"""
import asyncio

import uvicorn
from fastapi import FastAPI

from a2a.helpers import get_message_text, new_text_message, new_text_status_update_event
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
    create_rest_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types.a2a_pb2 import AgentCapabilities, AgentCard, TaskState
from a2a.utils.constants import TransportProtocol

from weather_agent import WeatherAgent

AGENT_PORT = 8001
AGENT_HOST = "0.0.0.0"


class WeatherAgentExecutor(AgentExecutor):
    """Wraps WeatherAgent for the A2A protocol."""

    def __init__(self) -> None:
        print("Initialising WeatherAgent...")
        self.weather_agent = WeatherAgent()
        print("WeatherAgent ready.")

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        user_text = get_message_text(context.message)
        print(f"\n[request] {user_text}")

        try:
            response_text = await asyncio.to_thread(
                self.weather_agent.answer_query, user_text
            )
        except Exception as exc:
            response_text = f"[Agent error] {type(exc).__name__}: {exc}"
            print(f"[error] {response_text}")

        await event_queue.enqueue_event(new_text_message(response_text))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        status = new_text_status_update_event(
            task_id=context.task_id,
            context_id=context.context_id or "",
            state=TaskState.TASK_STATE_CANCELED,
            text="",
        )
        await event_queue.enqueue_event(status)


def build_agent_card(host: str, port: int) -> AgentCard:
    card = AgentCard()
    card.name = "Weather Agent"
    card.description = (
        "Answers weather questions using live Open-Meteo data and qwen3-6."
    )
    card.version = "1.0.0"
    card.default_input_modes.append("text/plain")
    card.default_output_modes.append("text/plain")
    card.capabilities.CopyFrom(
        AgentCapabilities(streaming=True, extended_agent_card=False)
    )

    skill = card.skills.add()
    skill.id = "weather_qa"
    skill.name = "Weather Q&A"
    skill.description = "Answer questions about current and hourly weather conditions."
    skill.examples.append("What is the current temperature in Istanbul?")
    skill.examples.append("How humid is it right now?")
    skill.examples.append("What is the wind speed at the moment?")

    iface = card.supported_interfaces.add()
    iface.protocol_binding = TransportProtocol.JSONRPC
    iface.url = f"http://{host}:{port}/"

    return card


def create_app(host: str = "localhost", port: int = AGENT_PORT) -> FastAPI:
    agent_card = build_agent_card(host, port)
    executor = WeatherAgentExecutor()
    task_store = InMemoryTaskStore()
    handler = DefaultRequestHandlerV2(
        agent_executor=executor,
        task_store=task_store,
        agent_card=agent_card,
    )

    app = FastAPI(title="Weather Agent")
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(agent_card),
        jsonrpc_routes=create_jsonrpc_routes(handler, "/"),
        rest_routes=create_rest_routes(handler),
    )
    return app


if __name__ == "__main__":
    print("=" * 60)
    print("A2A WEATHER AGENT SERVER")
    print("=" * 60)
    print(f"Listening on : http://localhost:{AGENT_PORT}")
    print(f"Agent card   : http://localhost:{AGENT_PORT}/.well-known/agent-card.json")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    app = create_app(host="localhost", port=AGENT_PORT)
    uvicorn.run(app, host=AGENT_HOST, port=AGENT_PORT)
