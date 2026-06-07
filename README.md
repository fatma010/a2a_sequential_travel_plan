# Travel A2A Agents

Seyahat planlama için A2A (Agent-to-Agent) sistemi. Üç bağımsız agent ve bunları sırasıyla çalıştıran bir orchestrator içerir.

## Agentlar

| Agent | Port | API |
|---|---|---|
| 🌤️ Weather Agent | 8001 | Open-Meteo (ücretsiz) |
| ✈️ Flight Agent | 8002 | Duffel API |
| 🏨 Hotel Agent | 8003 | LiteAPI |

## Kurulum

```bash
pip install openai httpx uvicorn fastapi a2a-sdk liteapi-sdk python-dotenv
```

## API Key'leri

`flight_agent.py` içinde:
```python
DUFFEL_ACCESS_TOKEN = "duffel_test_xxxx"
```

`hotel_agent.py` içinde:
```python
LITEAPI_KEY = "sand_xxxx"
```

## Çalıştırma

```bash
# Her agent'ı ayrı terminalde başlat
python a2a_weather_agent_server.py   # port 8001
python a2a_flight_agent_server.py    # port 8002
python a2a_hotel_agent_server.py     # port 8003

# Tekil agent test
python a2a_weather_client.py --prompt "İstanbul'da hava nasıl?"
python a2a_flight_client.py --prompt "IST'ten LHR'ye yarın uçuş var mı?"
python a2a_hotel_client.py --prompt "Paris'te bu hafta sonu otel bul"

# Sequential orchestrator (Weather → Hotel → Flight)
python travel_sequential_orchestrator.py --prompt "İstanbul'dan Paris'e Eylül başı seyahat planla"
```

## Dosya Yapısı

```
├── weather_agent.py                  # Open-Meteo weather agent
├── a2a_weather_agent_server.py       # Weather A2A server (port 8001)
├── a2a_weather_client.py             # Weather test client
├── flight_agent.py                   # Duffel flight agent
├── a2a_flight_agent_server.py        # Flight A2A server (port 8002)
├── a2a_flight_client.py              # Flight test client
├── hotel_agent.py                    # LiteAPI hotel agent
├── a2a_hotel_agent_server.py         # Hotel A2A server (port 8003)
├── a2a_hotel_client.py               # Hotel test client
└── travel_sequential_orchestrator.py # Sequential chain orchestrator
```
