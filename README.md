# Muhafiz — Local AI Agent

I built Muhafiz, a ReAct-style AI agent that runs completely on my own machine. It reasons step by step, chooses tools, and completes real tasks — no cloud API, no API key, and no cost.

## Features
- Web search and page reading
- File writing, reading and listing inside a confined output folder
- Calculator and Pakistan date/time tools
- Optional voice mode
- Runs locally with Ollama and Qwen 2.5

## Tech Stack
- Python (standard library only for the core agent)
- Ollama with Qwen 2.5 7B (3B works on weaker laptops)

## Setup
1. Install Ollama from https://ollama.com
2. Pull the model: `ollama pull qwen2.5:7b`
3. Run: `python agent.py`

Configuration is optional — see `.env.example`. No API keys are required.

## Author
Bilal Ahmad — BS Software Engineering, COMSATS University Islamabad, Sahiwal Campus.
