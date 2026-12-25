"""
agent.py — An AI agent that does real work, not just chat. LOCAL edition.

No API. No key. No internet needed after setup.
The brain is an AI model (Qwen 2.5) running INSIDE your own laptop
through Ollama — a free program that runs AI models locally.

How the agent works (the agent loop):
    1. You give it a task in plain words.
    2. The brain thinks and picks ONE tool.
    3. The tool runs in the real world (search, read a page, write a file...).
    4. The brain sees the result and picks the next step.
    5. This repeats until the brain says the task is done.

The brain talks to the loop in JSON, like this:
    {"thought": "I need facts first", "tool": "web_search",
     "args": {"query": "best free AI tools for students 2026"}}
or, when finished:
    {"thought": "Task complete", "final": "Here is what I did..."}

Setup (one time, free):
    1. Install Ollama from https://ollama.com (one installer, no account).
    2. In a terminal:  ollama pull qwen2.5:7b   (downloads the brain, ~4.7 GB)
    3. Run:            python agent.py
    Weak laptop? Use the smaller brain:  ollama pull qwen2.5:3b
    and put OLLAMA_MODEL=qwen2.5:3b in a .env file (see .env.example).

Run:
    python agent.py                  (interactive mode)
    python agent.py "your task"      (one task)
    python agent.py --selftest       (checks the machinery, no model needed)
"""

import json
import os
import re
import sys
import urllib.request

from tools import TOOLS, run_tool

AGENT_NAME = "Muhafiz"              # the agent's name (Urdu: guardian/protector)
MAX_STEPS = 12                      # hard stop so the agent can never loop forever
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b"
GEMINI_MODEL = "gemini-2.0-flash"   # only used if you choose BRAIN=gemini

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------- config ---

def load_settings():
    """Settings from environment variables or a local .env file."""
    settings = {}
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    settings[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("OLLAMA_MODEL", "BRAIN", "GEMINI_API_KEY"):
        if os.environ.get(k):
            settings[k] = os.environ[k].strip()
    return settings


# ---------------------------------------------------------------- brain ---

def build_system_prompt():
    tool_lines = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    return (
        f"You are {AGENT_NAME}, a personal work agent. If anyone asks your "
        "name, say Muhafiz. You do not just talk — you complete tasks by "
        "using tools, one step at a time.\n\n"
        "Available tools:\n" + tool_lines + "\n\n"
        "Rules:\n"
        "1. Reply with ONE JSON object only. No other text, no markdown.\n"
        "2. To use a tool: {\"thought\": \"...\", \"tool\": \"tool_name\", "
        "\"args\": {...}}\n"
        "3. When the task is fully done: {\"thought\": \"...\", "
        "\"final\": \"summary of what you did and the result\"}\n"
        "4. Never invent facts. If you need information, search for it.\n"
        "5. If the user asks for a document or report, actually create it "
        "with write_file, then say where it is saved.\n"
        "6. Keep thoughts short. Work step by step.\n"
    )


def ask_ollama(history, model):
    """Ask the local model running in Ollama (on this same computer)."""
    messages = [{"role": "system", "content": build_system_prompt()}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["text"]})
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",               # force clean JSON out of the model
        "options": {"temperature": 0.4},
    }
    req = urllib.request.Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"]


def ask_gemini(history, api_key):
    """Optional online brain (free tier). Only used with BRAIN=gemini."""
    contents = []
    for msg in history:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["text"]}]})
    body = {
        "system_instruction": {"parts": [{"text": build_system_prompt()}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 2048},
    }
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + GEMINI_MODEL + ":generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def ollama_ready(model):
    """Check the local Ollama server and that the model is downloaded."""
    try:
        req = urllib.request.Request(OLLAMA_URL + "/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return "server_down"
    names = [m.get("name", "") for m in data.get("models", [])]
    if any(n == model or n.startswith(model.split(":")[0] + ":") for n in names):
        return "ready"
    return "model_missing"


def parse_decision(text):
    """Pull the JSON decision out of the brain's reply. None if unparseable."""
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ----------------------------------------------------------------- loop ---

def run_task(task, brain):
    """Run the agent loop on one task. `brain(history)` returns text."""
    history = [{"role": "user", "text": task}]
    print(f"\nTASK: {task}\n" + "-" * 60)
    for step in range(1, MAX_STEPS + 1):
        try:
            raw = brain(history)
        except Exception as e:
            print(f"Brain call failed: {e}")
            return None
        history.append({"role": "assistant", "text": raw})
        decision = parse_decision(raw)
        if decision is None:
            history.append({
                "role": "user",
                "text": "That was not valid JSON. Reply with ONE JSON "
                        "object only, as instructed.",
            })
            print(f"Step {step}: brain sent bad JSON, asking again...")
            continue
        thought = decision.get("thought", "")
        if "final" in decision:
            print(f"Step {step}: {thought}")
            print("-" * 60)
            print("DONE:\n" + str(decision["final"]))
            return decision["final"]
        tool_name = decision.get("tool", "")
        args = decision.get("args", {}) or {}
        print(f"Step {step}: {thought}")
        print(f"        -> tool: {tool_name} {args}")
        result = run_tool(tool_name, args)
        preview = result if len(result) <= 400 else result[:400] + " ...[cut]"
        print(f"        <- {preview}")
        history.append({"role": "user", "text": f"Tool {tool_name} returned:\n{result}"})
    print(f"Stopped: reached the {MAX_STEPS}-step limit before finishing.")
    return None


# ------------------------------------------------------------- selftest ---

def selftest():
    """Prove the machinery works, without any AI model.

    Part 1 runs the real tools (live search, calculator, file writing).
    Part 2 runs the agent loop with a scripted fake brain — this checks
    the loop only. It is NOT the real AI; the real brain is the local model.
    """
    print("SELFTEST part 1: real tools")
    print("calculator:", run_tool("calculator", {"expression": "1250 * 0.16"}))
    print("datetime:  ", run_tool("current_datetime", {}))
    print("write_file:", run_tool("write_file",
          {"name": "selftest-note", "content": "The tools work."}))
    print("read_file: ", run_tool("read_file", {"name": "selftest-note"}))
    search = run_tool("web_search", {"query": "Pakistan weather today", "max_results": 2})
    print("web_search first line:", search.splitlines()[0] if search else "EMPTY")

    print("\nSELFTEST part 2: agent loop with a scripted brain")
    script = iter([
        '{"thought": "Pehle hisaab karta hun", "tool": "calculator", '
        '"args": {"expression": "40 * 250"}}',
        '{"thought": "Result save karta hun", "tool": "write_file", '
        '"args": {"name": "selftest-result", "content": "40 x 250 = 10000"}}',
        '{"thought": "Kaam mukammal", "final": "Hisaab karke file save kar di."}',
    ])
    final = run_task("40 guna 250 karke result file mein save karo",
                     brain=lambda hist: next(script))
    print("\nSELFTEST:", "PASS" if final else "FAIL")


# ------------------------------------------------------------------ main ---

def main():
    if "--selftest" in sys.argv:
        selftest()
        return

    settings = load_settings()
    brain_choice = settings.get("BRAIN", "ollama").lower()

    if brain_choice == "gemini":
        api_key = settings.get("GEMINI_API_KEY", "")
        if not api_key:
            print("BRAIN=gemini rakha hai lekin GEMINI_API_KEY nahi mili (.env mein dalain).")
            return
        brain = lambda hist: ask_gemini(hist, api_key)
        print("Brain: Gemini (online, free tier)")
    else:
        model = settings.get("OLLAMA_MODEL", DEFAULT_MODEL)
        state = ollama_ready(model)
        if state == "server_down":
            print(
                "Ollama chal nahi raha. Ye karein:\n"
                "1) https://ollama.com se Ollama install karein (free, koi account nahi)\n"
                "2) Terminal mein: ollama pull " + model + "\n"
                "3) Phir dobara: python agent.py"
            )
            return
        if state == "model_missing":
            print(
                f"Ollama chal raha hai lekin model '{model}' download nahi hua.\n"
                f"Terminal mein ye chalain:  ollama pull {model}\n"
                "Phir dobara: python agent.py"
            )
            return
        brain = lambda hist: ask_ollama(hist, model)
        print(f"Brain: {model} (local — aap ke apne laptop ke andar, koi API nahi)")

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        run_task(" ".join(args), brain)
        return
    print(f"{AGENT_NAME} tayyar hai. Task likhein (band karne ke liye: quit)")
    while True:
        try:
            task = input("\nTask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if task.lower() in ("quit", "exit", "band"):
            break
        if task:
            run_task(task, brain)


if __name__ == "__main__":
    main()
