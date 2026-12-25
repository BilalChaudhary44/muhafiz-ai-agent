"""
voice.py - Talk to Muhafiz with your VOICE (the Jarvis step).

You speak into the laptop microphone -> Whisper (a free, local speech
model) turns your voice into text -> the SAME agent brain and tools do
the task -> Muhafiz speaks the final answer back with the Windows voice.

Everything is free and local:
  - Listening : faster-whisper (OpenAI's Whisper model, runs offline)
  - Speaking  : pyttsx3 (the voice built into Windows, runs offline)
  - Recording : sounddevice (your microphone)

One-time setup (in this folder's terminal):
    pip install pyttsx3 sounddevice faster-whisper numpy
The first run also downloads the Whisper "base" model (about 150 MB).

Run it with:
    python voice.py
"""

import re

import agent  # the same brain + tools; nothing is duplicated


# ------------------------------------------------------------------ speak

_engine = None


def speak(text):
    """Say the text out loud with the Windows voice. Never crash on it."""
    global _engine
    try:
        if _engine is None:
            import pyttsx3

            _engine = pyttsx3.init()
            _engine.setProperty("rate", 175)
        clean = re.sub(r"[*#`>_]+", " ", text)
        clean = " ".join(clean.split())
        if len(clean) > 500:
            clean = clean[:500]
        print(f"\n[VOICE] {agent.AGENT_NAME}: {clean}")
        _engine.say(clean)
        _engine.runAndWait()
    except Exception as exc:  # voice is a bonus; the text answer still shows
        print(f"(voice out failed: {exc})")


# ------------------------------------------------------------------ listen

def listen():
    """Record from the microphone until you stop speaking, then return
    your words as text (Urdu or English - Whisper understands both)."""
    import numpy as np
    import sounddevice as sd
    from faster_whisper import WhisperModel

    if not hasattr(listen, "_model"):
        print("Whisper model load ho raha hai (pehli dafa thora waqt lagega)...")
        listen._model = WhisperModel("base", device="cpu", compute_type="int8")

    rate = 16000
    chunk = int(rate * 0.2)  # 0.2 second pieces
    silence_limit = 6        # 6 quiet pieces in a row = you finished
    max_chunks = 100         # never record longer than 20 seconds
    frames, quiet, heard = [], 0, False

    print("\n[MIC] Boliye... (chup hone par recording khud band ho jayegi)")
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32") as stream:
        for _ in range(max_chunks):
            data, _overflow = stream.read(chunk)
            frames.append(data.copy())
            loud = float(np.sqrt(np.mean(data ** 2)))
            if loud > 0.015:
                heard, quiet = True, 0
            elif heard:
                quiet += 1
                if quiet >= silence_limit:
                    break
    if not heard:
        return ""
    audio = np.concatenate(frames).flatten()
    segments, _info = listen._model.transcribe(audio, beam_size=1)
    return " ".join(seg.text for seg in segments).strip()


# ------------------------------------------------------------------ main

def main():
    try:
        import faster_whisper  # noqa: F401
        import numpy  # noqa: F401
        import pyttsx3  # noqa: F401
        import sounddevice  # noqa: F401
    except ImportError:
        print("Voice ke liye pehle ye packages chahiye.")
        print("Isi folder ke terminal mein ye ek line likhein:\n")
        print("    pip install pyttsx3 sounddevice faster-whisper numpy\n")
        print("Phir dobara chalain:  python voice.py")
        return

    agent.load_env()
    model = agent.SETTINGS.get("OLLAMA_MODEL", "qwen2.5:7b")
    if not agent.check_ollama(model):
        return
    brain = agent.OllamaBrain(model)

    print(f"\n{agent.AGENT_NAME} - VOICE mode.")
    print("Enter dabain aur bol kar task dein (Urdu ya English, dono chalegi).")
    print("Band karne ke liye: bol kar 'band karo' kahein, ya Ctrl+C dabain.\n")
    speak(f"{agent.AGENT_NAME} tayyar hai.")
    while True:
        try:
            input(">>> Enter dabain, phir boliye... ")
        except (EOFError, KeyboardInterrupt):
            break
        try:
            task = listen()
        except Exception as exc:
            print(f"Mic se masla aya: {exc}")
            task = input("Task likh kar dein: ").strip()
        if not task:
            print("(kuch sunai nahi diya - dobara try karein)")
            continue
        print(f"\nAap ne kaha: {task}")
        if task.strip().lower() in ("quit", "exit", "band karo"):
            break
        answer = agent.run_task(task, brain)
        speak(answer if answer else "Task mukammal ho gaya.")
    print("Khuda hafiz!")


if __name__ == "__main__":
    main()
