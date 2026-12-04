"""Talk to Jarvis by voice.

    speak (push-to-talk) -> Whisper (speech to text) -> Jarvis model + tools -> Piper (text to speech)

    python -m speech.voice_chat --ckpt checkpoints/sft_last.pt
At the prompt:
    press Enter      record your voice; press Enter again to stop
    type text+Enter  send typed text instead
    /mute, /unmute   turn spoken replies off or on
    /quit            exit
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

from agent import MAX_HISTORY_MESSAGES, respond
from jarvis.model import load_checkpoint
from speech.stt import load_model as load_stt
from speech.stt import record_push_to_talk, transcribe_audio
from speech.tts import DEFAULT_VOICE, Speaker


def chat_loop(model, tok, end_id, device, listen, speak, max_new=160, reply_out=print):
    """The loop, separated from the hardware so it can be tested with fake listen/speak.
    listen(): returns the user's text, or '' when they just pressed Enter with no audio.
    speak(text): speaks text (or does nothing when muted)."""
    history, muted = [], False
    reply_out("Jarvis is ready. Press Enter to talk, type a message, /mute, /unmute or /quit.")
    while True:
        line = listen()
        if line is None or line.strip() == "/quit":
            break
        if line.strip() == "/mute":
            muted = True
            reply_out("spoken replies are off")
            continue
        if line.strip() == "/unmute":
            muted = False
            reply_out("spoken replies are on")
            continue
        if not line.strip():
            continue
        reply, tool_log, turns = respond(model, tok, history, line.strip(), device, end_id, max_new)
        if tool_log is not None:
            call, result = tool_log
            reply_out(f"  [tool] {json.dumps(call)} -> {result}")
        reply_out(f"jarvis> {reply}")
        if not muted:
            speak(reply)
        history = (history + turns)[-MAX_HISTORY_MESSAGES:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Jarvis checkpoint, e.g. checkpoints/sft_last.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--voice", default=DEFAULT_VOICE, help="Piper voice .onnx file")
    ap.add_argument("--whisper", default="small", help="tiny, base, small, medium or large-v3")
    ap.add_argument("--type", action="store_true", help="type instead of speaking (no microphone)")
    ap.add_argument("--max_new", type=int, default=96, help="longest reply in tokens (shorter is faster on a CPU)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    tok = Tokenizer.from_file(a.tokenizer)
    end_id = tok.token_to_id("<|end|>")
    model = load_checkpoint(a.ckpt, device)
    speaker = Speaker(a.voice)
    stt = load_stt(a.whisper, device="cuda" if device.type == "cuda" else "cpu")

    def listen():
        if a.type:
            return input("you> ")
        typed = input("[Enter] to talk, or type: ")
        if typed.strip():
            return typed
        # Enter on its own starts push-to-talk: the next Enter stops recording
        text = transcribe_audio(stt, record_push_to_talk())
        print(f"you said: {text}" if text else "(I did not hear any speech)")
        return text

    def speak(text):
        speaker.say(text)

    try:
        chat_loop(model, tok, end_id, device, listen, speak, a.max_new)
    except (EOFError, KeyboardInterrupt):
        print("\nbye")


if __name__ == "__main__":
    main()
