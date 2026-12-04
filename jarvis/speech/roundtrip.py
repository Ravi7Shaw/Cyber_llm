"""Round trip: text -> voice -> text, so you can hear and check both directions.

    python -m speech.roundtrip --text "Good morning, sir. How may I help?"
        writes the voice to roundtrip.wav, transcribes it, and scores how close the transcript is.
        No microphone needed.

    python -m speech.roundtrip --mic
        you speak, the transcript is printed, and the Alfred-style voice says it back.
        Needs a microphone and PortAudio (Linux: sudo apt install libportaudio2).
"""
import argparse
import difflib
import re
import sys

from speech.stt import load_model, record_push_to_talk, transcribe_audio, transcribe_file
from speech.tts import DEFAULT_VOICE, Speaker, clean_for_speech, play_wav


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def similarity(original, heard):
    """0.0 to 1.0. 1.0 means the same words in the same order, ignoring case and punctuation."""
    a, b = words(original), words(heard)
    if not a:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def text_round_trip(text, voice, whisper, wav_path, speak=False):
    spk = Speaker(voice)
    said = clean_for_speech(text)
    if not spk.synthesize(said, wav_path):
        raise SystemExit("Nothing to say: the text is empty after cleaning.")
    print(f"1. text to voice : saved {wav_path}")
    stt = load_model(whisper)
    heard, lang = transcribe_file(stt, wav_path)
    print(f"2. voice to text : [{lang}] {heard}")
    score = similarity(said, heard)
    verdict = "good" if score >= 0.9 else "close" if score >= 0.7 else "poor"
    print(f"3. match         : {score:.0%} ({verdict})")
    if speak:
        print("4. playing the voice file...")
        try:
            play_wav(wav_path)
        except (RuntimeError, OSError) as e:
            print(f"   could not play audio here ({e}). Open {wav_path} in a player instead.")
    return heard, score


def mic_echo(voice, whisper):
    spk = Speaker(voice)
    stt = load_model(whisper)
    print("Speak after each prompt. Ctrl-C to stop.")
    while True:
        audio = record_push_to_talk()
        heard = transcribe_audio(stt, audio)
        if not heard:
            print("(I did not hear any speech)")
            continue
        print(f"you said : {heard}")
        spk.say(heard)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None, help="sentence to turn into voice, then back into text")
    ap.add_argument("--mic", action="store_true", help="speak, and hear your words repeated back")
    ap.add_argument("--speak", action="store_true", help="with --text: play the voice file")
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--whisper", default="small", help="tiny, base, small, medium or large-v3")
    ap.add_argument("--wav", default="roundtrip.wav")
    a = ap.parse_args()
    try:
        if a.mic:
            mic_echo(a.voice, a.whisper)
        elif a.text:
            text_round_trip(a.text, a.voice, a.whisper, a.wav, speak=a.speak)
        else:
            ap.error("give --text \"a sentence\" or --mic")
    except (FileNotFoundError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print("\nbye")
