"""Text to speech with a local Piper voice. Runs offline, on CPU, on Linux, macOS and Windows.

Default voice: en_GB "alan" (medium), a British male voice (MIT license, from rhasspy/piper-voices).
It is a generic British voice used to get the butler-style sound. It is not, and does not copy,
any actor's voice.

    python -m speech.tts --say "Good evening. How may I help?"
    python -m speech.tts --say "Hello" --save hello.wav      # write a file, do not play
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import tempfile
import wave

DEFAULT_VOICE = os.path.join("voices", "en_GB-alan-medium.onnx")


def clean_for_speech(text):
    """Remove chat special tokens and extra whitespace so the voice does not read '<|end|>' aloud."""
    text = re.sub(r"<\|[^|>]*\|>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class Speaker:
    def __init__(self, model_path=DEFAULT_VOICE):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Voice model not found: {model_path}\n"
                "Run  ./voice --setup-tts  to download it (about 63 MB, CPU only).")
        if not os.path.exists(model_path + ".json"):
            raise FileNotFoundError(f"Missing voice config: {model_path}.json (run ./voice --setup-tts)")
        from piper_tts import PiperVoice  # the 'piper' package is now 'piper_tts'
        self.voice = PiperVoice.load(model_path)

    def synthesize(self, text, wav_path):
        text = clean_for_speech(text)
        if not text:
            return None
        with wave.open(wav_path, "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        return wav_path

    def say(self, text):
        """Speak text out loud. Returns False if there was nothing to say."""
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            if self.synthesize(text, path) is None:
                return False
            play_wav(path)
            return True
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


def play_wav(path):
    """Play a WAV file. Tries the sounddevice library first, then the system's own player."""
    try:
        import sounddevice as sd
        import numpy as np
        with wave.open(path, "rb") as wf:
            rate = wf.getframerate()
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        sd.play(data, rate)
        sd.wait()
        return
    except (ImportError, OSError):
        pass  # sounddevice or PortAudio not available: use the system player

    system = platform.system()
    if system == "Darwin" and shutil.which("afplay"):
        subprocess.run(["afplay", path], check=True)
    elif system == "Windows":
        cmd = f"(New-Object Media.SoundPlayer '{path}').PlaySync()"
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd], check=True)
    elif shutil.which("paplay"):
        subprocess.run(["paplay", path], check=True)
    elif shutil.which("aplay"):
        subprocess.run(["aplay", "-q", path], check=True)
    else:
        raise RuntimeError(
            f"No audio output found. Saved audio is at {path}. "
            "On Linux install libportaudio2 (sudo apt install libportaudio2) or alsa-utils.")


if __name__ == "__main__":
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--say", required=True, help="text to speak")
    ap.add_argument("--voice", default=DEFAULT_VOICE, help="path to a Piper .onnx voice")
    ap.add_argument("--save", default=None, help="write a WAV file instead of playing it")
    a = ap.parse_args()
    try:
        spk = Speaker(a.voice)
        if a.save:
            done = spk.synthesize(a.say, a.save)
            print("saved", done) if done else print("nothing to say", file=sys.stderr)
        else:
            spk.say(a.say)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
