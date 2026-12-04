"""Text-to-speech tests on plain CPU. No voice model download, no audio device.
A stand-in voice writes a short silent WAV, so we can check everything around the real model.

    python -m tests.test_tts
"""
import os
import sys
import tempfile
import wave

from tests.test_core import PASSED, check

import piper_tts
from speech import tts


class StandInVoice:
    """Same method the real Piper voice has (synthesize_wav), but writes silence and records the text."""
    last_text = None

    def synthesize_wav(self, text, wav_file, syn_config=None, set_wav_format=True, include_alignments=False):
        StandInVoice.last_text = text
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * (22050 // 2))  # half a second of silence
        return None


def make_voice_files(folder):
    model = os.path.join(folder, "en_GB-alan-medium.onnx")
    open(model, "wb").write(b"placeholder")
    open(model + ".json", "w").write("{}")
    return model


def test_text_cleanup_and_wav_output():
    folder = tempfile.mkdtemp()
    model = make_voice_files(folder)
    original_load = piper_tts.PiperVoice.load
    piper_tts.PiperVoice.load = staticmethod(lambda path, **kw: StandInVoice())
    try:
        spk = tts.Speaker(model)
        out = os.path.join(folder, "hello.wav")
        path = spk.synthesize("Good evening, sir.<|end|>  <|bos|> How may I help?", out)
        check("the WAV file is written", os.path.exists(out) and path == out)
        check("chat tokens are not sent to the voice",
              StandInVoice.last_text == "Good evening, sir. How may I help?", repr(StandInVoice.last_text))
        with wave.open(out, "rb") as wf:
            check("WAV is 22,050 Hz mono 16-bit (Piper's format)",
                  wf.getframerate() == 22050 and wf.getnchannels() == 1 and wf.getsampwidth() == 2)
        check("empty text is not spoken", spk.synthesize("<|end|>", os.path.join(folder, "x.wav")) is None)
    finally:
        piper_tts.PiperVoice.load = original_load


def test_say_hands_the_file_to_the_player():
    folder = tempfile.mkdtemp()
    model = make_voice_files(folder)
    original_load = piper_tts.PiperVoice.load
    original_play = tts.play_wav
    played = []
    piper_tts.PiperVoice.load = staticmethod(lambda path, **kw: StandInVoice())
    tts.play_wav = lambda path: played.append(path)
    try:
        spk = tts.Speaker(model)
        check("say() speaks non-empty text", spk.say("Recording has started.") is True)
        check("say() played one WAV", len(played) == 1 and played[0].endswith(".wav"))
        check("say() removes its temporary file afterwards", not os.path.exists(played[0]))
        check("say() does nothing for empty text", spk.say("<|end|>") is False and len(played) == 1)
    finally:
        piper_tts.PiperVoice.load = original_load
        tts.play_wav = original_play


def test_missing_voice_gives_a_clear_message():
    try:
        tts.Speaker(os.path.join(tempfile.mkdtemp(), "nope.onnx"))
        check("missing voice raises", False)
    except FileNotFoundError as e:
        check("missing voice tells the user how to fix it", "./voice --setup-tts" in str(e), str(e))


if __name__ == "__main__":
    failed = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            try:
                fn()
            except (Exception, SystemExit) as e:
                failed.append(f"{name}: {e}")
                print(f"  FAIL {e}")
    print(f"\n{len(failed)} TTS test(s) failed")
    if failed:
        print("\n".join(failed))
        sys.exit(1)
