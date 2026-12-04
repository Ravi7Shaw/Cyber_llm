"""Voice-pipeline tests that need no microphone, speaker, Whisper or Piper model.
Run with:  python -m tests.test_voice
"""
import sys

import numpy as np
import torch

from agent import MAX_HISTORY_MESSAGES, complete, fit_messages, respond
from jarvis.chat import encode_prompt, with_system
from jarvis.model import Jarvis
from speech.stt import MIN_RMS, SAMPLE_RATE, transcribe_audio
from speech.tts import clean_for_speech
from speech.voice_chat import chat_loop
from tests.test_core import check, tiny_cfg, tiny_tokenizer, PASSED


class NoModel:
    """Stands in for Whisper. Calling it means the code wrongly tried to transcribe."""
    def transcribe(self, *a, **k):
        raise AssertionError("silence or a very short clip should never reach the speech model")


def test_silence_is_not_sent_to_whisper():
    check("short clip returns '' without calling the model",
          transcribe_audio(NoModel(), np.zeros(SAMPLE_RATE // 10, np.float32)) == "")
    check("silent clip returns '' without calling the model",
          transcribe_audio(NoModel(), np.zeros(SAMPLE_RATE * 2, np.float32)) == "")
    quiet = (np.random.RandomState(0).randn(SAMPLE_RATE * 2) * (MIN_RMS / 10)).astype(np.float32)
    check("very quiet background noise returns '' without calling the model",
          transcribe_audio(NoModel(), quiet) == "")


def test_clean_for_speech():
    out = clean_for_speech("Recording has started.<|end|>  <|bos|>  Anything else?")
    check("chat tokens are removed before speaking", "<|" not in out and "|>" not in out, out)
    check("whitespace is tidied", out == "Recording has started. Anything else?", out)
    check("empty text stays empty", clean_for_speech("<|end|>") == "")


def test_prompt_trimming_keeps_system_prompt():
    tok = tiny_tokenizer()
    history = []
    for i in range(30):
        history += [{"role": "user", "content": f"question {i} " + "word " * 60},
                    {"role": "assistant", "content": f"answer {i} " + "word " * 60}]
    msgs = with_system(history + [{"role": "user", "content": "start recording"}])
    budget = 2048 - 160
    fitted, ids = fit_messages(tok, msgs, budget)
    check("trimmed prompt fits the budget", len(ids) <= budget, f"{len(ids)} tokens")
    check("the system prompt (tool list) is kept", fitted[0]["role"] == "system")
    check("the newest user message is kept", fitted[-1]["content"] == "start recording")
    check("old turns were actually dropped", len(fitted) < len(msgs))


def test_respond_and_chat_loop_with_fake_io():
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    end_id = tok.token_to_id("<|end|>")
    model = Jarvis(tiny_cfg(vocab_size=tok.get_vocab_size(), max_seq_len=2048)).eval()
    dev = torch.device("cpu")

    reply, tool_log, turns = respond(model, tok, [], "start recording", dev, end_id, max_new=4)
    check("respond returns a string reply", isinstance(reply, str))
    check("respond returns the new turns to keep", turns[0]["role"] == "user"
          and turns[-1]["role"] == "assistant")

    lines = iter(["hello there", "", "/mute", "hi again", "/unmute", "bye", "/quit"])
    spoken, printed = [], []
    chat_loop(model, tok, end_id, dev,
              listen=lambda: next(lines),
              speak=spoken.append,
              max_new=4,
              reply_out=printed.append)
    check("chat loop speaks replies only when not muted", len(spoken) == 2, f"spoke {len(spoken)}")
    check("the mute command stopped speech for one turn", any("spoken replies are off" in p for p in printed))
    check("the loop exits on /quit", printed and printed[-1].startswith("jarvis>"))


def test_wav_files_are_read_without_pyav():
    """Regression: faster-whisper's decoder (PyAV 19) crashed on WAV files. We read WAV ourselves."""
    import os
    import tempfile
    import wave
    from speech.stt import SAMPLE_RATE, read_wav, transcribe_file

    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "t.wav")
    with wave.open(path, "wb") as wf:  # stereo, 22,050 Hz: the format Piper writes is mono, this is harder
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(np.zeros(22050 * 2, np.int16).tobytes())
    audio = read_wav(path)
    check("WAV is converted to 16 kHz mono float32",
          abs(len(audio) - SAMPLE_RATE) <= 1 and audio.dtype == np.float32, f"{len(audio)} samples")

    class Info:
        language = "en"

    class Seg:
        text = " Good morning. "

    class FakeWhisper:
        got = None

        def transcribe(self, audio_in, **kw):
            self.got = audio_in
            return [Seg()], Info()

    m = FakeWhisper()
    text, lang = transcribe_file(m, path)
    check("transcribe_file gives Whisper a numpy array, not a file path", isinstance(m.got, np.ndarray))
    check("transcript is trimmed", text == "Good morning.", repr(text))
    check("language is reported", lang == "en")

    short = os.path.join(folder, "short.wav")
    with wave.open(short, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(1600, np.int16).tobytes())  # 0.1 s
    m2 = FakeWhisper()
    check("a 0.1 s clip returns '' without calling the model", transcribe_file(m2, short)[0] == ""
          and m2.got is None)


def test_round_trip_similarity():
    from speech.roundtrip import similarity
    check("identical sentences score 100%", similarity("Good morning, sir.", "good morning sir") == 1.0)
    check("case and punctuation are ignored", similarity("Good Morning!", "good morning") == 1.0)
    check("a different sentence scores low", similarity("Good morning sir", "turn on the lights") < 0.5)
    check("a near miss scores in between", 0.5 < similarity("Good morning sir", "good morning sare") < 1.0)
    check("empty original is 0", similarity("", "anything") == 0.0)


def test_round_trip_plays_the_voice_file():
    """The round trip should play the voice file it made, and must not crash if no audio device exists."""
    import os
    import speech.roundtrip as rt
    played = []
    orig_play, orig_load, orig_synth = rt.play_wav, rt.load_model, rt.Speaker.synthesize

    class Fake:
        def transcribe(self, audio, **kw):
            class I: language = "en"
            class S: text = " Good morning. "
            return [S()], I()

    def fake_synth(self, text, wav_path):
        import wave
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(22050)
            wf.writeframes(b"\x00\x00" * 11025)
        return wav_path

    import tempfile
    folder = tempfile.mkdtemp()
    model = os.path.join(folder, "v.onnx")
    open(model, "wb").write(b"x"); open(model + ".json", "w").write("{}")
    import piper_tts
    orig_piper = piper_tts.PiperVoice.load
    piper_tts.PiperVoice.load = staticmethod(lambda p, **kw: object())
    rt.play_wav = lambda path: played.append(path)
    rt.load_model = lambda name: Fake()
    rt.Speaker.synthesize = fake_synth
    try:
        rt.text_round_trip("Good morning.", model, "small", os.path.join(folder, "rt.wav"), speak=True)
        check("round trip plays the voice file it made", played == [os.path.join(folder, "rt.wav")])
        def no_audio(path): raise RuntimeError("No audio output found")
        rt.play_wav = no_audio
        heard, score = rt.text_round_trip("Good morning.", model, "small", os.path.join(folder, "rt.wav"), speak=True)
        check("a missing audio device does not crash the round trip", heard == "Good morning." and score == 1.0)
    finally:
        rt.play_wav, rt.load_model, rt.Speaker.synthesize = orig_play, orig_load, orig_synth
        piper_tts.PiperVoice.load = orig_piper


def test_full_voice_chat_program_wiring():
    """Runs the real speech.voice_chat program with a real checkpoint and tokenizer. Only the
    microphone, the speech recognizer and the speaker are stand-ins. Checks the whole path:
    press Enter -> record -> recognise -> model answers -> the answer is spoken."""
    import builtins
    import contextlib
    import io
    import os
    import sys
    import tempfile
    import speech.voice_chat as vc

    folder = tempfile.mkdtemp()
    tok = tiny_tokenizer()
    tok_path = os.path.join(folder, "tokenizer.json")
    tok.save(tok_path)
    cfg = tiny_cfg(vocab_size=tok.get_vocab_size(), max_seq_len=2048)
    ckpt = os.path.join(folder, "sft_last.pt")
    torch.save({"model": Jarvis(cfg).state_dict(), "cfg": cfg.__dict__, "step": 0, "opt": {}}, ckpt)
    voice_path = os.path.join(folder, "voice.onnx")
    open(voice_path, "wb").write(b"x")

    spoken = []

    class FakeSpeaker:
        def __init__(self, path):
            self.path = path

        def say(self, text):
            spoken.append(text)
            return True

    replies = iter(["", "/quit"])  # press Enter to talk, then quit
    saved = (vc.Speaker, vc.load_stt, vc.record_push_to_talk, vc.transcribe_audio, builtins.input, sys.argv)
    vc.Speaker = FakeSpeaker
    vc.load_stt = lambda name, device=None: object()
    vc.record_push_to_talk = lambda: np.zeros(SAMPLE_RATE, np.float32)
    vc.transcribe_audio = lambda stt, audio: "good morning"
    builtins.input = lambda prompt="": next(replies)
    sys.argv = ["voice_chat", "--ckpt", ckpt, "--tokenizer", tok_path, "--voice", voice_path, "--max_new", "4"]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            vc.main()
    finally:
        (vc.Speaker, vc.load_stt, vc.record_push_to_talk, vc.transcribe_audio, builtins.input, sys.argv) = saved
    printed = out.getvalue()
    check("the speech is recognised and shown", "you said: good morning" in printed, printed[:120])
    check("the model answers", "jarvis> " in printed)
    check("the answer is spoken once", len(spoken) == 1, f"spoken {len(spoken)}")


if __name__ == "__main__":
    torch.manual_seed(0)
    failed = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            try:
                fn()
            except (Exception, SystemExit) as e:
                failed.append(f"{name}: {e}")
                print(f"  FAIL {e}")
    print(f"\n{len(PASSED)} checks passed in total, {len(failed)} voice test(s) failed")
    if failed:
        print("\n".join(failed))
        sys.exit(1)
