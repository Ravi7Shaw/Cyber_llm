"""Speech to text with faster-whisper. Works with any voice and accent (it is multilingual).

    python -m speech.stt --file recording.wav            # transcribe a file (wav, mp3, m4a, ...)
    python -m speech.stt                                  # push-to-talk from the microphone

The first run downloads the Whisper model from HuggingFace (about 480 MB for 'small').
Whisper's model is trained on many voices, so it handles any speaker. The chat model is English-only,
so replies are best when you speak English.
"""
import argparse

import numpy as np

SAMPLE_RATE = 16000       # Whisper expects 16 kHz mono
MIN_SECONDS = 0.4         # shorter clips are almost always a mis-press
MIN_RMS = 0.005           # quieter than this is treated as silence (stops "Thank you." hallucinations)


def load_model(name="small", device=None):
    from faster_whisper import WhisperModel
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(name, device=device, compute_type=compute_type)


def record_push_to_talk():
    """Record from the default microphone until the user presses Enter. Returns float32 mono audio."""
    try:
        import sounddevice as sd
    except OSError as e:  # PortAudio missing
        raise RuntimeError(
            "Microphone support needs PortAudio. Linux: sudo apt install libportaudio2. "
            "macOS: brew install portaudio. Or type your message instead.") from e
    chunks = []

    def callback(indata, frames, time, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input("  listening... press Enter when you have finished ")
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=0)[:, 0]


def transcribe_audio(model, audio):
    """Transcribe a float32 mono array at 16 kHz. Returns '' for silence or very short clips."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < SAMPLE_RATE * MIN_SECONDS:
        return ""
    if float(np.sqrt(np.mean(audio ** 2))) < MIN_RMS:
        return ""
    segments, _info = model.transcribe(audio, language=None, vad_filter=True, beam_size=5)
    return " ".join(s.text.strip() for s in segments).strip()


def resample(x, src_rate, dst_rate=SAMPLE_RATE):
    """Linear resampling. Good enough for speech recognition, and needs no extra library."""
    if src_rate == dst_rate or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * dst_rate / src_rate))
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def read_wav(path):
    """Read a 16-bit PCM WAV file into 16 kHz mono float32. Uses only the standard library,
    so it does not depend on PyAV, which is what faster-whisper uses for other formats."""
    import wave
    with wave.open(path, "rb") as wf:
        rate, channels, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"{path} must be 16-bit PCM WAV (got {8 * width}-bit). Convert it first.")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return resample(x, rate, SAMPLE_RATE)


def transcribe_file(model, path):
    """Transcribe an audio file. WAV files are read directly; other formats use faster-whisper's decoder."""
    if path.lower().endswith(".wav"):
        audio = read_wav(path)
        if audio.size < SAMPLE_RATE * MIN_SECONDS:
            return "", None
        segments, info = model.transcribe(audio, language=None, vad_filter=True, beam_size=5)
    else:
        segments, info = model.transcribe(path, language=None, vad_filter=True, beam_size=5)
    return " ".join(s.text.strip() for s in segments).strip(), info.language


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=None)
    ap.add_argument("--model", default="small", help="tiny, base, small, medium, large-v3")
    a = ap.parse_args()
    m = load_model(a.model)
    if a.file:
        text, lang = transcribe_file(m, a.file)
        print(f"[{lang}] {text}")
    else:
        print("you can talk now")
        print("you said:", transcribe_audio(m, record_push_to_talk()))
