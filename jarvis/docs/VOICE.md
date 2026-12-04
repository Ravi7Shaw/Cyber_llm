# Voice (text and speech)
## Talk to Jarvis by voice

Your speech goes through Whisper (speech to text, any voice or accent), the Jarvis model answers and
calls tools, and Piper speaks the reply in a British male voice (en_GB "alan", MIT license). That voice is
used to get a butler-style sound. It is not, and does not copy, any actor's voice.

```bash
chmod +x voice                          # only once, if the execute bit was lost
./voice --setup                         # install voice packages, download the voice (about 63 MB)
./voice                                 # voice chat: press Enter, speak, press Enter to stop
./voice --type                          # type instead of speaking
./voice --say Good evening, sir.        # test the voice
./voice --listen-file clip.wav          # test speech to text on a recording
```

In the chat: press Enter to talk, type and press Enter to send text, `/mute` and `/unmute` turn spoken
replies off and on, `/quit` exits.

Files: `speech/tts.py` (Piper text to speech), `speech/stt.py` (faster-whisper speech to text),
`speech/voice_chat.py` (the loop), `speech/download_voice.py`, `voices/` (the voice model), `tests/test_voice.py`.

Notes:
- Microphone support needs PortAudio: `sudo apt install libportaudio2` on Linux, `brew install portaudio` on
  macOS. Windows wheels include it. Without it, use `./voice --type`.
- Whisper `small` (about 480 MB) is the default. Use `--whisper medium` for better accuracy on a 6 GB card,
  if the LLM and Whisper together fit in memory.
- The chat model is English-only, so speak English for good replies. Whisper itself detects other languages.
- Every reply is spoken through the same path as typed text, so the voice cannot say anything the model
  would not write.

### Test the voice on a plain CPU (no GPU, no PyTorch)

```bash
chmod +x voice               # once, if needed
./voice --setup-tts          # small install: Piper + the voice model only (about 63 MB)
./voice --save hello.wav Good evening, sir.    # writes hello.wav; works without a sound device
./voice --say Good evening, sir.               # plays it, if you have an audio output
```

On Linux, `--say` uses `sounddevice` (needs `libportaudio2`) or falls back to `paplay` / `aplay`.
On macOS it uses `afplay`, on Windows PowerShell. `--save` needs none of these.

## Round trip check (sentence to voice to text)

```bash
./voice --roundtrip Good morning, sir.    # text -> voice -> text, prints a match score
./voice --echo                            # speak; the voice repeats what it heard
```

`--roundtrip` needs no microphone. The score is 100% when the words match, ignoring case and punctuation.

## Talk to Jarvis (full voice chat)

1. Put your trained files where the program looks for them:
   - `checkpoints/sft_last.pt` (the model from training, or pass `--ckpt PATH`)
   - `data/tokenizer.json` (the tokenizer from training)
2. Install once: `./voice --setup` (on a laptop this installs the small CPU build of PyTorch).
3. Run: `./voice`

Each turn: press Enter, speak, press Enter to stop. Your words go to Whisper (text), then to the Jarvis
model, which writes a reply. The reply is spoken in the Alfred-style voice. Type instead with `./voice --type`.
Replies are capped at 96 tokens, because a CPU is slow with long replies. Use `--max_new` to change this.
