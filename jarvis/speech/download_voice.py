"""Download the British male voice (Piper en_GB 'alan', medium) into voices/.

    python -m speech.download_voice
"""
import os
import shutil

from huggingface_hub import hf_hub_download

REPO = "rhasspy/piper-voices"
BASE = "en/en_GB/alan/medium/en_GB-alan-medium"
FILES = [BASE + ".onnx", BASE + ".onnx.json"]


def main(dest="voices"):
    os.makedirs(dest, exist_ok=True)
    for name in FILES:
        cached = hf_hub_download(repo_id=REPO, filename=name, repo_type="model")
        target = os.path.join(dest, os.path.basename(name))
        shutil.copyfile(cached, target)
        print(f"voice file ready: {target}  ({os.path.getsize(target) / 1e6:.1f} MB)")
    print("Voice model: rhasspy/piper-voices, en_GB alan medium (MIT license).")


if __name__ == "__main__":
    main()
