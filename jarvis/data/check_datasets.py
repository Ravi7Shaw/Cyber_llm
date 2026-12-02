"""Check that the HuggingFace datasets the pipeline needs exist, and print their licenses.

    python -m data.check_datasets [--fineweb_config sample-10BT]

Exit codes:
  0  every dataset and required file was found
  1  a dataset or required file is missing (the pipeline must not continue)
  3  huggingface.co could not be reached (network problem, not a missing dataset)
"""
import argparse
import sys

from huggingface_hub import HfApi
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

REQUIRED = [
    {
        "repo": "OpenAssistant/oasst1",
        "needs": lambda files: any(f.endswith(".parquet") and "train" in f for f in files),
        "needs_text": "train parquet split",
    },
    {
        "repo": "HuggingFaceFW/fineweb-edu",
        "needs": None,  # filled in from --fineweb_config
        "needs_text": "sample/<config>/ parquet files",
    },
    {
        "repo": "roneneldan/TinyStories",
        "needs": lambda files: "TinyStories-train.txt" in files,
        "needs_text": "TinyStories-train.txt",
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb_config", default="sample-10BT")
    ap.add_argument("--skip_tinystories", action="store_true")
    a = ap.parse_args()

    api = HfApi()
    missing, unreachable = [], []
    for spec in REQUIRED:
        if spec["repo"] == "roneneldan/TinyStories" and a.skip_tinystories:
            continue
        repo = spec["repo"]
        try:
            info = api.dataset_info(repo)
            files = api.list_repo_files(repo, repo_type="dataset")
        except GatedRepoError:
            missing.append(f"{repo}: gated dataset. Log in with `huggingface-cli login` and accept its terms on the dataset page")
            continue
        except RepositoryNotFoundError:
            # HuggingFace answers 401 for unknown repos when not logged in, so this also covers "does not exist"
            missing.append(f"{repo}: dataset not found on HuggingFace (check the name)")
            continue
        except HfHubHTTPError as e:
            unreachable.append(f"{repo}: HTTP error: {e}")
            continue
        except Exception as e:  # DNS, proxy, timeout, ...
            unreachable.append(f"{repo}: {type(e).__name__}: {e}")
            continue

        license_ = getattr(info.card_data, "license", None) if info.card_data else None
        if repo == "HuggingFaceFW/fineweb-edu":
            prefix = f"sample/{a.fineweb_config}/"
            ok = any(f.startswith(prefix) and f.endswith(".parquet") for f in files)
            need = f"config '{a.fineweb_config}' (files under {prefix})"
        else:
            ok = spec["needs"](files)
            need = spec["needs_text"]

        if ok:
            print(f"OK       {repo:<28} license={license_}  has {need}")
        else:
            missing.append(f"{repo}: required {need} not found")

    for line in unreachable:
        print("UNREACHABLE", line)
    for line in missing:
        print("MISSING  ", line)

    if missing:
        sys.exit(1)
    if unreachable:
        print("\nCould not reach huggingface.co. Check your internet, proxy or firewall settings.")
        sys.exit(3)
    print("\nAll datasets found.")


if __name__ == "__main__":
    main()
