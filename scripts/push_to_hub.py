"""Push the selected AraBERT models to the Hugging Face Hub with generated model cards.

Needs the train dependency group and `hf auth login`:
uv run --group train python scripts/push_to_hub.py --dry-run
"""

import argparse
import json
import struct
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from complaint_triage.model_card import TARGETS, build_model_card, card_labels, repo_id

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ARABERT_JSON = ROOT / "results" / "arabert.json"
# An allowlist, not a denylist: training_args.bin and anything added to models/ later stay local.
UPLOAD_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


def local_path_needles() -> list[str]:
    paths = {str(ROOT), ROOT.as_posix(), str(Path.home()), Path.home().as_posix()}
    # JSON files store Windows backslashes escaped.
    paths |= {p.replace("\\", "\\\\") for p in paths}
    return sorted(p.lower() for p in paths)


def scanned_text(path: Path) -> str:
    """Text that could hold a path: the whole file, or only the JSON header of a safetensors file."""
    if path.suffix == ".safetensors":
        with path.open("rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            return f.read(header_len).decode("utf-8")
    return path.read_text(encoding="utf-8")


def check_no_local_paths(name: str, text: str) -> None:
    lowered = text.lower()
    for needle in local_path_needles():
        if needle in lowered:
            raise ValueError(f"{name} contains the local path {needle}")


def prepare(target: str, arabert: dict) -> tuple[str, list[Path], str]:
    """(repo id, files to upload, README text), after all checks pass."""
    model_dir = MODELS_DIR / f"arabert_{target}"
    files = [model_dir / name for name in UPLOAD_FILES]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"{model_dir} is missing {missing}")

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    id2label = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    if id2label != card_labels(arabert, target):
        raise ValueError(f"{model_dir} labels {id2label} do not match results/arabert.json")

    card = build_model_card(ROOT, target)
    for f in files:
        check_no_local_paths(f.relative_to(ROOT).as_posix(), scanned_text(f))
    check_no_local_paths("README.md", card)
    return repo_id(target), files, card


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run", action="store_true", help="print the files and README per repo; upload nothing"
    )
    args = parser.parse_args()

    arabert = json.loads(ARABERT_JSON.read_text(encoding="utf-8"))
    # Check both targets before uploading either.
    plans = [prepare(target, arabert) for target in TARGETS]

    if args.dry_run:
        for repo, files, card in plans:
            print(f"== {repo} (public)")
            for f in files:
                print(f"  {f.relative_to(ROOT).as_posix()} -> {f.name} ({f.stat().st_size:,} bytes)")
            print(f"  generated -> README.md ({len(card.encode('utf-8')):,} bytes)")
            print(f"\n--- README.md for {repo} ---\n{card}")
        print("dry run: nothing uploaded")
        return

    api = HfApi()
    for repo, files, card in plans:
        api.create_repo(repo, private=False, exist_ok=True)
        # create_repo ignores private= for a repo that already exists.
        if api.repo_info(repo).private:
            raise RuntimeError(f"{repo} exists and is private; make it public on the Hub first")
        operations = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f)) for f in files]
        operations.append(
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8"))
        )
        commit = api.create_commit(
            repo, operations=operations, commit_message="Upload model, tokenizer and model card"
        )
        print(f"pushed {repo}: {commit.commit_url}")


if __name__ == "__main__":
    main()
