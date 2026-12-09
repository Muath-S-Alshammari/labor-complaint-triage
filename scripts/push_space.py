"""Push the Gradio demo to its ZeroGPU Hugging Face Space in one commit.

Needs huggingface_hub (train or serve group) and `hf auth login`:
uv run --group train python scripts/push_space.py --dry-run
"""

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, SpaceHardware

from complaint_triage.labels import HUB_NAMESPACE, repo_id
from complaint_triage.local_paths import check_no_local_paths
from complaint_triage.model_card import TARGETS

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo"
PACKAGE = "complaint_triage"
PACKAGE_DIR = ROOT / "src" / PACKAGE
SPACE_ID = f"{HUB_NAMESPACE}/labor-complaint-triage-demo"
MODEL_ARG = re.compile(r"^ARG ((?:CATEGORY|URGENCY)_(?:REPO|REVISION))=(\S+)$", re.MULTILINE)
SDK_VERSION = re.compile(r"^sdk_version: (\S+)$", re.MULTILINE)
SETTINGS_HINT = (
    f"Open https://huggingface.co/spaces/{SPACE_ID}/settings, under 'Space hardware' select"
    " 'ZeroGPU', and confirm."
)


def imported_modules(path: Path) -> set[str]:
    """complaint_triage modules a file imports anywhere, function-level imports included."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == PACKAGE:
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(f"{PACKAGE}."):
            names.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            names |= {a.name.split(".")[1] for a in node.names if a.name.startswith(f"{PACKAGE}.")}
    return names


def package_files(entry: Path) -> list[Path]:
    """The package modules entry imports, directly or through other package modules."""
    found, todo = set(), [entry]
    while todo:
        for name in imported_modules(todo.pop()) - found:
            found.add(name)
            todo.append(PACKAGE_DIR / f"{name}.py")
    return [PACKAGE_DIR / "__init__.py"] + [PACKAGE_DIR / f"{n}.py" for n in sorted(found)]


def space_files() -> dict[str, Path]:
    """Path in the Space repo -> local file. An allowlist: nothing else is uploaded."""
    files = {
        "README.md": DEMO_DIR / "README.md",
        "app.py": DEMO_DIR / "app.py",
        "requirements.txt": DEMO_DIR / "requirements.txt",
        "results/selective.json": ROOT / "results" / "selective.json",
    }
    # At the Space root, not under src/: Spaces run `python app.py`, which puts only its own
    # folder on sys.path.
    for f in package_files(files["app.py"]):
        files[f"{PACKAGE}/{f.name}"] = f
    return files


def app_revisions(app: Path) -> dict[str, str]:
    for node in ast.parse(app.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "MODEL_REVISIONS":
            return ast.literal_eval(node.value)
    raise ValueError(f"{app} does not set MODEL_REVISIONS")


def check_models(app: Path) -> None:
    """The app must load the same weights as the root image: the thresholds hold only for them."""
    args = dict(MODEL_ARG.findall((ROOT / "Dockerfile").read_text(encoding="utf-8")))
    expected = {t: (args.get(f"{t.upper()}_REPO"), args.get(f"{t.upper()}_REVISION")) for t in TARGETS}
    revisions = app_revisions(app)
    actual = {t: (repo_id(t), revisions.get(t)) for t in TARGETS}
    if actual != expected:
        raise ValueError(f"demo/app.py loads {actual}, the Dockerfile pins {expected}")


def check_sdk_version(readme: Path) -> None:
    """The Space must run the Gradio version the tests ran with."""
    found = SDK_VERSION.findall(readme.read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [p["version"] for p in lock["package"] if p["name"] == "gradio"]
    if len(found) != 1 or found != locked:
        raise ValueError(f"README sdk_version {found} does not match gradio in uv.lock {locked}")


def prepare() -> dict[str, Path]:
    """The files to upload, after all checks pass."""
    files = space_files()
    missing = [p.relative_to(ROOT).as_posix() for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {missing}")
    check_models(files["app.py"])
    check_sdk_version(files["README.md"])
    for name, f in files.items():
        check_no_local_paths(name, f.read_text(encoding="utf-8"), ROOT)
    return files


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run", action="store_true", help="print the files and README; upload nothing"
    )
    args = parser.parse_args()

    files = prepare()

    if args.dry_run:
        print(f"== {SPACE_ID} (space, gradio sdk, ZeroGPU, public)")
        for name, f in files.items():
            print(f"  {f.relative_to(ROOT).as_posix()} -> {name} ({f.stat().st_size:,} bytes)")
        for name in ("README.md", "requirements.txt"):
            print(f"\n--- {name} ---\n{files[name].read_text(encoding='utf-8')}")
        print("dry run: nothing uploaded")
        return

    api = HfApi()
    api.create_repo(
        SPACE_ID,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=SpaceHardware.ZERO_A10G,
        private=False,
        exist_ok=True,
    )
    # create_repo ignores private= for a Space that already exists.
    if api.repo_info(SPACE_ID, repo_type="space").private:
        raise RuntimeError(f"{SPACE_ID} exists and is private; make it public on the Hub first")
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(f)) for name, f in files.items()
    ]
    commit = api.create_commit(
        SPACE_ID, repo_type="space", operations=operations, commit_message="Deploy demo"
    )
    print(f"pushed {SPACE_ID}: {commit.commit_url}")

    requested = api.get_space_runtime(SPACE_ID).requested_hardware
    if requested != SpaceHardware.ZERO_A10G:
        print(f"the Space requests hardware {requested!r}, not ZeroGPU. {SETTINGS_HINT}")


if __name__ == "__main__":
    main()
