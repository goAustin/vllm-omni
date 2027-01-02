"""Fetch only the two audio fixtures and causal vocoder files from V05's checkpoint."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REV = "360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be"
REPO = "https://huggingface.co/openbmb/MiniCPM-o-5_5"
CURL = ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(model):
    info = json.loads(
        subprocess.check_output([*CURL, REPO.replace(".co/", ".co/api/models/") + "/revision/" + REV + "?blobs=true"])
    )
    if info["sha"] != REV:
        raise ValueError("Unexpected checkpoint revision")
    for entry in info["siblings"]:
        name = entry["rfilename"]
        if not (
            name.startswith("assets/token2wav_causal_vocoder/")
            or name in {"assets/ref_audio_en.wav", "assets/ref_audio_zh.wav"}
        ):
            continue
        dest = model / name
        if not dest.resolve().is_relative_to(model.resolve()):
            raise ValueError(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.get("lfs", {}).get("sha256")
        if dest.is_file() and expected and digest(dest) == expected:
            continue
        print(name, entry["size"], flush=True)
        part = dest.with_suffix(dest.suffix + ".part")
        subprocess.run([*CURL, f"{REPO}/resolve/{REV}/{name}", "-o", part], check=True)
        if part.stat().st_size != entry["size"] or (expected and digest(part) != expected):
            raise ValueError(f"File verification failed for {name}")
        part.replace(dest)
    (model / "revision.txt").write_text(REV + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
