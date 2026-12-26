"""Download the original recordings from the project's release and put them back in place (about 2 GB).

python scripts/get_files.py            everything
python scripts/get_files.py recordings one file, by the start of its name
"""
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
URL = "https://github.com/Lawl1et-1/ancestral-voice/releases/download/files/"


def main(start=""):
    for f in json.load(urllib.request.urlopen(URL + "files.json")):
        if not f["name"].startswith(start):
            continue
        out = R / "data" / f["name"]
        print(f["name"], f["mb"], "MB")
        urllib.request.urlretrieve(URL + f["name"], out)
        with open(out, "rb") as h:
            if hashlib.file_digest(h, "sha256").hexdigest() != f["sha256"]:
                sys.exit(f"{f['name']} arrived damaged. Run this again.")
        with zipfile.ZipFile(out) as z:
            z.extractall(R)
        out.unlink()


if __name__ == "__main__":
    main(*sys.argv[1:])
