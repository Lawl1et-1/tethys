"""Remote parquet access: reads metadata columns, then only the audio needed."""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import pyarrow.parquet as pq
import requests

META = ["record_number", "note", "observation_date", "location", "signal", "sound", "animal", "display_name", "scientific_name"]


def urls(repo: str) -> list[str]:
    fs = fsspec.filesystem("http")
    with fs.open(f"https://huggingface.co/api/datasets/{repo}/tree/main/data") as f:
        import json

        return [f"https://huggingface.co/datasets/{repo}/resolve/main/{x['path']}" for x in json.load(f)]


def _open(url: str, block: int):
    return fsspec.filesystem("http").open(url, block_size=block, cache_type="readahead")


class ParallelFile(io.RawIOBase):
    """Read-only remote file that splits big reads over many connections."""

    CHUNK = 4 * 2**20

    def __init__(self, url: str, workers: int = 16):
        self.url, self.pos = url, 0
        self.http = requests.Session()
        self.http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
        self.size = int(self._get(0, 1).headers["Content-Range"].split("/")[1])
        self.pool = ThreadPoolExecutor(workers)

    def _get(self, start: int, stop: int) -> requests.Response:
        for attempt in range(6):
            try:
                r = self.http.get(self.url, headers={"Range": f"bytes={start}-{stop - 1}"}, timeout=(15, 45))
                # A 200 would be the whole file, not our slice: never accept it.
                if r.status_code == 206 and len(r.content) == stop - start:
                    return r
                error = f"HTTP {r.status_code}, {len(r.content)} bytes"
            except requests.RequestException as e:
                error = repr(e)
            time.sleep(1.5**attempt)
        raise OSError(f"range {start}-{stop} failed: {error}")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def read(self, n=-1):
        stop = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if stop <= self.pos:
            return b""
        cuts = [*range(self.pos, stop, self.CHUNK), stop]
        data = b"".join(r.content for r in self.pool.map(self._get, cuts[:-1], cuts[1:]))
        self.pos = stop
        return data

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=False)
        super().close()


def read_metadata(repo: str) -> list[dict]:
    def one(url: str) -> list[dict]:
        rows = []
        with _open(url, 2**18) as f:
            pf = pq.ParquetFile(f)
            md = pf.metadata
            audio = next(i for i in range(md.num_columns) if md.schema.column(i).path == "audio.bytes")
            for g in range(pf.num_row_groups):
                mb = md.row_group(g).column(audio).total_compressed_size / 1e6
                for i, r in enumerate(pf.read_row_group(g, columns=META).to_pylist()):
                    rows.append({**r, "_file": url, "_row_group": g, "_row": i, "_group_mb": mb})
        return rows

    with ThreadPoolExecutor(5) as ex:
        return [r for part in ex.map(one, urls(repo)) for r in part]


def fetch_group(url: str, group: int, wanted: dict[int, str], out: Path) -> int:
    """Write the audio of the wanted rows ({row: record_id}) as files."""
    todo = {i: rid for i, rid in wanted.items() if not (out / f"{rid}.wav").exists()}
    if not todo:
        return 0
    with ParallelFile(url) as f:
        col = pq.ParquetFile(f).read_row_group(group, columns=["audio"])["audio"]
    for i, rid in todo.items():
        tmp = out / f"{rid}.part"
        tmp.write_bytes(col[i].as_py()["bytes"])
        tmp.replace(out / f"{rid}.wav")  # atomic: a killed run leaves no half file
    return len(todo)
