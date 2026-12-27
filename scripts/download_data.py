#!/usr/bin/env python
"""Download the two public datasets, SEVIR (VIL images) and TAASRAD19, into the data folder (see docs/DATA.md).

  python scripts/download_data.py sevir     CATALOG.csv and the 14 VIL files of 2017-2019 (147 GB) -> RainCatcher_data/sevir/raw/
  python scripts/download_data.py taasrad   hdf_metadata.csv, mask.png and hdf_archives.zip (34 GB) of Zenodo record 3591404
                                            -> RainCatcher_data/taasrad19/raw/; the archive is then unpacked (another 34 GB)
                                            to RainCatcher_data/taasrad19/raw/hdf_archives_raw/hdf_archives/*.hdf5
  python scripts/download_data.py all       both

  --dry-run   list the files, their sizes and what is missing; nothing is downloaded
  --urls      print the addresses of the files and stop (for another download program)
  --check     also compute the SHA-256 of the files that are already complete
  --force     keep a file whose size or SHA-256 is not the expected one (the archive has changed)

A file of 1 GB or more is downloaded in 8 parts at the same time, because Zenodo sent only 1 to 2 MB/s per connection when
this was written; the parts are joined afterwards, which needs room for a second copy of that file for a moment. A download
that was interrupted continues where it stopped when the script is run again. Every downloaded file is compared with the
size and the SHA-256 of the copy that the paper used; on 27 December 2026 both archives still offered exactly these files.
Afterwards, scripts/prepare_data.py converts the files to the arrays that the code reads.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, concurrent.futures, errno, hashlib, http.client, os, shutil, threading, time, urllib.error, urllib.request, zipfile
from raincatcher.datasets import RAW

SOURCE = dict(sevir="https://sevir.s3.us-west-2.amazonaws.com/",        # the public archive of SEVIR (Amazon S3)
              taasrad="https://zenodo.org/records/3591404/files/")      # TAASRAD19 Radar Sequences 2010-2019, version 1.0.0
FILES = dict(   # path in the archive, bytes, SHA-256 of the copy used for the paper
    sevir=[
        ("CATALOG.csv", 33838047, "3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57"),
        ("data/vil/2017/SEVIR_VIL_RANDOMEVENTS_2017_0501_0831.h5", 10404525376, "84453720764d7a26482bfbdcf1d2335d9a5535dcc84e84a8ef3061606c5c0b93"),
        ("data/vil/2017/SEVIR_VIL_RANDOMEVENTS_2017_0901_1231.h5", 13728191896, "f551f111a5963343058665c959d6e06b6dbf059a5b9281773a74cd23291e2d7f"),
        ("data/vil/2017/SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5", 1394497418, "46c49ddc3a87b9b88c44a50a442a9419a79d3b54498c719fcc7fd1887c12711e"),
        ("data/vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5", 4949371586, "dc972dada522a913f15060639631b7f853e8551d8183a80a9039bfb00113b7ef"),
        ("data/vil/2018/SEVIR_VIL_RANDOMEVENTS_2018_0101_0430.h5", 12369823840, "1ad1ff1b1a63aee911012a74eb5159a78d95c52ce475fbeec42658ced2bab950"),
        ("data/vil/2018/SEVIR_VIL_RANDOMEVENTS_2018_0501_0831.h5", 17109661312, "afdd164f118000957e7cfc7c7bc2a61780ecf1db7a463c343aa8a8d2c7cf9997"),
        ("data/vil/2018/SEVIR_VIL_RANDOMEVENTS_2018_0901_1231.h5", 16213716424, "522648287a7303e1ffa2c3092f045a832e01405f08f407d6202491cd0b9229cb"),
        ("data/vil/2018/SEVIR_VIL_STORMEVENTS_2018_0101_0630.h5", 5729709818, "635c2508521535d215f67e05c383479b76ed6609d3be869cb465891899b1d2c9"),
        ("data/vil/2018/SEVIR_VIL_STORMEVENTS_2018_0701_1231.h5", 6119878934, "c4f97b8fc5d7d0736706eaff867b4b2a97e36a3f296f4bef9f6bd21f33f420f6"),
        ("data/vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0101_0430.h5", 16300420768, "53ab00c7a734518c57f8a09ea24447f4823715140c8ce7d1011df8458ec2484d"),
        ("data/vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0501_0831.h5", 16791745384, "edf02ff0972e4db8e81c60a20128adefbe84932d60cff53bad2d7e954c3144d4"),
        ("data/vil/2019/SEVIR_VIL_RANDOMEVENTS_2019_0901_1231.h5", 16177589614, "4514d29ad43344af49a5a5eed931a0dd855b62ee632911949939e772356eda1f"),
        ("data/vil/2019/SEVIR_VIL_STORMEVENTS_2019_0101_0630.h5", 6148780350, "c2f88500e49e066b1d874ae27e330b0762e2c13d5306fe53772ce6edba584cf5"),
        ("data/vil/2019/SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5", 3908920610, "426a7e6600b7f52f9c49275940dde81494f41384ccfd56e4859a8078687534c4"),
    ],
    taasrad=[
        ("hdf_metadata.csv", 121181, "54bad13e39d5c4fcbb587c97f3687e409e3e7ebc6c3aca04005d19b20b8e99a7"),
        ("mask.png", 4059, "557b2e9354d3485c326ec374a018af314ae6e62f965accec527da691701fdda7"),
        ("hdf_archives.zip", 34426557561, "2651b613dcc34555e392b5c3cb7e59b28450246611935ce03b7d275fb84e4f7e"),
    ],
)
UNPACKED = 34448530217    # bytes of the 1,400 files in hdf_archives.zip: 1,399 daily files and all_data.hdf5, which is not used
NEXT = dict(sevir="python scripts/prepare_data.py sevir      (writes a 75 GB array)",
            taasrad="python scripts/prepare_data.py taasrad    (writes a 10.4 GB array)")
LARGE, CONNECTIONS = 10 ** 9, 8      # a file of LARGE bytes or more is downloaded in CONNECTIONS parts at the same time
AGENT = {"User-Agent": "RainCatcher download_data.py"}


class Failed(Exception):
    """A download that cannot go on; the message says why."""


def size_text(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24): h.update(block)
    return h.hexdigest()


def parts_of(dest, size):
    """-> [(file, first byte, end)]: the files of an unfinished download of dest, one part or CONNECTIONS parts."""
    if size < LARGE: return [(dest.with_name(dest.name + ".part"), 0, size)]
    step = -(-size // CONNECTIONS)
    return [(dest.with_name(f"{dest.name}.part{i + 1}of{CONNECTIONS}"), a, min(a + step, size)) for i, a in enumerate(range(0, size, step))]


def on_disk(dest, size):
    """-> the bytes of dest that are there: the file itself, or the parts of its unfinished download."""
    if dest.is_file(): return dest.stat().st_size
    return sum(min(p.stat().st_size, b - a) for p, a, b in parts_of(dest, size) if p.is_file())


def remote_size(url):
    """-> the size in bytes that the archive announces for url (None if it cannot be asked now)."""
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=AGENT), timeout=60) as r:
                n = r.headers.get("Content-Length"); return int(n) if n is not None else None
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429) and e.code < 500: sys.exit(f"{url}: HTTP {e.code} {e.reason}")
        except (urllib.error.URLError, http.client.HTTPException, OSError): pass
        time.sleep(5)
    return None


def fetch(url, path, a, b, whole, count, stop):
    """Write the bytes a .. b - 1 of url to path, after the bytes that path already has. whole: this part is the whole file."""
    stalled = 0
    while not stop.is_set():
        have = path.stat().st_size if path.exists() else 0
        if have == b - a: return
        if have > b - a: raise Failed(f"{path}: {have} bytes, more than the {b - a} expected. Remove this file and run the script again.")
        before, err = have, "the connection was closed"
        req = urllib.request.Request(url, headers=AGENT)
        ranged = not (whole and have == 0)
        if ranged: req.add_header("Range", f"bytes={a + have}-{b - 1}")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if ranged and r.status != 206:
                    if not whole: raise Failed(f"{url}: the server sent HTTP {r.status} instead of the requested part of the file.")
                    have = 0                                               # the server sends the whole file again
                with open(path, "ab" if have else "wb") as f:
                    while not stop.is_set() and (block := r.read(1 << 22)):     # ends early, without an error, if the connection closes
                        f.write(block); have += len(block); count[path] = have
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429) and e.code < 500: raise Failed(f"{url}: HTTP {e.code} {e.reason}")
            err = e
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:    # connection lost or timed out
            if getattr(e, "errno", None) in (errno.ENOSPC, errno.EDQUOT): raise       # the drive is full
            err = e
        now = path.stat().st_size if path.exists() else 0
        if now == b - a or stop.is_set(): continue
        stalled = 0 if now > before else stalled + 1
        if stalled >= 8: raise Failed(f"{url}: no progress in 8 attempts ({err}). Run the script again to continue.")
        wait = min(60, 5 * (stalled + 1))
        print(f"    {path.name}: interrupted after {size_text(now)} ({err}); continuing in {wait} s", flush=True); stop.wait(wait)


def download(url, dest, size):
    """Download url to dest. The parts of an interrupted download stay next to dest, and the next call continues them."""
    parts = parts_of(dest, size); joined = dest.with_name(dest.name + ".part")
    count = {p: (p.stat().st_size if p.exists() else 0) for p, _, _ in parts}
    stop, t0, first = threading.Event(), time.time(), sum(count.values())
    with concurrent.futures.ThreadPoolExecutor(len(parts)) as pool:
        jobs = [pool.submit(fetch, url, p, a, b, len(parts) == 1, count, stop) for p, a, b in parts]
        try:
            while True:
                done, running = concurrent.futures.wait(jobs, timeout=30, return_when=concurrent.futures.FIRST_EXCEPTION)
                for job in done: job.result()                              # raises what stopped a part
                if not running: break
                have = sum(count.values())
                print(f"    {100 * have / size:5.1f} % of {size_text(size)}, {(have - first) / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
        except BaseException:
            stop.set(); raise
    if len(parts) > 1:                                                     # join the parts
        with open(joined, "wb") as out:
            for p, _, _ in parts:
                with open(p, "rb") as f: shutil.copyfileobj(f, out, 1 << 24)
            out.flush(); os.fsync(out.fileno())
    os.replace(joined, dest)
    if len(parts) > 1:
        for p, _, _ in parts: p.unlink()


def unpack(archive, out):
    """Unpack the files of archive that are not yet in out with their full size (zipfile checks the CRC-32 of each)."""
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        todo = [m for m in members if not ((out / m.filename).is_file() and (out / m.filename).stat().st_size == m.file_size)]
        if not todo:
            print(f"  {'unpacked':12s} {size_text(sum(m.file_size for m in members)):>9s}  {len(members)} files in {out}", flush=True); return
        print(f"  unpacking    {size_text(sum(m.file_size for m in todo)):>9s}  {len(todo)} of {len(members)} files to {out}", flush=True)
        t1 = time.time()
        for i, m in enumerate(todo):
            z.extract(m, out)
            if time.time() - t1 > 30: t1 = time.time(); print(f"    {i + 1} of {len(todo)} files", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Download SEVIR (VIL) and TAASRAD19 into the data folder (see docs/DATA.md).")
    ap.add_argument("dataset", choices=["sevir", "taasrad", "all"])
    ap.add_argument("--dry-run", action="store_true", help="list the files and what is missing; download nothing")
    ap.add_argument("--urls", action="store_true", help="print the addresses of the files and stop")
    ap.add_argument("--check", action="store_true", help="also compute the SHA-256 of the files that are already complete")
    ap.add_argument("--force", action="store_true", help="keep a file whose size or SHA-256 is not the expected one")
    A = ap.parse_args()
    for ds in (["sevir", "taasrad"] if A.dataset == "all" else [A.dataset]):
        raw, out = RAW[ds], RAW[ds] / "hdf_archives_raw"
        files = [(raw / p.rsplit("/", 1)[-1], SOURCE[ds] + p, n, h) for p, n, h in FILES[ds]]
        if A.urls:
            print(*(url for _, url, _, _ in files), sep="\n"); continue
        print(f"{ds}: {len(files)} files, {size_text(sum(n for _, _, n, _ in files))} -> {raw}", flush=True)
        for dest, _, n, _ in files:
            if dest.is_file() and dest.stat().st_size != n and not A.force:
                sys.exit(f"{dest}: {dest.stat().st_size} bytes instead of {n}. If another program is still downloading this file, let it"
                         " finish. Otherwise remove the file and run the script again (--force keeps it as it is).")
        todo = [(dest, n) for dest, _, n, _ in files if not dest.is_file()]
        missing = sum(n - on_disk(dest, n) for dest, n in todo)
        extra = max([n for _, n in todo if n >= LARGE], default=0)          # a second copy while the parts of a file are joined
        text = f"  to download: {size_text(missing)}"
        if ds == "taasrad":                                                 # then the parts are gone and the archive is unpacked
            unpacked = max(UNPACKED - sum(f.stat().st_size for f in (out / "hdf_archives").glob("*.hdf5")), 0)
            extra = max(extra, unpacked); text += f", to unpack: {size_text(unpacked)}"
        room = missing + extra
        there = raw
        while not there.exists(): there = there.parent
        free = shutil.disk_usage(there).free
        print(text + f"; free space in {there}: {size_text(free)}", flush=True)
        if A.dry_run:
            for dest, _, n, _ in files:
                k = on_disk(dest, n)
                print(f"  {'complete' if dest.is_file() else size_text(k) + ' there' if k else 'missing':16s} {size_text(n):>9s}  {dest.name}")
            continue
        if room > free: sys.exit(f"Not enough free space in {there} ({size_text(room)} needed). Set RAINCATCHER_DATA to a data folder"
                                 " on a larger drive (docs/DATA.md).")
        raw.mkdir(parents=True, exist_ok=True)
        for dest, url, n, h in files:
            fresh = not dest.is_file()
            if fresh:
                now = remote_size(url)
                if now is not None and now != n:
                    msg = f"{url}: the archive offers {now} bytes, the copy used for the paper has {n}."
                    if not A.force: sys.exit(msg + " Nothing was downloaded; --force takes the file as it is now.")
                    if on_disk(dest, n): sys.exit(msg + f" Remove the parts of the earlier download ({dest.name}.part*) first.")
                    print("  warning: " + msg, flush=True); n = now
                k = on_disk(dest, n); t0 = time.time()
                print(f"  downloading  {size_text(n):>9s}  {dest.name}" + (f"  (continuing after {size_text(k)})" if k else ""), flush=True)
                try: download(url, dest, n)
                except Failed as e: sys.exit(str(e))
            if not (fresh or A.check):
                print(f"  {'complete':12s} {size_text(n):>9s}  {dest.name}", flush=True); continue
            digest = sha256(dest)
            if digest == h:
                print(f"  {'downloaded' if fresh else 'complete':12s} {size_text(n):>9s}  {dest.name}  SHA-256 ok"
                      + (f"  ({time.time() - t0:.0f} s)" if fresh else ""), flush=True); continue
            msg = f"{dest}: SHA-256 {digest} is not that of the copy used for the paper ({h})."
            if not A.force:
                os.replace(dest, dest.with_name(dest.name + ".bad"))
                sys.exit(msg + f" The file was renamed to {dest.name}.bad: remove it and run the script again."
                               " If the archive has changed, --force keeps the new file.")
            print("  warning: " + msg, flush=True)
        if ds == "taasrad": unpack(raw / "hdf_archives.zip", out)
        print(f"{ds} is complete. Next: {NEXT[ds]}", flush=True)


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: sys.exit("\nInterrupted. Run the script again to continue.")
