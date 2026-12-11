#!/usr/bin/env python3
"""Model conformance: fetch public sample models and report what ic3d reads.

  conformance.py manifest  rebuild conformance/manifest.json (downloads everything once)
  conformance.py fetch     download the manifest's files into the cache, checking hashes
  conformance.py run       render every model with the CPU rasteriser and write the matrix
  conformance.py gpu       draw every model on the CPU and the GPU (headless) and rank how far apart they are

The models are untrusted data: they are only read, by the render tool, one per
process under a time and memory limit, so a crash or hang is a result, not a stop.
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import resource
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "conformance" / "manifest.json"
SOURCES = ROOT / "conformance" / "sources.json"
CACHE = Path(os.environ.get("IC3D_CONFORMANCE_CACHE", Path.home() / ".cache" / "ic3d-conformance"))
MAX_FILE = 200 * 1024 * 1024
KHRONOS_RAW = "https://raw.githubusercontent.com/{repo}/{commit}/"
# Variants read besides the primary one, each exercising a loader path.
EXTRA_VARIANTS = [
    "glTF-Embedded", "glTF-Draco", "glTF-Meshopt", "glTF-Meshopt-EXT", "glTF-Quantized",
    "glTF-KTX-BasisU", "glTF-WEBP", "glTF-JPG-PNG",
]


def get(url):
    req = urllib.request.Request(urllib.parse.quote(url, safe=":/?=&~%"), headers={"User-Agent": "ic3d-conformance"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read(MAX_FILE + 1)
            if len(data) > MAX_FILE:
                raise ValueError(f"{url} is over {MAX_FILE} bytes")
            return data
        except (OSError, ValueError) as e:
            if attempt == 3 or isinstance(e, ValueError):
                raise
            time.sleep(2 * (attempt + 1))
    return b""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe(path):
    p = Path(path)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe path {path}")
    return p


def khronos_entries(src, tree_file):
    """One entry per model variant, from the repository tree at the pinned commit."""
    repo, commit = src["repo"], src["commit"]
    if tree_file:
        tree = json.loads(Path(tree_file).read_text())
    else:
        tree = json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))
    index = json.loads(get(KHRONOS_RAW.format(repo=repo, commit=commit) + "Models/model-index.json"))
    blobs = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}
    entries = []
    for model in index:
        name, variants = model["name"], model["variants"]
        meta = json.loads(get(KHRONOS_RAW.format(repo=repo, commit=commit) + f"Models/{name}/metadata.json"))
        licence = ", ".join(sorted({l.get("spdx") or l.get("license", "?") for l in meta.get("legal", [])}))
        primary = "glTF-Binary" if "glTF-Binary" in variants else "glTF"
        chosen = [primary] + [v for v in EXTRA_VARIANTS if v in variants]
        if primary == "glTF-Binary" and name in src.get("also_gltf", []):
            chosen.append("glTF")
        shot = f"Models/{name}/{model['screenshot']}"
        for variant in chosen:
            prefix = f"Models/{name}/{variant}/"
            files = [p for p in blobs if p.startswith(prefix)]
            if sum(blobs[p]["size"] for p in files) > MAX_FILE:
                print(f"skip {name}/{variant}: over the size limit", file=sys.stderr)
                continue
            entries.append({
                "id": f"khronos/{name}/{variant}",
                "main": prefix + variants[variant],
                "licence": licence,
                "tags": model.get("tags", []),
                "base": KHRONOS_RAW.format(repo=repo, commit=commit),
                "files": sorted(files + [shot, f"Models/{name}/LICENSE.md"]),
                "reference": shot,
            })
    return entries


def other_entries(src):
    out = []
    for e in src["files"]:
        out.append({
            "id": e["id"], "main": e["main"], "licence": e["licence"], "tags": e.get("tags", []),
            "url": e["url"], "archive": e.get("archive"),
            "files": e.get("members", [e["main"]]),
        })
    return out


def unpack(entry, data):
    """`{path: bytes}` for an entry's files from one download."""
    kind = entry.get("archive")
    names = entry["files"]
    if kind is None:
        return {names[0]: data}
    if kind == "gz":
        return {names[0]: gzip.decompress(data)[: MAX_FILE + 1]}
    out = {}
    if kind == "zip":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in names:
                if z.getinfo(n).file_size > MAX_FILE:
                    raise ValueError(f"{n} is too large")
                out[n] = z.read(n)
    elif kind == "tar.gz":
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            for n in names:
                m = t.getmember(n)
                if not m.isfile() or m.size > MAX_FILE:
                    raise ValueError(f"{n} is not a small regular file")
                out[n] = t.extractfile(m).read()
    return out


def fetch_entry(entry, cache, hashes=None):
    """Download one entry into `cache/<id>/`, returning `{path: sha256}`."""
    dest = cache / safe(entry["id"])
    got = {}
    if "url" in entry:
        want = hashes or entry.get("sha256", {})
        if want and all((dest / safe(p)).is_file() and sha256((dest / safe(p)).read_bytes()) == h
                        for p, h in want.items()):
            return dict(want)
        files = unpack(entry, get(entry["url"]))
    else:
        files = {}
        for p in entry["files"]:
            target = dest / safe(p)
            h = (hashes or entry.get("sha256", {})).get(p)
            if h and target.is_file() and sha256(target.read_bytes()) == h:
                got[p] = h
                continue
            files[p] = get(entry["base"] + p)
    for p, data in files.items():
        h = sha256(data)
        expected = (hashes or entry.get("sha256", {})).get(p)
        if expected and expected != h:
            raise ValueError(f"{entry['id']}: {p} hash {h} is not {expected}")
        target = dest / safe(p)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        got[p] = h
    return got


def fetch_all(entries, cache, jobs):
    failed = []
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(fetch_entry, e, cache): e for e in entries}
        for f in concurrent.futures.as_completed(futures):
            e = futures[f]
            try:
                e["sha256"] = f.result()
            except Exception as err:  # noqa: BLE001 - reported, the rest go on
                failed.append(e["id"])
                print(f"fetch {e['id']}: {err}", file=sys.stderr)
    return failed


def cmd_manifest(args):
    src = json.loads(SOURCES.read_text())
    entries = khronos_entries(src["khronos"], args.tree) + other_entries(src)
    failed = fetch_all(entries, args.cache, args.jobs)
    entries = [e for e in entries if e["id"] not in failed]
    MANIFEST.write_text(json.dumps({"entries": entries}, indent=1, sort_keys=True) + "\n")
    print(f"{len(entries)} entries, {len(failed)} failed")


def load_manifest():
    return json.loads(MANIFEST.read_text())["entries"]


def selected(entries, only):
    return [e for e in entries if not only or any(o in e["id"] for o in only)]


def cmd_fetch(args):
    entries = selected(load_manifest(), args.only)
    failed = fetch_all(entries, args.cache, args.jobs)
    print(f"{len(entries) - len(failed)} fetched, {len(failed)} failed")
    return 1 if failed else 0


def limits(memory):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    return apply


def render(tool, entry, cache, out, timeout, memory):
    dest = cache / safe(entry["id"])
    main = dest / safe(entry["main"])
    png = out / (entry["id"].replace("/", "__") + ".png")
    cmd = [tool, "render", str(main), str(png)]
    if entry.get("reference"):
        cmd.append(str(dest / safe(entry["reference"])))
    start = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, preexec_fn=limits(memory))
    except subprocess.TimeoutExpired:
        return {"class": "hang", "detail": f"over {timeout}s"}
    seconds = round(time.monotonic() - start, 2)
    if p.returncode != 0:
        tail = (p.stderr.strip().splitlines() or ["no output"])[-1][:200]
        return {"class": "crash", "detail": f"exit {p.returncode}: {tail}", "seconds": seconds}
    result = json.loads(p.stdout.strip().splitlines()[-1])
    result["seconds"] = seconds
    result["picture"] = png.name if png.exists() else None
    if result.get("error"):
        result["class"] = "fails to load"
        result["detail"] = result["error"]
    elif result.get("unsupported"):
        result["class"] = "renders with differences"
    else:
        result["class"] = "renders"
    return result


def cmd_run(args):
    entries = selected(load_manifest(), args.only)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(render, args.tool, e, args.cache, out, args.timeout, args.memory << 20): e
                   for e in entries}
        for f in concurrent.futures.as_completed(futures):
            e = futures[f]
            results[e["id"]] = {**f.result(), "licence": e["licence"], "tags": e["tags"]}
    (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    rows = ["| Model | Class | Similarity | Seconds | Unsupported | Detail |", "|---|---|---|---|---|---|"]
    counts = {}
    for k in sorted(results):
        r = results[k]
        counts[r["class"]] = counts.get(r["class"], 0) + 1
        sim = r.get("similarity")
        rows.append(f"| {k} | {r['class']} | {'' if sim is None else f'{sim:.2f}'} | {r.get('seconds', '')} | "
                    f"{', '.join(r.get('unsupported', []))} | {r.get('detail', '')} |")
    summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
    (out / "matrix.md").write_text(f"# Model conformance\n\n{summary}\n\n" + "\n".join(rows) + "\n")
    sheet = [args.tool, "sheet", str(out / "sheet.png")]
    for k in sorted(results):
        r = results[k]
        if r.get("picture"):
            ref = r.get("reference_picture")
            sheet.append(f"{out / r['picture']}" + (f"={ref}" if ref else ""))
    subprocess.run(sheet, check=False)
    print(summary)
    return 1 if counts.get("crash") or counts.get("hang") else 0


def cmd_gpu(args):
    """One model at a time: the GPU is shared."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for e in selected(load_manifest(), args.only):
        main = args.cache / safe(e["id"]) / safe(e["main"])
        prefix = out / e["id"].replace("/", "__")
        try:
            p = subprocess.run([args.tool, "compare", str(main), str(prefix)], capture_output=True,
                               text=True, timeout=args.timeout, preexec_fn=limits(args.memory << 20))
        except subprocess.TimeoutExpired:
            results[e["id"]] = {"error": f"over {args.timeout}s"}
            continue
        lines = p.stdout.strip().splitlines()
        if p.returncode != 0 or not lines:
            tail = (p.stderr.strip().splitlines() or ["no output"])[-1][:200]
            results[e["id"]] = {"error": f"exit {p.returncode}: {tail}"}
            continue
        results[e["id"]] = json.loads(lines[-1])
    (out / "gpu.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    ranked = sorted(results, key=lambda k: -results[k].get("mean", 999))
    rows = ["| Model | Mean difference | Pixels changed | Detail |", "|---|---|---|---|"]
    for k in ranked:
        r = results[k]
        rows.append(f"| {k} | {r.get('mean', '')} | {r.get('changed', '')} | {r.get('error', '')} |")
    (out / "gpu.md").write_text("# GPU against CPU\n\n" + "\n".join(rows) + "\n")
    sheet = [args.tool, "sheet", str(out / "gpu-sheet.png")]
    for k in ranked:
        prefix = out / k.replace("/", "__")
        if Path(f"{prefix}-gpu.png").exists():
            sheet.append(f"{prefix}-gpu.png={prefix}-cpu.png")
    subprocess.run(sheet, check=False)
    failed = sum(1 for r in results.values() if "error" in r)
    print(f"{len(results) - failed} compared, {failed} failed")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--jobs", type=int, default=8)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--tree", help="the Khronos git tree as JSON, when the API is rate limited "
                   "(gh api 'repos/<repo>/git/trees/<commit>?recursive=1')")
    f = sub.add_parser("fetch")
    f.add_argument("only", nargs="*", help="substrings of the ids to fetch")
    r = sub.add_parser("run")
    r.add_argument("tool", help="the model_conformance example binary")
    r.add_argument("only", nargs="*", help="substrings of the ids to run")
    r.add_argument("--out", type=Path, default=CACHE / "report")
    r.add_argument("--timeout", type=int, default=120)
    r.add_argument("--memory", type=int, default=8192, help="MiB per model")
    g = sub.add_parser("gpu")
    g.add_argument("tool", help="the model_conformance example binary")
    g.add_argument("only", nargs="*", help="substrings of the ids to compare")
    g.add_argument("--out", type=Path, default=CACHE / "gpu")
    g.add_argument("--timeout", type=int, default=120)
    g.add_argument("--memory", type=int, default=8192, help="MiB per model")
    args = ap.parse_args()
    return {"manifest": cmd_manifest, "fetch": cmd_fetch, "run": cmd_run, "gpu": cmd_gpu}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
