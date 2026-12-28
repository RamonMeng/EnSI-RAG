#!/usr/bin/env python3
"""Verify a frozen E5 bundle and publish it directly as a GitHub Release asset.

Standard library only. No experiment processes or Git working trees are
modified. Code inside the ZIP is never executed.
"""
from __future__ import annotations
import argparse, base64, getpass, gzip, hashlib, http.client, json, math, os, re
from pathlib import Path
import shutil, subprocess, sys, urllib.parse, zipfile

REPO = "RamonMeng/EnSI-RAG"
TAG = "e5-top60-shared-v1"
ASSET = "E5_TOP60_SHARED_DATA.zip"
PREFIX = "E5_TOP60_candidates/"
MARKER = "E5_TOP60_CANDIDATES_V1"
DEFAULT_BUNDLE = Path("/shared/data3/xuanyum2/litsearch/E5_TOP60_SHARED/results") / ASSET
FILES = {"manifest.json", "hotpotqa.jsonl.gz", "2wiki.jsonl.gz", "musique.jsonl.gz",
         "passages.jsonl.gz", "consume.py", "README_SHARED.md"}
CHUNK = 4 * 1024 * 1024
REPO_FOLDER = "e5-top60-shared"
PUBLISH_FILES = ("README.md", "expected_manifest.json", "consume.py", "upload_from_server.py", "tests/test_upload.py")

def require(ok, message):
    if not ok: raise ValueError(message)

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")

def fingerprint(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""): h.update(b)
    return h.hexdigest()

def json_lines(z, name):
    with z.open(PREFIX + name) as raw, gzip.GzipFile(fileobj=raw) as f:
        for n, line in enumerate(f, 1):
            require(line.strip(), f"Blank line: {name}:{n}")
            yield json.loads(line)

def verify_bundle(path, expected):
    path = Path(path)
    require(path.is_file(), f"Missing bundle: {path}")
    before = fingerprint(path)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(FILES) and set(names) == {PREFIX + n for n in FILES},
                "ZIP must contain exactly the seven expected files, without duplicates")
        m = json.loads(z.read(PREFIX + "manifest.json"))
        require(m == expected, "Bundle manifest differs from this frozen release")
        require(m.get("complete") is True and m.get("k") == 60, "Expected a complete top-60 bundle")
        require(set(m["datasets"]) == {"hotpotqa", "2wiki", "musique"}, "Wrong dataset set")
        require(set(m["files"]) == FILES - {"manifest.json"}, "Wrong file manifest")
        for name, info in m["files"].items():
            zi = z.getinfo(PREFIX + name)
            require(zi.file_size == info["bytes"], f"File size mismatch: {name}")
            h = hashlib.sha256()
            with z.open(zi) as f:
                for b in iter(lambda: f.read(CHUNK), b""): h.update(b)
            require(h.hexdigest() == info["sha256"], f"File checksum mismatch: {name}")
        available, last = set(), -1
        for row in json_lines(z, "passages.jsonl.gz"):
            require(set(row) == {"passage_id", "corpus_row_id", "title", "text", "sha256"}, "Unexpected passage fields")
            pid = row["corpus_row_id"]
            require(type(pid) is int and last < pid < m["corpus"]["rows"], "Passage IDs must be unique and sorted")
            require(row["passage_id"] == f"wiki18:{pid}", "Inconsistent passage ID")
            require(isinstance(row["title"], str) and row["title"].strip()
                    and isinstance(row["text"], str) and row["text"].strip(), f"Empty passage title or text: {pid}")
            payload = {k: row[k] for k in ("passage_id", "corpus_row_id", "title", "text")}
            require(hashlib.sha256(canonical(payload)).hexdigest() == row["sha256"], f"Passage checksum mismatch: {pid}")
            available.add(pid); last = pid
        require(len(available) == m["unique_passages"], "Passage count mismatch")
        referenced, totals = set(), {}
        for dataset in ("hotpotqa", "2wiki", "musique"):
            seen = set()
            for row in json_lines(z, dataset + ".jsonl.gz"):
                require(set(row) == {"dataset", "question_id", "question", "candidates"}, "Unexpected question fields; no labels allowed")
                require(row["dataset"] == dataset, "Wrong dataset in question")
                qid = row["question_id"]
                require(isinstance(qid, str) and qid.strip() and qid not in seen, "Empty or duplicate question ID")
                require(isinstance(row["question"], str) and row["question"].strip(), "Empty question")
                seen.add(qid)
                require(isinstance(row["candidates"], list) and len(row["candidates"]) == 60, f"Question {qid} does not have 60 candidates")
                ids, order = [], []
                for rank, c in enumerate(row["candidates"], 1):
                    require(set(c) == {"rank", "passage_id", "cosine_similarity"}, "Unexpected candidate fields")
                    require(type(c["rank"]) is int and c["rank"] == rank, "Invalid candidate rank")
                    match = re.fullmatch(r"wiki18:(0|[1-9][0-9]*)", c["passage_id"])
                    require(match is not None, "Invalid candidate ID")
                    pid, score = int(match[1]), c["cosine_similarity"]
                    require(type(score) in (float, int) and math.isfinite(score) and abs(score) <= 1.000000001, "Invalid cosine score")
                    require(pid in available, f"Missing referenced passage: {pid}")
                    ids.append(pid); order.append((-score, pid))
                require(len(set(ids)) == 60 and order == sorted(order), "Duplicate or unsorted candidates")
                referenced.update(ids)
            require(len(seen) == m["datasets"][dataset]["questions"], f"Question count mismatch: {dataset}")
            totals[dataset] = len(seen)
        require(referenced == available, "Unreferenced passage rows")
        require(sum(totals.values()) == m["total_questions"], "Total question count mismatch")
        require(sum(totals.values()) * 60 == m["candidate_assignments"], "Assignment count mismatch")
    digest = sha_file(path)
    require(fingerprint(path) == before, "Bundle changed during validation; wait for writing to finish")
    return {"questions": totals, "unique_passages": len(available), "candidate_assignments": m["candidate_assignments"],
            "bytes": before[2], "sha256": digest, "fingerprint": before}

class APIError(RuntimeError):
    def __init__(self, status, action):
        self.status = status
        super().__init__(f"GitHub HTTP {status} during {action}; no automatic write retry")

class GitHub:
    def __init__(self, token): self.token = token
    def headers(self):
        return {"Authorization": "Bearer " + self.token, "User-Agent": "EnSI-E5-candidate-publisher",
                "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    def request(self, method, path, data=None, missing_ok=False):
        require(path.startswith("/repos/" + REPO + "/"), "Unexpected API target")
        conn = http.client.HTTPSConnection("api.github.com", timeout=120)
        try:
            body = None if data is None else canonical(data)
            headers = self.headers()
            if body is not None: headers["Content-Type"] = "application/json"
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse(); raw = response.read()
            if response.status == 404 and missing_ok: return None
            if not 200 <= response.status < 300: raise APIError(response.status, method + " " + path)
            return json.loads(raw) if raw else None
        finally: conn.close()
    def upload(self, release_id, path):
        route = f"/repos/{REPO}/releases/{int(release_id)}/assets?" + urllib.parse.urlencode({"name": ASSET})
        conn = http.client.HTTPSConnection("uploads.github.com", timeout=300)
        try:
            headers = self.headers()
            headers.update({"Content-Type": "application/zip", "Content-Length": str(path.stat().st_size)})
            conn.putrequest("POST", route)
            for key, value in headers.items(): conn.putheader(key, value)
            conn.endheaders()
            sent, next_report = 0, 24 * 1024 * 1024
            with path.open("rb") as f:
                for block in iter(lambda: f.read(CHUNK), b""):
                    conn.send(block); sent += len(block)
                    if sent >= next_report:
                        print(f"Uploaded {sent / 1_000_000:.1f} / {path.stat().st_size / 1_000_000:.1f} MB", flush=True)
                        next_report += 24 * 1024 * 1024
            response = conn.getresponse(); raw = response.read()
            if response.status != 201: raise APIError(response.status, "asset upload")
            return json.loads(raw)
        finally: conn.close()

def publish_folder(api, source):
    """Add five allowlisted text files in a single non-force Git commit."""
    contents = {}
    for name in PUBLISH_FILES:
        path = Path(source) / name
        require(path.is_file() and not path.is_symlink(), f"Missing publisher file: {name}")
        contents[name] = path.read_text(encoding="utf-8")
    base = f"/repos/{REPO}"
    parent = api.request("GET", base + "/git/ref/heads/main")["object"]["sha"]
    commit = api.request("GET", base + "/git/commits/" + parent)
    route = base + "/contents/" + REPO_FOLDER
    folder = api.request("GET", route + "?ref=" + parent, missing_ok=True)
    if folder is not None:
        require(isinstance(folder, list), "Target path is not a folder; nothing overwritten")
        for name, text in contents.items():
            item = api.request("GET", route + "/" + name + "?ref=" + parent, missing_ok=True)
            require(item is not None and item.get("type") == "file" and item.get("encoding") == "base64",
                    f"Existing publisher folder is incomplete: {name}; nothing overwritten")
            require(base64.b64decode(item["content"]) == text.encode("utf-8"),
                    f"Existing publisher file differs: {name}; nothing overwritten")
        print("Repository folder already matches; no commit needed.", flush=True)
        return parent
    tree = api.request("POST", base + "/git/trees", {
        "base_tree": commit["tree"]["sha"],
        "tree": [{"path": REPO_FOLDER + "/" + name, "mode": "100644", "type": "blob", "content": text}
                 for name, text in contents.items()]})
    created = api.request("POST", base + "/git/commits", {
        "message": "Add frozen E5 top-60 candidate dataset tools",
        "tree": tree["sha"], "parents": [parent]})
    current = api.request("GET", base + "/git/ref/heads/main")
    require(current["object"]["sha"] == parent, "main changed during preparation; rerun without forcing")
    updated = api.request("PATCH", base + "/git/refs/heads/main", {"sha": created["sha"], "force": False})
    require(updated["object"]["sha"] == created["sha"], "GitHub did not confirm the new commit")
    print(f"Created https://github.com/{REPO}/tree/main/{REPO_FOLDER}", flush=True)
    return created["sha"]

def publish(api, path, report, target_commit="main"):
    base = f"/repos/{REPO}/releases"
    release = api.request("GET", base + "/tags/" + TAG, missing_ok=True)
    if release is None:
        # Authenticated listing also finds an interrupted draft that by-tag may omit.
        page, found = 1, []
        while True:
            batch = api.request("GET", base + f"?per_page=100&page={page}")
            found.extend(r for r in batch if r.get("tag_name") == TAG)
            if len(batch) < 100: break
            page += 1
        require(len(found) <= 1, "Multiple releases have this tag; nothing overwritten")
        release = found[0] if found else None
    if release is None:
        release = api.request("POST", base, {
            "tag_name": TAG, "target_commitish": target_commit, "name": "E5 top-60 shared candidates",
            "draft": True, "prerelease": False, "make_latest": "false",
            "body": f"<!-- {MARKER} -->\nFrozen original-question top-60 candidates for HotpotQA, "
                    "2WikiMultihopQA and MuSiQue. Includes passage text; no gold answers.\n\n"
                    f"Questions: {sum(report['questions'].values()):,}; unique passages: {report['unique_passages']:,}.\n\n"
                    f"ZIP SHA256: `{report['sha256']}`\n\n"
                    f"Usage: https://github.com/{REPO}/tree/main/e5-top60-shared\n"})
    require(release.get("tag_name") == TAG and MARKER in (release.get("body") or ""),
            "This release tag belongs to another publication; nothing overwritten")
    assets, page = [], 1
    while True:
        batch = api.request("GET", base + f"/{int(release['id'])}/assets?per_page=100&page={page}")
        assets.extend(batch)
        if len(batch) < 100: break
        page += 1
    matching = [a for a in assets if a.get("name") == ASSET]
    require(len(matching) <= 1, "Duplicate release assets; nothing overwritten")
    if matching:
        asset = matching[0]
        print("Existing asset found; checking its server-side checksum before reuse.", flush=True)
    else:
        require(fingerprint(path) == report["fingerprint"], "Bundle changed since verification")
        print(f"Uploading {report['bytes'] / 1_000_000:.1f} MB directly from this machine...", flush=True)
        asset = api.upload(release["id"], path)
    require(asset.get("state") == "uploaded" and asset.get("size") == report["bytes"],
            "Asset incomplete or size mismatch; nothing overwritten and draft not published")
    require(asset.get("digest") == "sha256:" + report["sha256"],
            "GitHub did not confirm the expected SHA256; nothing overwritten and draft not published")
    if release.get("draft"):
        release = api.request("PATCH", base + f"/{int(release['id'])}", {"draft": False, "make_latest": "false"})
    require(release.get("draft") is False, "Release did not become public")
    return f"https://github.com/{REPO}/releases/download/{TAG}/{ASSET}"

def obtain_token():
    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(key, "").strip(): return os.environ[key].strip()
    if shutil.which("gh"):
        try:
            status = subprocess.run(["gh", "auth", "status", "--hostname", "github.com"],
                                    capture_output=True, text=True, timeout=20)
            if status.returncode == 0:
                result = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"],
                                        capture_output=True, text=True, timeout=15)
                if result.returncode == 0 and result.stdout.strip(): return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    require(sys.stdin.isatty(), "No GitHub login found. Run interactively or set GH_TOKEN securely")
    token = getpass.getpass("GitHub token with Contents: read/write for RamonMeng/EnSI-RAG (hidden): ").strip()
    require(token, "Empty GitHub token")
    return token

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--expected-manifest", type=Path, default=Path(__file__).resolve().with_name("expected_manifest.json"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        expected = json.loads(args.expected_manifest.read_text(encoding="utf-8"))
        print("Verifying all bundle files, counts, nonempty passages and references...", flush=True)
        report = verify_bundle(args.bundle, expected)
        print(json.dumps({k: v for k, v in report.items() if k != "fingerprint"}, indent=2), flush=True)
        if args.check_only:
            print("CHECK PASSED. Nothing uploaded."); return 0
        api = GitHub(obtain_token())
        commit = publish_folder(api, Path(__file__).resolve().parent)
        url = publish(api, args.bundle, report, target_commit=commit)
        print("PUBLISHED AND CHECKSUM VERIFIED\n" + url)
        return 0
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, http.client.HTTPException, APIError, subprocess.SubprocessError) as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__": raise SystemExit(main())
