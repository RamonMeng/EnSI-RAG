#!/usr/bin/env python3
"""Portable standard-library reader for frozen E5 candidate pools."""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, re, sqlite3, tempfile
from pathlib import Path

FORMAT = "search-r1-e5-top60-v1"
DATASETS = ("hotpotqa", "2wiki", "musique")

def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")

def require(ok, message):
    if not ok: raise ValueError(message)

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(4*1024*1024), b""): h.update(data)
    return h.hexdigest()

def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for n, text in enumerate(f, 1):
            require(bool(text.strip()), f"Blank record in {Path(path).name}:{n}")
            yield json.loads(text)

def manifest(root, allow_incomplete=False):
    m = json.loads((Path(root)/"manifest.json").read_text(encoding="utf-8"))
    require(m.get("format") == FORMAT, "Unknown bundle format")
    require(allow_incomplete or m.get("complete") is True, "Bundle is not complete")
    require(type(m.get("k")) is int and m["k"] > 0, "Invalid candidate count")
    require(isinstance(m.get("datasets"), dict) and bool(m["datasets"]), "Missing datasets")
    require(set(m["datasets"]) <= set(DATASETS), "Unknown dataset")
    expected = {"passages.jsonl.gz", "consume.py", "README_SHARED.md"}
    expected.update(f"{d}.jsonl.gz" for d in m["datasets"])
    require(set(m.get("files", {})) == expected, "Unexpected or missing bundle file entry")
    for name, info in m["files"].items():
        require(Path(name).name == name, "Unsafe filename")
        require(isinstance(info, dict) and type(info.get("bytes")) is int and info["bytes"] >= 0
                and re.fullmatch(r"[a-f0-9]{64}", info.get("sha256", "")), f"Invalid digest: {name}")
    return m

def validate_passage(row):
    require(set(row) == {"passage_id", "corpus_row_id", "title", "text", "sha256"}, "Unexpected passage fields")
    pid = row["corpus_row_id"]
    require(type(pid) is int and pid >= 0 and row["passage_id"] == f"wiki18:{pid}", "Invalid passage ID")
    require(isinstance(row["title"], str) and row["title"] and isinstance(row["text"], str), "Malformed passage")
    payload = {k: row[k] for k in ("passage_id", "corpus_row_id", "title", "text")}
    require(hashlib.sha256(canonical(payload)).hexdigest() == row["sha256"], f"Passage digest mismatch: {pid}")
    return pid

def validate_query(row, dataset, k):
    require(set(row) == {"dataset", "question_id", "question", "candidates"}, "Unexpected question fields; no labels allowed")
    require(row["dataset"] == dataset and isinstance(row["question_id"], str) and row["question_id"].strip()
            and isinstance(row["question"], str) and row["question"].strip(), "Malformed question")
    require(isinstance(row["candidates"], list) and len(row["candidates"]) == k, f"Expected exactly {k} candidates")
    ids, order = [], []
    for rank, c in enumerate(row["candidates"], 1):
        require(set(c) == {"rank", "passage_id", "cosine_similarity"}, "Unexpected candidate fields")
        require(type(c["rank"]) is int and c["rank"] == rank, "Nonconsecutive ranks")
        match = re.fullmatch(r"wiki18:(0|[1-9][0-9]*)", c["passage_id"])
        require(match is not None, "Malformed candidate ID")
        pid, score = int(match[1]), c["cosine_similarity"]
        require(type(score) in (int, float) and math.isfinite(score) and abs(score) <= 1.000000001, "Invalid cosine score")
        ids.append(pid); order.append((-score, pid))
    require(len(set(ids)) == k, "Repeated passage in query")
    require(order == sorted(order), "Ranking must be cosine descending, row ID ascending")
    return ids

def verify_bundle(root, *, allow_incomplete=False):
    """Verify file/content hashes, question IDs, ranks, counts, and text references."""
    root = Path(root); m = manifest(root, allow_incomplete)
    for name, info in m["files"].items():
        p = root/name
        require(p.is_file() and not p.is_symlink(), f"Missing or symlinked file: {name}")
        require(p.stat().st_size == info["bytes"] and sha_file(p) == info["sha256"], f"File checksum mismatch: {name}")
    available, last = set(), -1
    for row in lines(root/"passages.jsonl.gz"):
        pid = validate_passage(row)
        require(pid > last and pid < m["corpus"]["rows"], "Passage IDs must be unique, sorted, and within corpus")
        available.add(pid); last = pid
    require(len(available) == m["unique_passages"], "Passage count mismatch")
    referenced, totals = set(), {}
    for dataset, info in m["datasets"].items():
        seen = set()
        for row in lines(root/f"{dataset}.jsonl.gz"):
            pids = validate_query(row, dataset, m["k"])
            require(row["question_id"] not in seen, "Duplicate question ID")
            seen.add(row["question_id"])
            require(all(pid in available for pid in pids), "Candidate points to a missing passage")
            referenced.update(pids)
        require(len(seen) == info["questions"], f"Question count mismatch: {dataset}")
        totals[dataset] = len(seen)
    require(referenced == available, "Unreferenced or missing passage rows")
    require(sum(totals.values()) == m["total_questions"], "Total question count mismatch")
    require(sum(totals.values())*m["k"] == m["candidate_assignments"], "Candidate assignment count mismatch")
    return {"questions": totals, "k": m["k"], "unique_passages": len(available), "candidate_assignments": m["candidate_assignments"]}

class Bundle:
    """Temporary disk-backed text join; no retrieval or ranking is performed."""
    def __init__(self, root, *, verify=True, temp_dir=None):
        self.root = Path(root); self.manifest = manifest(self.root)
        if verify: verify_bundle(self.root)
        self.temp = tempfile.TemporaryDirectory(prefix="e5-candidates-", dir=temp_dir)
        self.db = sqlite3.connect(str(Path(self.temp.name)/"passages.sqlite3"))
        self.db.execute("CREATE TABLE passages (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        batch = []
        try:
            for row in lines(self.root/"passages.jsonl.gz"):
                validate_passage(row)
                batch.append((row["passage_id"], json.dumps(row, ensure_ascii=False)))
                if len(batch) >= 2000:
                    self.db.executemany("INSERT INTO passages VALUES (?,?)", batch); batch.clear()
            if batch: self.db.executemany("INSERT INTO passages VALUES (?,?)", batch)
            self.db.commit()
        except BaseException:
            self.close(); raise
    def close(self):
        self.db.close(); self.temp.cleanup()
    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
    def resolve(self, row):
        result, full = dict(row), []
        for c in row["candidates"]:
            item = self.db.execute("SELECT payload FROM passages WHERE id=?", (c["passage_id"],)).fetchone()
            require(item is not None, f"Missing passage {c['passage_id']}")
            p = json.loads(item[0])
            full.append({**c, "corpus_row_id": p["corpus_row_id"], "title": p["title"], "text": p["text"], "text_sha256": p["sha256"]})
        result["candidates"] = full
        return result
    def iter_queries(self, dataset=None):
        for row in iter_queries(self.root, dataset): yield self.resolve(row)
    def read_query(self, dataset, question_id):
        for row in iter_queries(self.root, dataset):
            if row["question_id"] == question_id: return self.resolve(row)
        raise KeyError((dataset, question_id))

def iter_queries(root, dataset=None, *, with_text=False):
    root = Path(root); m = manifest(root)
    if with_text:
        with Bundle(root) as b: yield from b.iter_queries(dataset)
        return
    names = [dataset] if dataset else [d for d in DATASETS if d in m["datasets"]]
    for name in names:
        require(name in m["datasets"], f"Dataset is absent: {name}")
        for row in lines(root/f"{name}.jsonl.gz"):
            validate_query(row, name, m["k"]); yield row

def read_query(root, dataset, question_id, *, with_text=True):
    if with_text:
        with Bundle(root) as b: return b.read_query(dataset, question_id)
    for row in iter_queries(root, dataset):
        if row["question_id"] == question_id: return row
    raise KeyError((dataset, question_id))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "show", "materialize")); p.add_argument("bundle", type=Path)
    p.add_argument("--dataset", choices=DATASETS); p.add_argument("--question-id"); p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.action == "verify": print(json.dumps(verify_bundle(a.bundle), ensure_ascii=False, indent=2))
    elif a.action == "show":
        if not a.dataset or not a.question_id: p.error("show needs --dataset and --question-id")
        print(json.dumps(read_query(a.bundle, a.dataset, a.question_id), ensure_ascii=False, indent=2))
    else:
        if not a.dataset or not a.output: p.error("materialize needs --dataset and --output FILE.jsonl.gz")
        if a.output.exists() or a.output.suffix != ".gz": p.error("Choose a new output ending in .gz")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with Bundle(a.bundle) as b, gzip.open(a.output, "wt", encoding="utf-8") as f:
            for row in b.iter_queries(a.dataset): f.write(canonical(row).decode()+"\n")
        print(a.output)

if __name__ == "__main__": main()
