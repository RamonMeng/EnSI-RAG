# Shared E5 top-60 candidates

Frozen retrieval inputs for evaluating EnSI-RAG and other methods on the same
Wikipedia candidate passages. This is a data package, not generated answers or
QA evaluation scores.

| Dataset | Split | Questions | Candidates per question |
|---|---|---:|---:|
| HotpotQA | FullWiki development | 7,405 | 60 |
| 2WikiMultiHopQA | Development | 12,576 | 60 |
| MuSiQue-Ans | Development, all 2-, 3-, and 4-hop questions | 2,417 | 60 |
| **Total** | | **22,398** | **60** |

The package contains **1,343,880 question–passage assignments** and stores
**766,310 unique passages**, including their titles and text. Passage text is
stored once and shared by reference across questions; every question still has
60 distinct candidate passage IDs.

## Download and use

The full archive is distributed as a GitHub Release asset, approximately
283 MB (270 MiB), to avoid GitHub's ordinary repository file-size limit.

- [Release page](https://github.com/RamonMeng/EnSI-RAG/releases/tag/e5-top60-shared-v1)
- [E5_TOP60_SHARED_DATA.zip](https://github.com/RamonMeng/EnSI-RAG/releases/download/e5-top60-shared-v1/E5_TOP60_SHARED_DATA.zip)

If the release is not yet available, the server upload below has not completed.
The files in this directory describe the exact intended bundle; the candidate
data are in the release asset, not embedded in this Git directory.

```bash
curl -fL --retry 3 -o E5_TOP60_SHARED_DATA.zip \
  https://github.com/RamonMeng/EnSI-RAG/releases/download/e5-top60-shared-v1/E5_TOP60_SHARED_DATA.zip
unzip E5_TOP60_SHARED_DATA.zip
python3 E5_TOP60_candidates/consume.py verify E5_TOP60_candidates
```

Archive layout:

```text
E5_TOP60_candidates/
  manifest.json
  hotpotqa.jsonl.gz
  2wiki.jsonl.gz
  musique.jsonl.gz
  passages.jsonl.gz
  consume.py
  README_SHARED.md
```

Read questions together with their 60 original passage texts, using only the
Python standard library:

```python
import sys
sys.path.insert(0, "E5_TOP60_candidates")
from consume import Bundle

with Bundle("E5_TOP60_candidates") as data:
    for item in data.iter_queries("hotpotqa"):
        question_id = item["question_id"]
        question = item["question"]
        candidates = item["candidates"]
        # Each candidate includes rank, passage_id, cosine_similarity,
        # corpus_row_id, title, text, and text_sha256.
        # Apply EnSI-RAG or a baseline within this fixed candidate pool.
```

To create a standalone file with the 60 texts attached to every question:

```bash
python3 E5_TOP60_candidates/consume.py materialize E5_TOP60_candidates \
  --dataset musique --output musique_with_60_passages.jsonl.gz
```

The reader uses a temporary disk-backed lookup for passage text. No GPU, model
server, or full Wikipedia embedding index is required to consume the package.

## Retrieval protocol

- Corpus: Search-R1's released Wiki-18, **21,015,324 passages**.
- Embeddings: Search-R1's released E5-base-v2 document vectors, reused without
  re-embedding the corpus. All 22,398 question vectors were reused from verified
  caches for this run.
- Retrieval query: the **original question only**. No reference answer,
  supporting-fact annotation, gold decomposition, or intermediate answer is
  used to select these candidates.
- Ranking: exhaustive cosine similarity over the stored vectors; descending
  cosine, with ascending zero-based corpus row ID for exact ties.
- Candidate pool: the top 60 passages are frozen for each question and shared
  by every method and every later hop. Later hops do not retrieve additional
  passages from the full corpus in this setting.
- Multiple passages from the same Wikipedia page are retained. There is no
  title-level deduplication or insertion of gold evidence.
- The package includes original question IDs, questions, ranked passage IDs,
  scores, titles, text, and provenance. It does **not** include answer labels or
  supporting-fact labels, and does not guarantee all required evidence is in
  the candidate pool.

`expected_manifest.json` preserves the original bundle manifest, including
source revisions, file sizes and SHA-256 checksums. Cached passage titles and
text retain the existing importer's whitespace normalization.

## Upload directly from the producing server

The maintainer can upload the existing complete archive directly to GitHub,
without first copying it to a laptop. Copy the small
`E5_TOP60_GITHUB_UPLOAD.zip` tool package to the producing server, then run:

```bash
unzip E5_TOP60_GITHUB_UPLOAD.zip
python3 E5_TOP60_GITHUB_UPLOAD/upload_from_server.py
```

The default input is the existing server output:

```text
/shared/data3/xuanyum2/litsearch/E5_TOP60_SHARED/results/E5_TOP60_SHARED_DATA.zip
```

The uploader first checks the archive against the frozen manifest, including
file checksums, question and passage counts, nonempty text, and passage
references. `--check-only` performs validation without uploading or requiring
GitHub credentials. Run `--help` for an alternative input path.

Authentication uses `GH_TOKEN` / `GITHUB_TOKEN`, an existing GitHub CLI login,
or a hidden token prompt. A fine-grained token needs **Contents: Read and write**
for **RamonMeng/EnSI-RAG**. Do not put a token into a command line or commit it.
The uploader first creates this `e5-top60-shared` directory on the repository's
`main` branch, using only the five allowlisted documentation/tool files. If the
same files already exist, it reuses them; different existing contents are not
overwritten. It preserves all other repository files and does not force-push.
It then creates a draft release, uploads the validated archive, and publishes
the release after GitHub confirms its checksum. It does not overwrite an
existing asset with different contents or change experiment processes/data.

## Sources

- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
- [Released E5 index](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index)
- [Matching Wiki-18 corpus](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus)
- [HotpotQA](https://hotpotqa.github.io/)
- [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop)
- [MuSiQue](https://github.com/StonyBrookNLP/musique)

The source datasets and Wikipedia text retain their respective attribution
and licensing terms. This packaging does not grant a new license to the source
text.
