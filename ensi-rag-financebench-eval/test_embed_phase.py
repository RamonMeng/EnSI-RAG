"""Minimal reproduction of the embedding phase that failed on job 2728511."""
import torch

try:
    from torch._native import registry as tnr
    tnr.deregister_op_overrides(disable_dsl_names=["triton", "cutedsl"])
    print("native triton/cutedsl ops deregistered")
except Exception as exc:
    print("deregister failed:", exc)

print("cuda available:", torch.cuda.is_available())

from sentence_transformers import SentenceTransformer

m = SentenceTransformer(
    "/work/hdd/bebu/jparekh/models/Octen-Embedding-8B", trust_remote_code=True
)
embs = m.encode(
    ["The FY2018 capital expenditure was $1,577 million.",
     "Revenue increased due to volume growth.",
     "Cash flow from operations totaled $6.4 billion."],
    batch_size=3,
    normalize_embeddings=True,
)
print("EMBED OK", embs.shape)
