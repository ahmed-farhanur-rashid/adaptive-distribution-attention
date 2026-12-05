"""Download the frozen checkpoint and a small, content-verified Wikipedia sample."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


MODEL = "distilbert/distilbert-base-multilingual-cased"
REV = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
DATA = "wikimedia/wikipedia"
LIMIT = 512
MANIFEST = Path("results/gate2/documents.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root, manifest):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    root.mkdir(parents=True, exist_ok=True)
    model = root / "model"
    snapshot_download(MODEL, revision=REV, token=False, local_dir=model,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt"])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    expected = json.loads(manifest.read_text()) if manifest.exists() else None
    docs, encoded, revisions = [], [], {}
    seen_text = set()
    for lang, n, offset in (("bn", 12, 500), ("en", 6, 2500)):
        chosen = []
        for page in range(20):
            query = urlencode(dict(dataset=DATA, config="20231101." + lang, split="train",
                                   offset=offset + page * 8, length=8))
            with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=60) as resp:
                revisions[lang] = resp.headers.get("X-Revision")
                rows = json.load(resp)["rows"]
            for entry in rows:
                row = entry["row"]
                if entry["truncated_cells"]:
                    continue
                content = row["text"]
                tokens = tokenizer(content, truncation=True, max_length=LIMIT)["input_ids"]
                text_hash = digest(content.encode())
                token_hash = digest(json.dumps(tokens).encode())
                if len(tokens) != LIMIT or token_hash in seen_text:
                    continue
                seen_text.add(token_hash)
                doc = dict(lang=lang, id=row["id"], url=row["url"], title=row["title"], row=entry["row_idx"],
                           text_sha256=text_hash, token_sha256=token_hash, tokens=len(tokens))
                chosen.append((doc, tokens))
                if len(chosen) == n * 2:
                    break
            if len(chosen) == n * 2:
                break
        if len(chosen) != n * 2:
            raise RuntimeError("insufficient full-length articles")
        # Deterministically split whole documents before any activation extraction or fitting.
        chosen.sort(key=lambda pair: digest(("gate2-v1:" + lang + pair[0]["id"]).encode()))
        for i, (doc, tokens) in enumerate(chosen):
            doc["split"] = "calibration" if i < n else "evaluation"
            docs.append(doc)
            encoded.append(tokens)
    record = dict(model=MODEL, revision=REV, dataset=DATA, snapshot="20231101", viewer_revisions=revisions,
                  documents=docs)
    if expected and expected != record:
        raise RuntimeError("document manifest differs from pinned selection; refusing to change the sample")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    (root / "tokens.json").write_text(json.dumps(encoded))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    args = p.parse_args()
    prepare(args.cache, args.manifest)
