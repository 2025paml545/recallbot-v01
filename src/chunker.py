"""Own token-based chunker with overlap; keeps document metadata on every chunk."""
import pathlib
from common import ROOT, get_encoder

KB_DIR = ROOT / "data" / "kb"
OVERLAP_FRAC = 0.15

def parse_doc(path):
    """Split a KB file into its metadata header and body."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    _, meta_block, body = text.split("---", 2)
    meta = {}
    for line in meta_block.strip().splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta, body.strip()

def load_kb():
    return [parse_doc(p) for p in sorted(KB_DIR.glob("*.md"))]

def chunk_doc(meta, body, size, overlap):
    """Slide a window of `size` tokens with `overlap` tokens of overlap over one document."""
    enc = get_encoder()
    toks, heads = [], []                      # heads = (token position, heading text)
    for line in body.splitlines():
        if line.startswith("#"):
            heads.append((len(toks), line.lstrip("#").strip()))
        toks.extend(enc.encode(line + "\n"))
    step = size - overlap
    chunks, start, i = [], 0, 0
    while True:
        piece = toks[start:start + size]
        secs = [h for p, h in heads if p <= start]
        section = secs[-1] if secs else meta["title"]
        text = enc.decode(piece).strip()
        chunks.append({
            "chunk_id": f"{meta['doc_id']}-s{size}-c{i:02d}",
            "doc_id": meta["doc_id"], "title": meta["title"], "section": section,
            "version": meta["version"], "valid_from": meta["valid_from"],
            "valid_to": meta["valid_to"], "status": meta["status"],
            "chunk_size": size, "overlap": overlap, "n_tokens": len(piece),
            "text": text,
            # text used for embedding and BM25: title + version + section give context
            "search_text": f"{meta['title']} ({meta['version']}) | {section}\n{text}",
        })
        if start + size >= len(toks):
            break
        start += step
        i += 1
    return chunks

def chunk_kb(docs, size):
    overlap = round(size * OVERLAP_FRAC)
    out = []
    for meta, body in docs:
        out.extend(chunk_doc(meta, body, size, overlap))
    return out
