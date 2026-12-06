"""Shared settings, token counting, mandatory call logging and model wrappers (RecallBot V01)."""
import os, json, time, datetime, pathlib, re
from zoneinfo import ZoneInfo

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOG_FILE = ROOT / "logs" / "calls.jsonl"

VARIANT = "V01"
CHAT_MODEL = "gemini-3.5-flash-lite"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMB_MODEL_SHORT = "all-MiniLM-L6-v2"
CONTEXT_WINDOW = 8192          # variant V01
TRIM_K = 3                     # variant V01: turns kept by the trim strategy
REPLY_RESERVE = 512            # tokens kept free for the reply
RUN_ID = os.environ.get("RUN_ID", "r00")
TZ = ZoneInfo("Asia/Kolkata")

# ---------------- tokens ----------------
_enc = None
def get_encoder():
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("cl100k_base")
    return _enc

def count_tokens(text):
    return len(get_encoder().encode(text or ""))

# ---------------- mandatory logging ----------------
def log_call(config, user, session, turn, call_type, model,
             input_tokens, output_tokens, retrieved_tokens, start):
    """Append one line to logs/calls.jsonl. `start` is time.time() taken just before the call."""
    rec = {"ts": datetime.datetime.now(TZ).isoformat(timespec="milliseconds"),
           "run_id": RUN_ID, "config": config, "user": user, "session": session,
           "turn": turn, "call_type": call_type, "model": model,
           "input_tokens": int(input_tokens), "output_tokens": int(output_tokens),
           "retrieved_tokens": int(retrieved_tokens),
           "latency_ms": int((time.time() - start) * 1000)}
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

# ---------------- embeddings ----------------
_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMB_MODEL, device="cpu")
    return _embedder

def embed(texts, config="hybrid", user="-", session="-", turn=0):
    """Embed a list of texts (mean pooling, L2-normalised) and log one 'embed' call."""
    if isinstance(texts, str):
        texts = [texts]
    model = get_embedder()
    n_in = sum(len(model.tokenizer(t, truncation=True, max_length=model.max_seq_length)["input_ids"])
               for t in texts)
    start = time.time()
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    log_call(config, user, session, turn, "embed", EMB_MODEL_SHORT, n_in, 0, 0, start)
    return vecs

# ---------------- chat LLM ----------------
_client = None
def chat(prompt, system=None, call_type="chat", config="-", user="-", session="-", turn=0,
         temperature=0.2, top_p=0.9, max_tokens=400, retrieved_tokens=0, json_mode=False):
    """One Gemini call; retries on rate limits; logs exactly one line for the successful call."""
    global _client
    from google import genai
    from google.genai import types
    if _client is None:
        _client = genai.Client()
    cfg = types.GenerateContentConfig(
        system_instruction=system, temperature=temperature, top_p=top_p,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_mode else "text/plain")
    for attempt in range(8):
        start = time.time()
        try:
            resp = _client.models.generate_content(model=CHAT_MODEL, contents=prompt, config=cfg)
            break
        except Exception as e:
            msg = str(e)
            if attempt < 7 and any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "INTERNAL")):
                wait = min(60, 5 * 2 ** attempt)
                print(f"   [retry {attempt+1}] {msg[:90]} ... waiting {wait}s")
                time.sleep(wait)
                continue
            raise
    text = (resp.text or "").strip()
    u = resp.usage_metadata
    in_tok = u.prompt_token_count if (u and u.prompt_token_count) else count_tokens((system or "") + prompt)
    out_tok = u.candidates_token_count if (u and u.candidates_token_count) else count_tokens(text)
    log_call(config, user, session, turn, call_type, CHAT_MODEL, in_tok, out_tok, retrieved_tokens, start)
    return text

def parse_json(text, default=None):
    """Parse JSON from an LLM reply, tolerating ```json fences."""
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"(\{.*\}|\[.*\])", t, flags=re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
    return default
