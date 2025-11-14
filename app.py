# app.py
from langchain_google_genai import ChatGoogleGenerativeAI
import os, re, shutil, requests, pandas as pd, streamlit as st
from dotenv import load_dotenv
from datasets import Dataset, DatasetDict
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from urllib.parse import urlparse
import json, numpy as np
from datetime import datetime, timedelta, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pathlib import Path
from email.utils import parsedate_to_datetime
import random

# ───────────────────────── Page setup ─────────────────────────
st.set_page_config(page_title="Release-Notes Chat", page_icon="💬")

# ───────────────────── Regex allowlist (gate) ─────────────────────
STANDARD_PATTERNS = [
    r"^\s*what\s+is\s+the\s+latest\s+version\s+of\b",
    r"^\s*show\b.+\brelease\s+notes\b",
    r"^\s*list\b.+\brecent\s+updates\b",
    r"^\s*give\b.+\bchangelog\b",
    r"^\s*fetch\b.+\bsecurity\s+patch\b",
    r"^\s*what'?s\s+new\s+in\b",
]

def is_standard_prompt(q: str) -> bool:
    if not q:
        return False
    ql = q.lower().strip()
    return any(re.search(p, ql) for p in STANDARD_PATTERNS)

def which_pattern(q: str) -> str | None:
    ql = (q or "").lower().strip()
    for pat in STANDARD_PATTERNS:
        if re.search(pat, ql):
            return pat
    return None

# ───────────────────── Sidebar + prompt builder ─────────────────────
def render_sidebar_help():
    st.sidebar.header("How to ask")
    st.sidebar.write(
        "This assistant only runs **Live + RAG** for *standard* prompts "
        "(version / release notes / changelog / security patch style queries).\n\n"
        "Everything else returns a safe fallback."
    )

    # Prompt Builder
    st.sidebar.subheader(" Prompt builder")
    intent = st.sidebar.selectbox(
        "Intent",
        [
            "What is the latest version of …",
            "Show release notes for …",
            "List recent updates for …",
            "Give me the changelog for …",
            "Fetch security patch details for …",
            "What’s new in …",
        ],
        key="pb_intent",
    )
    product = st.sidebar.text_input(
        "Vendor / product",
        placeholder="e.g., macOS, iOS, Windows, Chrome",
        key="pb_vendor",
    )
    time_hint = st.sidebar.selectbox(
        "Time window (optional)",
        ["", "this week", "last week", "this month", "last month", "this year", "last year"],
        key="pb_time",
    )
    extra = st.sidebar.text_input(
        "Extra keywords (optional)",
        placeholder="e.g., driver, kernel, LTS",
        key="pb_extra",
    )

    # Compose prompt from builder
    if intent.startswith("What is the latest version"):
        prompt = f"What is the latest version of {product}".strip()
    elif intent.startswith("Show release notes"):
        prompt = f"Show release notes for {product} {time_hint}".strip()
    elif intent.startswith("List recent updates"):
        prompt = f"List recent updates for {product} {time_hint}".strip()
    elif intent.startswith("Give me the changelog"):
        prompt = f"Give me the changelog for {product} {time_hint}".strip()
    elif intent.startswith("Fetch security patch"):
        prompt = f"Fetch security patch details for {product} {time_hint}".strip()
    else:
        prompt = f"What's new in {product} {time_hint}".strip()

    if extra:
        prompt = f"{prompt} ({extra})"

    st.sidebar.divider()
    st.sidebar.caption("Copy or paste this into the chat:")
    st.sidebar.code(prompt or "← Fill in the fields above", language="text")

    # NOTE: we do NOT touch chat_main_input here.
    # We only store a seed prompt under a separate key.
    def _inject_prompt():
        if prompt.strip():
            st.session_state["seed_prompt"] = prompt

    st.sidebar.button(
        "Paste to chat",
        type="primary",
        use_container_width=True,
        disabled=not bool(prompt.strip()),
        on_click=_inject_prompt,
        key="pb_paste_btn",
    )

    # Source disclosure
    st.sidebar.subheader("Sources")
    st.sidebar.markdown(
        "-  `https://releasetrain.io/api/component?q=os`\n"
        "-  `https://releasetrain.io/api/reddit?limit=100&page=1`\n"
        "- `SoftwareUpdateSurvey.csv`"
    )

    # Debug toggle (single place)
    if "DEBUG" not in st.session_state:
        st.session_state.DEBUG = False
    st.session_state.DEBUG = st.sidebar.toggle(
        "🪵 Debug mode",
        value=st.session_state.DEBUG,
        key="dbg_toggle",
    )

def dbg(msg: str):
    if st.session_state.get("DEBUG"):
        st.caption(f"🔎 {msg}")

# ───────────────────── Title & Sidebar ─────────────────────
st.title("💬 Release-Notes Chat — Live (OS/Reddit) + RAG (CSV)")
render_sidebar_help()

# ───────────────────── Env + model ─────────────────────
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if not GOOGLE_API_KEY:
    st.error("Set GOOGLE_API_KEY in your .env (GOOGLE_API_KEY=...)")
    st.stop()

_gem = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# ───────────────────── Constants / paths ─────────────────────
CSV_PATH   = "SoftwareUpdateSurvey.csv"
OS_API     = "https://releasetrain.io/api/component?q=os"
REDDIT_API = "https://releasetrain.io/api/reddit?limit=100&page=1"
MAX_OS, MAX_RED = 50, 50

EMB_MODEL  = "sentence-transformers/all-mpnet-base-v2"
DATA_DIR   = "release_notes_store"
FAISS_PATH = os.path.join(DATA_DIR, "faiss.index")
CACHE_DIR  = Path(".live_cache")
CACHE_DIR.mkdir(exist_ok=True)

# ───────────────────── Live markers ─────────────────────
if "live_marks" not in st.session_state:
    st.session_state.live_marks = set()

def mark_live(name: str):
    if name not in st.session_state.live_marks:
        st.session_state.live_marks.add(name)
        st.caption(f"✓ {name}: live")

# ───────────────────── HTTP helpers ─────────────────────
def _normalize_results(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    return []

SESS = requests.Session()
SESS.mount(
    "http://",
    HTTPAdapter(
        max_retries=Retry(
            total=2,
            backoff_factor=0.5,
            status_forcelist=(502, 503, 504),
            allowed_methods=frozenset(["GET"]),
        )
    ),
)
SESS.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=2,
            backoff_factor=0.5,
            status_forcelist=(502, 503, 504),
            allowed_methods=frozenset(["GET"]),
        )
    ),
)

def _get_json(url: str, name: str, headers: dict | None = None):
    safe = re.sub(r"[^a-z0-9]+", "_", f"{name}_{url}".lower()).strip("_")
    cache_path = CACHE_DIR / f"{safe}.json"
    try:
        base_headers = {"User-Agent": "ReleaseNotesChat/1.0"}
        if headers:
            base_headers.update(headers)
        r = SESS.get(url, timeout=8, headers=base_headers)
        if r.ok and "json" in r.headers.get("content-type", ""):
            data = r.json()
            try:
                cache_path.write_text(json.dumps(data), encoding="utf-8")
            except Exception:
                pass
            return data
        raise RuntimeError(f"HTTP {r.status_code} {r.headers.get('content-type','')}")
    except Exception as e:
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        dbg(f"{name} fetch error: {e}")
        return None

# ───────────────────── Time helpers ─────────────────────
def _as_utc(dt):
    if not dt.tzinfo:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)

def _parse_isoish(s):
    if s is None:
        return None
    if isinstance(s, (int, float)):
        try:
            x = float(s)
            x = x / 1000.0 if x > 10_000_000_000 else x
            return _as_utc(datetime.fromtimestamp(x))
        except Exception:
            return None
    if isinstance(s, str):
        ss = s.strip()
        if not ss:
            return None
        try:
            return _as_utc(datetime.fromisoformat(ss.replace("Z", "+00:00")))
        except Exception:
            pass
        try:
            dt = parsedate_to_datetime(ss)
            if dt:
                return _as_utc(dt)
        except Exception:
            pass
        for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
            try:
                return _as_utc(datetime.strptime(ss, fmt))
            except Exception:
                continue
    return None

def parse_time_window(q: str):
    rel = (q or "").lower()
    now = _as_utc(datetime.now(timezone.utc))

    if "yesterday" in rel:
        d = now.date() - timedelta(days=1)
        return (
            datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc),
            datetime.combine(d, datetime.max.time(), tzinfo=timezone.utc),
        )
    if "last week" in rel:
        monday = (now - timedelta(days=now.weekday() + 7)).date()
        sunday = monday + timedelta(days=6)
        return (
            datetime.combine(monday, datetime.min.time(), tzinfo=timezone.utc),
            datetime.combine(sunday, datetime.max.time(), tzinfo=timezone.utc),
        )
    if "this week" in rel:
        monday = (now - timedelta(days=now.weekday())).date()
        sunday = monday + timedelta(days=6)
        return (
            datetime.combine(monday, datetime.min.time(), tzinfo=timezone.utc),
            datetime.combine(sunday, datetime.max.time(), tzinfo=timezone.utc),
        )
    if "last month" in rel:
        first = (now.replace(day=1) - timedelta(days=1)).replace(day=1).date()
        last = (now.replace(day=1) - timedelta(days=1)).date()
        return (
            datetime.combine(first, datetime.min.time(), tzinfo=timezone.utc),
            datetime.combine(last, datetime.max.time(), tzinfo=timezone.utc),
        )
    if "this month" in rel:
        first = now.replace(day=1).date()
        if now.month == 12:
            end = datetime(now.year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        else:
            end = datetime(now.year, now.month + 1, 1, tzinfo=timezone.utc) - timedelta(seconds=1)
        return (
            datetime.combine(first, datetime.min.time(), tzinfo=timezone.utc),
            end,
        )
    return None

def extract_vendors(q: str):
    if not q:
        return []
    stop = {
        "the","a","an","and","or","to","for","of","on","in","at","by","with","from",
        "is","are","was","were","be","been","am","as","about","this","that","these","those",
        "any","latest","new","update","updates","driver","drivers","patch","patches",
        "version","versions","issues","issue","problem","problems","bug","bugs",
        "show","list","give","fetch","what","whats","new",
    }
    raw = re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]+", q)
    toks = [t.lower() for t in raw if len(t) >= 3 and t.lower() not in stop]
    seen, out = set(), []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

def filter_by_time_and_vendor(items, start_end, vendors):
    dbg(f"Detected vendors: {vendors}")

    def _dt(it):
        cand = (
            it.get("updatedAt")
            or it.get("createdAt")
            or it.get("date")
            or it.get("published")
            or it.get("created_utc")
        )
        dt = _parse_isoish(cand)
        if dt is None and isinstance(cand, (int, float)) and cand > 10_000_000_000:
            dt = _parse_isoish(cand / 1000.0)
        return dt

    def _hay(it):
        parts = []
        for k in ("title", "name", "versionProductName", "versionReleaseNotes", "summary", "description"):
            v = it.get(k, "")
            parts.append(str(v) if v else "")
        return " ".join(parts).casefold()

    out = []
    for it in items:
        dt = _dt(it)
        if start_end:
            s, e = start_end
            if not dt or not (s <= dt <= e):
                continue
        if vendors:
            hay = _hay(it)
            if not any(v in hay for v in vendors):
                continue
        out.append(it)
    return out

# ───────────────────── Vector store + BM25 ─────────────────────
def load_csv(path):
    if not os.path.exists(path):
        st.warning(f"CSV not found at {path}. RAG will be empty.")
        return []
    try:
        df = pd.read_csv(path)
    except Exception as e:
        st.error(f"CSV load failed: {e}")
        return []
    docs = []
    for _, row in df.iterrows():
        text = "\n".join(
            f"{c}: {row[c]}"
            for c in df.columns
            if pd.notna(row[c])
        )
        docs.append({"text": text})
    return docs

def fetch(url, max_items, mapping, name):
    raw = _get_json(url, name=name)
    if raw is None:
        return []
    data = _normalize_results(raw) or (raw if isinstance(raw, list) else [])
    docs = []
    for item in data[:max_items]:
        docs.append(
            {
                "text": "\n".join(
                    f"{k}: {item.get(v, '')}" for k, v in mapping.items()
                )
            }
        )
    return docs

@st.cache_resource(show_spinner="Loading vector store…")
def get_store():
    docs = load_csv(CSV_PATH)
    docs += fetch(
        OS_API,
        MAX_OS,
        {"OS_ID": "_id", "OS_Name": "versionProductName", "OS_ReleaseNotes": "versionReleaseNotes"},
        "os",
    )
    docs += fetch(
        REDDIT_API,
        MAX_RED,
        {"REDDIT_ID": "_id", "Subreddit": "subreddit", "Title": "title", "URL": "url"},
        "reddit",
    )
    if not docs:
        docs = [{"text": "No CSV/live content available."}]

    try:
        model = SentenceTransformer(EMB_MODEL)
        texts = [d["text"] for d in docs]
        embs = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embs = np.asarray(embs, dtype=np.float32)
        ds = DatasetDict(
            {"train": Dataset.from_dict({"text": texts, "embeddings": embs})}
        )
        shutil.rmtree(DATA_DIR, ignore_errors=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        ds.save_to_disk(DATA_DIR)
        ds["train"].add_faiss_index("embeddings")
        ds["train"].save_faiss_index("embeddings", FAISS_PATH)
        ds["train"].load_faiss_index("embeddings", FAISS_PATH)
        return model, ds, True  # FAISS_OK
    except Exception as e:
        st.warning(f"Vector store setup failed; falling back to BM25-only. ({e})")
        texts = [d["text"] for d in docs]
        ds = DatasetDict({"train": Dataset.from_dict({"text": texts})})
        return None, ds, False

embedder, datastore, FAISS_OK = get_store()

@st.cache_resource(show_spinner="Building BM25 index…")
def get_bm25():
    corpus = datastore["train"]["text"]
    tokenized = [re.findall(r"\w+", d.lower()) for d in corpus]
    return BM25Okapi(tokenized), corpus

bm25, bm25_corpus = get_bm25()

def semantic_search(query: str, k: int, use_mmr=True, lambda_mult=0.7):
    # Fallback to BM25-only if FAISS is not available
    if not FAISS_OK or embedder is None:
        tokens = re.findall(r"\w+", query.lower())
        scores = np.asarray(bm25.get_scores(tokens), dtype=np.float32)
        order = np.argsort(scores)[::-1][:k]
        corpus = datastore["train"]["text"]
        return [corpus[i] for i in order], [float(scores[i]) for i in order]

    qv = np.asarray(
        embedder.encode(query, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )
    pool = max(k * 5, 50)
    _, ex = datastore["train"].get_nearest_examples("embeddings", qv, k=pool)
    texts = ex["text"]
    vecs = np.asarray(ex["embeddings"], dtype=np.float32)

    if not use_mmr:
        cos = vecs @ qv
        order = np.argsort(-cos)[:k]
        return [texts[i] for i in order], [float(cos[i]) for i in order]

    sim_to_query = vecs @ qv
    selected, candidates = [], list(range(len(vecs)))
    while candidates and len(selected) < k:
        if not selected:
            i = int(np.argmax(sim_to_query[candidates]))
            selected.append(candidates.pop(i))
            continue
        sel_vecs = vecs[selected]
        sim_to_sel = sel_vecs @ vecs[candidates].T
        max_sim_to_sel = sim_to_sel.max(axis=0)
        mmr = lambda_mult * sim_to_query[candidates] - (1 - lambda_mult) * max_sim_to_sel
        i = int(np.argmax(mmr))
        selected.append(candidates.pop(i))
    return [texts[i] for i in selected], [float(sim_to_query[i]) for i in selected]

def hybrid_search(query: str, k: int = 10, alpha: float = 0.6):
    tokens = re.findall(r"\w+", query.lower())
    bm_scores = np.asarray(bm25.get_scores(tokens), dtype=np.float32)
    if bm_scores.size:
        bm_scores = (bm_scores - bm_scores.min()) / (np.ptp(bm_scores) + 1e-8)
    sem_texts, sem_scores = semantic_search(query, max(50, k * 5), use_mmr=False)
    sem_map = {t: s for t, s in zip(sem_texts, sem_scores)}
    all_texts = datastore["train"]["text"]
    scores = []
    for i, t in enumerate(all_texts):
        s_sem = sem_map.get(t, 0.0)
        s_bm = float(bm_scores[i]) if i < len(bm_scores) else 0.0
        scores.append(alpha * s_sem + (1 - alpha) * s_bm)
    scores = np.asarray(scores, dtype=np.float32)
    order = np.argsort(scores)[::-1][:k]
    return [all_texts[i] for i in order], [float(scores[i]) for i in order]

def retrieve(query: str, k: int = 12, use_hybrid=True, use_mmr=True, mmr_lambda=0.7, return_score=False):
    try:
        if use_hybrid:
            docs, scores = hybrid_search(query, k)
        else:
            docs, scores = semantic_search(query, k, use_mmr=use_mmr, lambda_mult=mmr_lambda)
        top_score = float(scores[0]) if scores else 0.0
    except Exception as e:
        st.warning(f"Retrieval failed; returning BM25-only. ({e})")
        tokens = re.findall(r"\w+", query.lower())
        scores = np.asarray(bm25.get_scores(tokens), dtype=np.float32)
        order = np.argsort(scores)[::-1][:k]
        docs = [bm25_corpus[i] for i in order]
        top_score = float(scores[order[0]]) if order.size else 0.0
    return (docs, top_score) if return_score else docs

# ───────────────────── LLM + rendering helpers ─────────────────────
def call_llm_text_only(user_text: str, ctx_docs: list[str], sys_text: str):
    ctx_blob = "\n\n".join(
        f"Document {i+1}:\n{d[:1200]}" for i, d in enumerate(ctx_docs)
    )
    sys = (sys_text or "").strip() or "Answer using only the provided context. If unsure, say you don’t know."
    prompt = f"SYSTEM:\n{sys}\n\nCONTEXT:\n{ctx_blob}\n\nUSER:\n{user_text}"

    try:
        resp = _gem.invoke(prompt)
        return getattr(resp, "content", str(resp))
    except Exception as e:
        # Catch quota / rate-limit issues and degrade gracefully
        dbg(f"LLM error in call_llm_text_only: {e}")
        return (
            "_LLM is temporarily unavailable (likely quota or rate limit). "
            "Here is retrieved context only, without model summarization._\n\n"
            + ctx_blob
        )
def build_grounded_answer(title, items, limit=8, emoji=None):
    label = f"{emoji} {title}" if emoji else title
    if not items:
        return f"**{label}**\n\n_No matching items._"
    lines = [f"**{label}**"]
    for it in items[:limit]:
        t = (
            it.get("title")
            or it.get("name")
            or it.get("versionProductName")
            or "Untitled"
        )
        url = it.get("url") or it.get("link") or ""
        dt = _parse_isoish(
            it.get("updatedAt")
            or it.get("createdAt")
            or it.get("date")
            or it.get("published")
            or it.get("created_utc")
        )
        ds = dt.date().isoformat() if dt else ""
        notes = (
            it.get("versionReleaseNotes")
            or it.get("summary")
            or it.get("description")
            or it.get("content")
            or ""
        )
        blurb = (notes[:220] + "…") if notes and len(notes) > 220 else notes
        line = f"- **{t}** — {blurb} _(date: {ds})_"
        if url:
            line += f" • [source]({url})"
        lines.append(line)
    return "\n\n".join(lines)

def collect_sources_from_text(text: str) -> dict[str, list[str]]:
    if not text:
        return {}
    urls = re.findall(r"https?://[^\s)\]]+", text)
    buckets, seen = {}, set()
    for u in urls:
        d = urlparse(u).netloc.lower().lstrip("www.")
        if not d or u in seen:
            continue
        seen.add(u)
        buckets.setdefault(d, []).append(u)
    return buckets

def top_sources(buckets: dict[str, list[str]], max_domains=3, max_per_domain=1):
    ranked = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    return [(d, urls[:max_per_domain]) for d, urls in ranked[:max_domains]]

def render_sources(curated, title="Sources (curated)"):
    if not curated:
        return
    st.markdown(f"### {title}")
    for domain, urls in curated:
        if urls:
            st.markdown(f"- **{domain}** — [{urls[0]}]({urls[0]})")
        else:
            st.markdown(f"- **{domain}**")

def highlight_versions(text: str):
    # Use Streamlit theme's primary button color (same as Paste-to-chat)
    color = st.get_option("theme.primaryColor") or "#F44336"

    # Regex detects version-like patterns
    pattern = re.compile(r"\b(v?\d+(?:\.\d+){0,3}(?:-[a-zA-Z0-9]+)?)\b")

    # Replace each version string with red-highlight span
    return pattern.sub(
        lambda m: (
          f"<span style='background-color:{color}33; padding:2px 4px; border-radius:4px;'>" # transparent red highlight
            f"padding:3px 6px; border-radius:4px;'>"
            f"{m.group(1)}</span>"
        ),
        text
    )
    
# ───────────────────── Chat UI ─────────────────────
if "hist" not in st.session_state:
    st.session_state.hist = []

# Render history
for role, msg in st.session_state.hist:
    st.chat_message(role).write(msg)

# Rotating, friendly placeholders
PLACEHOLDERS = [
    "Ask about the latest patch updates — I’ll fetch the notes for you.",
    "Type naturally — I can pull release notes, versions, and security patches.",
    "Wondering which version just dropped? Ask away.",
    "Search smarter — ask about any OS, patch, or changelog update.",
]
placeholder = random.choice(PLACEHOLDERS)

# Grab any seed prompt from sidebar (if user clicked "Paste to chat")
seed_prompt = st.session_state.pop("seed_prompt", None)

# Single chat input
user_q = st.chat_input(
    placeholder,
    key="chat_main_input",
)

# If user hasn't typed anything but clicked "Paste to chat", use the seed
if not user_q and seed_prompt:
    user_q = seed_prompt

if not user_q:
    st.info(
        "Ask a standard question (e.g., *What is the latest version of macOS?*).\n\n"
        "Non-standard questions return a safe fallback."
    )
    st.stop()

# Append & echo user message (you will now see 'tell me a joke' here)
st.chat_message("user").write(user_q)
st.session_state.hist.append(("user", user_q))

dbg(f"User prompt: {user_q}")

# Strict gate: if prompt is NOT in the allowed patterns
if not is_standard_prompt(user_q):
    fallback_msg = f"I don’t know: {user_q}"
    
    # show assistant reply
    st.chat_message("assistant").write(fallback_msg)
    
    # log assistant reply in history so it persists on rerun
    st.session_state.hist.append(("assistant", fallback_msg))
    
    st.stop()

# ───────────────────── LIVE fetch ─────────────────────
def fetch_live_blocks(q: str):
    os_raw = _get_json(OS_API, "os") or []
    rd_raw = _get_json(REDDIT_API, "reddit") or []
    if os_raw:
        mark_live("os")
    if rd_raw:
        mark_live("reddit")

    os_items = _normalize_results(os_raw) if isinstance(os_raw, (list, dict)) else []
    rd_items = _normalize_results(rd_raw) if isinstance(rd_raw, (list, dict)) else []

    win = parse_time_window(q)
    vendors = extract_vendors(q)

    os_f = filter_by_time_and_vendor(os_items, win, vendors)
    rd_f = filter_by_time_and_vendor(rd_items, win, vendors)

    sections = [
        build_grounded_answer("OS Updates & Vulnerabilities", os_f, limit=12),
        build_grounded_answer("Reddit Discussions & Announcements", rd_f, limit=12),
    ]
    md = "\n\n---\n\n".join(sections)
    hit_count = len(os_f) + len(rd_f)
    return md, hit_count

with st.status("Fetching live feeds…", expanded=False) as s:
    live_answer, live_hits = fetch_live_blocks(user_q)
    s.update(
        label=f"Live fetched ✓ ({', '.join(sorted(st.session_state.live_marks)) or 'no feeds'})",
        state="complete",
    )

# ───────────────────── RAG retrieval ─────────────────────
with st.status("Retrieving RAG…", expanded=False) as s:
    ctx_docs, ctx_top = retrieve(
        user_q,
        k=12,
        use_hybrid=True,
        use_mmr=True,
        mmr_lambda=0.7,
        return_score=True,
    )
    s.update(label=f"RAG retrieved ✓ ({len(ctx_docs)} docs)", state="complete")

rag_answer = call_llm_text_only(
    user_q,
    ctx_docs,
    "Answer using only the provided context. If unsure, say you don’t know.",
) if ctx_docs else ""

# ───────────────────── Hard block if nothing useful ─────────────────────
if (live_hits == 0) and (ctx_top < 0.35):
    dbg(f"Live hits: {live_hits}, ctx_top: {ctx_top}")
    st.chat_message("assistant").write(f"I don’t know the answer for: {user_q}")
    st.stop()

# ───────────────────── Merge LIVE + RAG via LLM ─────────────────────
if live_answer and rag_answer:
    try:
        merged = _gem.invoke(
            "You are merging two factual blocks (LIVE + RAG). "
            "Produce a '### Summary' section with 3–5 bullets grounded ONLY in the text below. "
            "Then produce a '### Details' section with the combined content. "
            "Do not invent facts.\n\n"
            f"=== LIVE ===\n{live_answer}\n\n=== RAG ===\n{rag_answer}\n\n=== OUTPUT ==="
        )
        combined = getattr(merged, "content", None) or f"{live_answer}\n\n---\n\n{rag_answer}"
    except Exception as e:
        dbg(f"LLM error while merging LIVE + RAG: {e}")
        combined = (
            "### Summary\n"
            "- _LLM merge is temporarily unavailable. Showing raw LIVE + RAG content._\n\n"
            "### Details\n"
            f"{live_answer}\n\n---\n\n{rag_answer}"
        )
else:
    # If only one of LIVE / RAG is available, just show that
    combined = live_answer or rag_answer or "_No matching information found._"

# ───────────────────── Render answer + sources ─────────────────────
# Collect sources BEFORE HTML highlighting
src_buckets = collect_sources_from_text(combined)
curated = top_sources(src_buckets, max_domains=3, max_per_domain=1)

# Highlight versions with background badges
combined_html = highlight_versions(combined)

def highlight_first_line_main_answer(text: str) -> str:
    """
    Highlight the main answer (version or key phrase) only in the FIRST
    bullet line inside the '### Summary' section. If no Summary exists,
    fall back to highlighting the first non-empty line in the whole text.
    """
    color = st.get_option("theme.primaryColor") or "#F44336"
    bg = f"{color}33"  # semi-transparent version of primary color

    # --- 1) Try to locate the Summary block ---
    m = re.search(r"(### Summary)(.*?)(### Details|$)", text, flags=re.S)
    if m:
        header = m.group(1)
        summary_body = m.group(2)
        tail = text[m.end(2):]  # from after Summary body to end (includes '### Details' if present)

        lines = summary_body.splitlines()

        # Find the first bullet line inside Summary (e.g., "- ...")
        first_idx = None
        for i, line in enumerate(lines):
            if line.strip().startswith("- "):
                first_idx = i
                break

        # If no bullet found in Summary, just return original text
        if first_idx is None:
            return text

        first_line = lines[first_idx]

        # --- highlight version first if present ---
        version_pattern = re.compile(r"(v?\d+(?:\.\d+){0,3}(?:-[A-Za-z0-9]+)?)")
        vm = version_pattern.search(first_line)

        if vm and vm.group(1).strip():
            span = vm.group(1)
            highlighted = (
                first_line[:vm.start(1)]
                + f"<span style='background-color:{bg}; padding:2px 4px; border-radius:4px;'>"
                + span
                + "</span>"
                + first_line[vm.end(1):]
            )
        else:
            # If no version, highlight the first phrase up to comma/period
            pm = re.search(r"^([^.,;:]+)", first_line.strip())
            if not pm:
                return text
            phrase = pm.group(1).strip()
            if not phrase:
                return text

            highlighted_phrase = (
                f"<span style='background-color:{bg}; padding:2px 4px; border-radius:4px;'>"
                f"{phrase}</span>"
            )

            # Preserve leading spaces / bullet
            prefix_len = len(first_line) - len(first_line.lstrip())
            prefix = first_line[:prefix_len]
            rest = first_line[prefix_len:]
            highlighted = prefix + rest.replace(phrase, highlighted_phrase, 1)

        lines[first_idx] = highlighted
        new_summary_body = "\n".join(lines)

        # Rebuild the whole text: header + summary + tail
        return f"{header}{new_summary_body}{tail}"

    # --- 2) Fallback: no '### Summary' found -> highlight first non-empty line globally ---
    lines = text.splitlines()
    if not lines:
        return text

    first_idx = None
    for i, line in enumerate(lines):
        if line.strip():
            first_idx = i
            break

    if first_idx is None:
        return text

    first_line = lines[first_idx]

    version_pattern = re.compile(r"(v?\d+(?:\.\d+){0,3}(?:-[A-Za-z0-9]+)?)")
    vm = version_pattern.search(first_line)

    if vm and vm.group(1).strip():
        span = vm.group(1)
        highlighted = (
            first_line[:vm.start(1)]
            + f"<span style='background-color:{bg}; padding:2px 4px; border-radius:4px;'>"
            + span
            + "</span>"
            + first_line[vm.end(1):]
        )
    else:
        pm = re.search(r"^([^.,;:]+)", first_line.strip())
        if not pm:
            return text
        phrase = pm.group(1).strip()
        if not phrase:
            return text

        highlighted_phrase = (
            f"<span style='background-color:{bg}; padding:2px 4px; border-radius:4px;'>"
            f"{phrase}</span>"
        )

        prefix_len = len(first_line) - len(first_line.lstrip())
        prefix = first_line[:prefix_len]
        rest = first_line[prefix_len:]
        highlighted = prefix + rest.replace(phrase, highlighted_phrase, 1)

    lines[first_idx] = highlighted
    return "\n".join(lines)

# Collect sources BEFORE HTML highlighting
src_buckets = collect_sources_from_text(combined)
curated = top_sources(src_buckets, max_domains=3, max_per_domain=1)

# Apply our custom Summary-first-line highlighter
final_html = highlight_first_line_main_answer(combined)

st.chat_message("assistant").markdown(
    final_html,
    unsafe_allow_html=True
)

render_sources(curated)
