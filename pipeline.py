"""
Email context-coverage benchmark.

Iteratively indexes corporate emails, then for each evaluation email extracts
atomic facts from its `single_mail` body and checks how many of those facts
are derivable from the previously-indexed corpus (`full_mail` thread chunks).

Resumable: state is checkpointed after every evaluation step.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from gigachat import GigaChat

# --- config (overridable via CLI) ---
import argparse

_parser = argparse.ArgumentParser()
_parser.add_argument("--data", default=str(Path(__file__).parent / "output.json"))
_parser.add_argument("--results", default=str(Path(__file__).parent / "results" / "results_ru.jsonl"))
_parser.add_argument("--index", default=str(Path(__file__).parent / "results" / "index_state_ru.npz"))
_parser.add_argument("--meta", default=str(Path(__file__).parent / "results" / "index_meta_ru.json"))
_parser.add_argument("--lang", default="ru", choices=["ru", "en"])
_parser.add_argument("--limit", type=int, default=0, help="0 = full run")
_parser.add_argument("--eval-from", default="", help="if set, evaluate only emails whose `from` matches")
_args, _ = _parser.parse_known_args()

DATA_PATH = Path(_args.data)
RESULTS_PATH = Path(_args.results)
INDEX_STATE_PATH = Path(_args.index)
INDEX_META_PATH = Path(_args.meta)
LANG = _args.lang
EVAL_FROM = _args.eval_from

START_N = 100
STEP = 5
PILOT_LIMIT = _args.limit if _args.limit > 0 else None
TOP_K = 10
MAX_CHUNK_CHARS = 3000

# GigaChat creds (from the example notebook). For prod move to env vars.
GIGA_CREDS = os.environ.get(
    "GIGA_CREDS",
    "MGY5ZDg4YzAtYzRhNS00ZGYyLTk5Y2ItZjQ0ZTFjYTBjZGY5OmY1Nzg4MmMzLWVjMGEtNDgzYi1hMDllLTM5MzZhZjE5OTc2Ng==",
)


def make_llm() -> GigaChat:
    return GigaChat(
        credentials=GIGA_CREDS,
        model="GigaChat-Max",
        scope="GIGACHAT_API_CORP",
        base_url="https://gigachat.devices.sberbank.ru/api/v1",
        auth_url="https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
        verify_ssl_certs=False,
        profanity_check=False,
        timeout=120,
    )


def make_embedder() -> GigaChat:
    # Same client, used via .embeddings(texts, model=...)
    return make_llm()


# --- email loading & chunking ---

def _flatten_threads(data: dict) -> list[dict[str, Any]]:
    """Convert thread-centric JSON (metadata+threads) to flat email list.

    full_mail = all thread messages up to and including this one, joined by
    '---' separators — this reconstructs the thread context that split_thread()
    will chunk for indexing.
    """
    flat: list[dict[str, Any]] = []
    for thread in data.get("threads", []):
        messages = thread.get("messages", [])
        bodies_so_far: list[str] = []
        for msg in messages:
            body = msg.get("body", "")
            if not body or not body.strip():
                continue
            bodies_so_far.append(body)
            full_mail = "\n\n---\n\n".join(bodies_so_far)
            flat.append({
                "single_mail": body,
                "full_mail": full_mail,
                "date": msg.get("date", ""),
                "from": msg.get("from", {}).get("email", ""),
                "to": [a.get("email", "") for a in msg.get("to", [])],
                "cc": [a.get("email", "") for a in msg.get("cc", [])],
                "subject": msg.get("subject", ""),
                "thread_id": thread.get("thread_id", ""),
                "topic": thread.get("topic", ""),
            })
    return flat


def load_emails() -> list[dict[str, Any]]:
    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "threads" in data:
        records = _flatten_threads(data)
    else:
        records = data
    seen: set[str] = set()
    clean = []
    for d in records:
        sm = d.get("single_mail")
        fm = d.get("full_mail")
        if not (isinstance(sm, str) and isinstance(fm, str) and sm.strip() and fm.strip()):
            continue
        key = sm.strip()
        if key in seen:
            continue
        seen.add(key)
        clean.append(d)
    clean.sort(key=lambda d: d.get("date", ""))
    return clean


_JAZZ_RE = re.compile(r"jazz\.sberbank\.ru|Номер конференции|sber-\w+@jazz", re.IGNORECASE)
_OOO_RE = re.compile(r"нахожусь в отпуске|нет на месте|out of office", re.IGNORECASE)
_STRIP_NOISE_RE = re.compile(r"\|[^\n]*|\[.*?\]\(.*?\)|https?://\S+", re.DOTALL)
_SIG_RE = re.compile(
    r"\n\s*(?:С уважением|Best regards|Regards|Thanks|Thank you|Sincerely)[,\s][\s\S]*$",
    re.IGNORECASE,
)
MIN_CLEAN_WORDS = 30


def is_template_email(single_mail: str) -> bool:
    if not isinstance(single_mail, str):
        return True
    if _JAZZ_RE.search(single_mail):
        return True
    if _OOO_RE.search(single_mail):
        return True
    clean = _STRIP_NOISE_RE.sub("", single_mail)
    clean = _SIG_RE.sub("", clean).strip()
    if len(clean.split()) < MIN_CLEAN_WORDS:
        return True
    return False


_THREAD_SPLIT_RE = re.compile(r"\n\s*---\s*\n")


def split_thread(full_mail: str) -> list[str]:
    """Split a full_mail string into per-message chunks on Outlook-style `---` markers.

    Oversized chunks are split further on blank lines.
    """
    parts = [p.strip() for p in _THREAD_SPLIT_RE.split(full_mail) if p.strip()]
    if not parts:
        return []
    out: list[str] = []
    for p in parts:
        out.extend(_hard_split(p, MAX_CHUNK_CHARS))
    return out


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Split text to pieces ≤ max_chars, preferring paragraph then char boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    # pass 1: pack paragraphs
    pieces: list[str] = []
    buf = ""
    for para in text.split("\n\n"):
        if len(buf) + len(para) + 2 > max_chars and buf:
            pieces.append(buf.strip())
            buf = para
        else:
            buf = buf + "\n\n" + para if buf else para
    if buf.strip():
        pieces.append(buf.strip())
    # pass 2: any piece still too big — hard split by chars
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            final.append(piece)
        else:
            for i in range(0, len(piece), max_chars):
                final.append(piece[i : i + max_chars])
    return final


# --- embeddings & index ---

@dataclass
class IndexState:
    vectors: np.ndarray            # (n_chunks, dim)
    chunk_texts: list[str]
    chunk_email_idx: list[int]     # which email each chunk came from
    indexed_emails: list[int]      # email indices already added (in order)

    def save(self) -> None:
        np.savez_compressed(INDEX_STATE_PATH, vectors=self.vectors)
        with open(INDEX_META_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "chunk_texts": self.chunk_texts,
                "chunk_email_idx": self.chunk_email_idx,
                "indexed_emails": self.indexed_emails,
            }, f, ensure_ascii=False)

    @classmethod
    def load(cls) -> "IndexState | None":
        if not INDEX_STATE_PATH.exists() or not INDEX_META_PATH.exists():
            return None
        npz = np.load(INDEX_STATE_PATH)
        with open(INDEX_META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
        return cls(
            vectors=npz["vectors"],
            chunk_texts=meta["chunk_texts"],
            chunk_email_idx=meta["chunk_email_idx"],
            indexed_emails=meta["indexed_emails"],
        )

    @classmethod
    def empty(cls, dim: int = 0) -> "IndexState":
        return cls(
            vectors=np.zeros((0, dim), dtype=np.float32),
            chunk_texts=[],
            chunk_email_idx=[],
            indexed_emails=[],
        )


def embed_texts(client: GigaChat, texts: list[str], batch_size: int = 4) -> np.ndarray:
    """Embed texts via EmbeddingsGigaR. Returns L2-normalized vectors."""
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(5):
            try:
                resp = client.embeddings(texts=batch, model="EmbeddingsGigaR")
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"  embed retry {attempt+1}: {e}")
                time.sleep(min(30, 2 ** attempt))
        for item in resp.data:
            out.append(item.embedding)
    arr = np.array(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def add_email_to_index(client: GigaChat, state: IndexState, email_idx: int, email: dict) -> IndexState:
    chunks = split_thread(email["full_mail"])
    if not chunks:
        state.indexed_emails.append(email_idx)
        return state
    vecs = embed_texts(client, chunks)
    if state.vectors.shape[0] == 0:
        state.vectors = vecs
    else:
        state.vectors = np.vstack([state.vectors, vecs])
    state.chunk_texts.extend(chunks)
    state.chunk_email_idx.extend([email_idx] * len(chunks))
    state.indexed_emails.append(email_idx)
    return state


def retrieve(state: IndexState, query_vec: np.ndarray, k: int) -> list[int]:
    if state.vectors.shape[0] == 0:
        return []
    sims = state.vectors @ query_vec
    k = min(k, sims.shape[0])
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return top.tolist()


# --- LLM: fact extraction & coverage check ---

FACT_EXTRACTION_PROMPT_RU = """Выдели ключевые смысловые части из письма.

Каждая часть должна:
- быть ТОЧНОЙ подстрокой письма — дословно, без каких-либо изменений
- содержать конкретику: решение, факт, число, дату, имя, задачу, статус
- быть самодостаточной вне контекста письма
- длиной не менее 20 символов

НЕ включать:
- приветствия и обращения ("Привет!", "Коллеги,", "Добрый день")
- подписи ("С уважением", "Chief Data Scientist")
- вежливые фразы без содержания ("Большая просьба", "Прошу подтвердить")
- технические заголовки треда (строки "От:", "Кому:", "Отправлено:", "Тема:")
- любое содержимое процитированных предыдущих писем (всё что после "---" или "**От:**")

Если в письме нет ни одной конкретной части — верни [].

Формат: JSON-массив строк. Только JSON, никаких пояснений.

Пример хорошего ответа для письма "Запустили пилот в 3 банках. Результаты: CR +12%, NPS 74.":
["Запустили пилот в 3 банках", "CR +12%", "NPS 74"]

Письмо:
\"\"\"
{body}
\"\"\"
"""


COVERAGE_PROMPT_RU = """Тебе дан ФРАГМЕНТ из нового письма и ЧАНКИ из предыдущей корпоративной переписки.

Определи: содержится ли в чанках та же информация, что и во фрагменте? Формулировки могут отличаться — важен смысл.

YES — если в чанках упоминаются те же люди/события/числа/даты/решения/задачи что и во фрагменте.
NO — если в чанках этой информации нет, или тема другая.

Ответь СТРОГО одним словом: YES или NO.

ФРАГМЕНТ: {fact}

ЧАНКИ:
{chunks}
"""


FACT_EXTRACTION_PROMPT_EN = """Extract the key informational parts from this email.

Each part must:
- be an EXACT substring of the email — verbatim, no changes whatsoever
- contain concrete information: decision, fact, number, date, name, task, status
- be self-contained outside the email context
- be at least 20 characters long

DO NOT include:
- greetings and salutations ("Hi!", "Team,", "Hello")
- signatures ("Best regards", "Chief Data Scientist")
- polite phrases without content ("Please confirm", "Looking forward")
- thread header lines ("From:", "To:", "Sent:", "Subject:")
- any content from quoted prior emails (everything after "---" or "**From:**")

If the email contains no concrete parts — return [].

Format: JSON array of strings. JSON only, no explanations.

Example for email "We launched a pilot in 3 banks. Results: CR +12%, NPS 74.":
["We launched a pilot in 3 banks", "CR +12%", "NPS 74"]

Email:
\"\"\"
{body}
\"\"\"
"""


COVERAGE_PROMPT_EN = """You are given a FRAGMENT from a new email and CHUNKS from prior corporate correspondence.

Determine: do the chunks contain the same information as the fragment? Wording may differ — meaning matters.

YES — if the chunks mention the same people/events/numbers/dates/decisions/tasks as the fragment.
NO — if the chunks do not contain this information, or the topic is different.

Answer STRICTLY with one word: YES or NO.

FRAGMENT: {fact}

CHUNKS:
{chunks}
"""


FACT_EXTRACTION_PROMPT = FACT_EXTRACTION_PROMPT_EN if LANG == "en" else FACT_EXTRACTION_PROMPT_RU
COVERAGE_PROMPT = COVERAGE_PROMPT_EN if LANG == "en" else COVERAGE_PROMPT_RU


def _llm_chat(client: GigaChat, prompt: str, temperature: float = 0.0) -> str:
    query = {
        "messages": [{"role": "user", "content": prompt}],
        "temprature": temperature,
        "top_p": 1,
    }
    for attempt in range(5):
        try:
            resp = client.chat(query)
            return resp.choices[0].message.content
        except Exception as e:
            if attempt == 4:
                raise
            print(f"  llm retry {attempt+1}: {e}")
            time.sleep(min(30, 2 ** attempt))


_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_NORM_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _NORM_WS_RE.sub(" ", text).strip().lower()


MIN_FRAGMENT_LEN = 20


def extract_facts(client: GigaChat, single_mail: str) -> list[str]:
    raw = _llm_chat(client, FACT_EXTRACTION_PROMPT.format(body=single_mail))
    m = _JSON_ARRAY_RE.search(raw)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    email_norm = _norm(single_mail)
    fragments = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        fragment = item.strip()
        if len(fragment) < MIN_FRAGMENT_LEN:
            continue
        if _norm(fragment) not in email_norm:
            print(f"  [not in email] '{fragment[:80]}'")
            continue
        key = _norm(fragment)
        if key in seen:
            continue
        seen.add(key)
        fragments.append(fragment)
    return fragments


def check_fact_coverage(client: GigaChat, fact: str, chunks: list[str]) -> bool:
    chunks_block = "\n\n---\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(chunks))
    raw = _llm_chat(client, COVERAGE_PROMPT.format(fact=fact, chunks=chunks_block))
    return raw.strip().upper().startswith("YES")


# --- main loop ---

def load_done_indices() -> set[int]:
    done = set()
    if not RESULTS_PATH.exists():
        return done
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(rec["email_idx"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def append_result(rec: dict) -> None:
    with open(RESULTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    print("loading emails...")
    emails = load_emails()
    print(f"  {len(emails)} valid emails")

    limit = PILOT_LIMIT if PILOT_LIMIT else len(emails)
    if EVAL_FROM:
        kay_positions = [i for i in range(START_N, limit) if emails[i].get("from") == EVAL_FROM]
        eval_indices = kay_positions[::STEP]
        print(f"  eval-from filter: {EVAL_FROM}, candidates: {len(kay_positions)}, after step: {len(eval_indices)}")
    else:
        eval_indices = list(range(START_N, limit, STEP))
    done = load_done_indices()
    print(f"  eval points: {len(eval_indices)}, already done: {len(done)}")

    client = make_llm()

    state = IndexState.load()
    if state is None:
        state = IndexState.empty()

    # bring index up to the first needed email
    next_to_index = (max(state.indexed_emails) + 1) if state.indexed_emails else 0
    target = eval_indices[0] if not done else (max(i for i in eval_indices if i in done) + STEP)
    # we need index to contain emails [0 .. eval_idx - 1] before evaluating eval_idx
    print(f"  current index covers {len(state.indexed_emails)} emails; next to add: {next_to_index}")
    while next_to_index < target and next_to_index < limit:
        add_email_to_index(client, state, next_to_index, emails[next_to_index])
        next_to_index += 1
        if next_to_index % 10 == 0:
            print(f"  indexed {next_to_index}/{target}", flush=True)
            state.save()
    state.save()

    for eval_idx in eval_indices:
        if eval_idx in done:
            continue
        # ensure index contains [0 .. eval_idx - 1]
        while next_to_index < eval_idx:
            add_email_to_index(client, state, next_to_index, emails[next_to_index])
            next_to_index += 1

        t0 = time.time()
        email = emails[eval_idx]
        single = email["single_mail"]

        if is_template_email(single):
            rec = {
                "email_idx": eval_idx,
                "index_size": len(state.indexed_emails),
                "n_facts": 0,
                "n_covered": 0,
                "coverage": None,
                "facts": [],
                "skipped": "template",
                "elapsed_s": time.time() - t0,
            }
            append_result(rec)
            print(f"[{eval_idx}] skipped: template")
            add_email_to_index(client, state, eval_idx, email)
            next_to_index = eval_idx + 1
            state.save()
            continue

        try:
            facts = extract_facts(client, single)
        except Exception as e:
            print(f"[{eval_idx}] fact extraction failed: {e}")
            continue

        if not facts:
            rec = {
                "email_idx": eval_idx,
                "index_size": len(state.indexed_emails),
                "n_facts": 0,
                "n_covered": 0,
                "coverage": None,
                "facts": [],
                "elapsed_s": time.time() - t0,
            }
            append_result(rec)
            print(f"[{eval_idx}] no facts ({rec['elapsed_s']:.1f}s)")
            continue

        # one query vector per email (use single_mail)
        try:
            qvec = embed_texts(client, [single[:MAX_CHUNK_CHARS]])[0]
        except Exception as e:
            print(f"[{eval_idx}] query embedding failed: {e}")
            continue

        top_chunk_ids = retrieve(state, qvec, TOP_K)
        top_chunks = [state.chunk_texts[i] for i in top_chunk_ids]

        results = []
        for fact in facts:
            try:
                covered = check_fact_coverage(client, fact, top_chunks)
            except Exception as e:
                print(f"[{eval_idx}] coverage check failed for fact: {e}")
                covered = False
            results.append({"fact": fact, "covered": covered})

        n_covered = sum(1 for r in results if r["covered"])
        rec = {
            "email_idx": eval_idx,
            "index_size": len(state.indexed_emails),
            "n_facts": len(facts),
            "n_covered": n_covered,
            "coverage": n_covered / len(facts),
            "facts": results,
            "elapsed_s": time.time() - t0,
        }
        append_result(rec)
        print(f"[{eval_idx}] facts={len(facts)} covered={n_covered} cov={rec['coverage']:.2f} ({rec['elapsed_s']:.1f}s)")

        # add this email to index after evaluation, save state
        add_email_to_index(client, state, eval_idx, email)
        next_to_index = eval_idx + 1
        state.save()


def _saturating(x, a, b, c):
    return a * (1 - np.exp(-b * x)) + c


def plot_coverage() -> None:
    if not RESULTS_PATH.exists():
        print("no results to plot")
        return

    rows = []
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["email_idx"])

    cum_x, cum_y = [], []
    cum_cov, cum_tot = 0, 0
    for r in rows:
        if r["n_facts"] > 0:
            cum_cov += r["n_covered"]
            cum_tot += r["n_facts"]
            cum_x.append(r["index_size"])
            cum_y.append(cum_cov / cum_tot)

    if not cum_x:
        print("no facts in results, nothing to plot")
        return

    xs = np.array(cum_x, dtype=float)
    ys = np.array(cum_y, dtype=float)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(xs, ys, color="steelblue", linewidth=2,
            label="График изменения среднего покрытия информации из почты")

    try:
        popt, _ = curve_fit(
            _saturating, xs, ys,
            p0=[0.7, 0.001, ys[0]],
            bounds=([0, 1e-6, 0], [1, 1, 1]),
            maxfev=10000,
        )
        a, b, c = popt
        x_smooth = np.linspace(xs.min(), xs.max(), 400)
        ax.plot(x_smooth, _saturating(x_smooth, *popt), color="crimson",
                linewidth=2, linestyle=":",
                label=f"Аппроксимация: a(1−e⁻ᵇˣ)+c, a={a:.2f}, b={b:.4f}, c={c:.2f}")
        asymptote = a + c
        ax.axhline(asymptote, color="black", linestyle="--", linewidth=1.2,
                   label=f"Асимптота ≈ {asymptote:.2f}")
    except Exception as e:
        print(f"curve fit failed: {e}")

    ax.set_xlabel("Письма")
    ax.set_ylabel("Среднее покрытие")
    ax.set_ylim(0, 1)
    ax.set_title("Fact-level coverage")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    plot_path = RESULTS_PATH.with_suffix(".png")
    fig.savefig(plot_path, dpi=130)
    print(f"saved {plot_path}")


if __name__ == "__main__":
    main()
    plot_coverage()
