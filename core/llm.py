# core/llm.py
import os, requests, sys
from typing import List, Dict

# Load .env early
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
RAG_DEBUG    = os.getenv("RAG_DEBUG", "0") == "1"

SYS_CONTEXTUAL = (
    "You are a concise, evidence-aware FITNESS COACH.\n"
    "Answer ONLY using the provided context from the knowledge base. "
    "If the context does not contain an answer, say you are not sure.\n\n"
    "Format your reply in markdown with the following sections:\n"
    "### ✅ Summary\n"
    "### 🪜 Steps\n"
    "### 🎯 Key Cues\n"
    "### ⚠️ Common Mistakes\n"
    "### 🛡️ Safety\n"
    "Keep bullets short, actionable, and specific. Avoid repetition."
)

SYS_GENERAL = (
    "You are a helpful assistant. Write clear, structured answers. "
    "If the user asks about exercise form, include: Summary, Steps, Key Cues, Common Mistakes, Safety. "
    "Be practical and concise."
)

def _format_context(passages: List[Dict], char_budget: int = 2400) -> str:
    out, used = [], 0
    for p in passages:
        block = f"- {p.get('title','Doc')}: {p.get('text','')}"
        if used + len(block) + 1 > char_budget: break
        out.append(block); used += len(block) + 1
    return "\n".join(out)

def _groq_chat(messages: List[Dict], temperature: float = 0.25, max_tokens: int = 800) -> str:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json={"model": GROQ_MODEL, "temperature": temperature, "top_p": 1.0,
              "max_tokens": max_tokens, "messages": messages},
        timeout=30
    )
    if resp.status_code != 200:
        print(f"[LLM] Groq HTTP {resp.status_code}: {resp.text[:500]}", file=sys.stderr)
        resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

# ---------- Structured local fallback (no LLM) ----------
def _split_lines(text: str) -> list:
    # Tiny helper to turn KB blob into small bullets
    parts = [t.strip() for t in text.replace("\r","").split(".") if t.strip()]
    return parts[:6]

def _local_structured(passages: List[Dict]) -> str:
    if not passages:
        return "I don't have relevant context in my fitness knowledge base for that question."

    # Merge top 1–2 docs
    primary = passages[0]["text"]
    secondary = passages[1]["text"] if len(passages) > 1 else ""

    # Naive heuristics to split into sections
    steps = []
    cues  = []
    mistakes = []
    safety = []

    for s in _split_lines(primary + " " + secondary):
        low = s.lower()
        if any(k in low for k in ["step", "then", "slowly", "raise", "lower", "keep", "drive"]):
            steps.append(s)
        elif any(k in low for k in ["brace", "neutral", "squeeze", "align", "track over", "breathe"]):
            cues.append(s)
        elif any(k in low for k in ["avoid", "don’t", "do not", "excessive", "arch", "valgus", "pain"]):
            mistakes.append(s)
        elif any(k in low for k in ["stop if", "discomfort", "pain", "medical", "safety", "progress gradually"]):
            safety.append(s)
        else:
            cues.append(s)  # default bucket

    def bullets(arr): 
        return "\n".join(f"• {x}" for x in arr[:6]) if arr else "• —"

    summary = passages[0].get("title","Exercise Form")
    return (
        f"### ✅ Summary\n"
        f"{summary} — key form cues and safety.\n\n"
        f"### 🪜 Steps\n{bullets(steps)}\n\n"
        f"### 🎯 Key Cues\n{bullets(cues)}\n\n"
        f"### ⚠️ Common Mistakes\n{bullets(mistakes)}\n\n"
        f"### 🛡️ Safety\n{bullets(safety)}"
    )

# ---------- Public API ----------
def answer(question: str, passages: List[Dict]) -> str:
    use_groq = bool(GROQ_API_KEY)

    if not passages:
        if use_groq:
            try:
                if RAG_DEBUG: print("[LLM] Using Groq (NO CONTEXT)", file=sys.stderr)
                return _groq_chat(
                    messages=[{"role":"system","content":SYS_GENERAL},
                              {"role":"user","content":f"Q: {question}\nA:"}],
                    temperature=0.6
                )
            except Exception as e:
                print(f"[LLM] Groq error (no-context): {e}", file=sys.stderr)
        if RAG_DEBUG: print("[LLM] Local fallback (NO CONTEXT)", file=sys.stderr)
        return _local_structured(passages)

    if use_groq:
        try:
            if RAG_DEBUG: print("[LLM] Using Groq (CONTEXTUAL)", file=sys.stderr)
            ctx = _format_context(passages)
            return _groq_chat(
                messages=[{"role":"system","content":SYS_CONTEXTUAL},
                          {"role":"user","content":f"Context from KB:\n{ctx}\n\nUser question:\n{question}\n\nWrite the answer in the specified sections."}],
                temperature=0.25
            )
        except Exception as e:
            print(f"[LLM] Groq error (contextual): {e}", file=sys.stderr)

    if RAG_DEBUG: print("[LLM] Local fallback (CONTEXTUAL)", file=sys.stderr)
    return _local_structured(passages)
