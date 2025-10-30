import os
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv

from rag.retriever import Retriever
from core.store import STORE
from core.llm import answer

load_dotenv()

app = Flask(__name__)
RETRIEVER = Retriever("rag/index.pkl")

# --- Health ---
@app.get("/health")
def health():
    return jsonify(ok=True)

# --- Who am I? (diagnostics: shows whether Groq is active) ---
@app.get("/whoami")
def whoami():
    using_groq = bool(os.getenv("GROQ_API_KEY"))
    return jsonify(
        provider="groq" if using_groq else "local-fallback",
        model=os.getenv("GROQ_MODEL") if using_groq else None
    )

# --- Ask question ---
@app.post("/question")
def question():
    body = request.get_json(force=True, silent=False) or {}
    q = (body.get("question") or "").strip()
    if not q:
        return jsonify(error="`question` is required"), 400

    hits = RETRIEVER.topk(q, k=5)
    ctx = [{"title": d["title"], "text": d["text"], "score": s} for s, d in hits]
    ans = answer(q, ctx)
    cid = STORE.new(q, ctx, ans)
    return jsonify(conversation_id=cid, answer=ans, context=ctx)

# --- Feedback ---
@app.post("/feedback")
def feedback():
    body = request.get_json(force=True, silent=False) or {}
    cid = (body.get("conversation_id") or "").strip()
    fb  = body.get("feedback")
    if not cid or fb is None:
        return jsonify(error="`conversation_id` and `feedback` are required"), 400
    ok = STORE.set_feedback(cid, int(fb))
    if not ok:
        return jsonify(error="conversation_id not found"), 404
    return jsonify(ok=True)

# --- Serve UI ---
@app.get("/")
def index():
    # Serve ui.html from project root
    return send_from_directory(".", "ui.html")

# (optional) if you later add /static assets (css/js/images)
@app.get("/static/<path:path>")
def static_proxy(path):
    return send_from_directory(os.path.join(".", "static"), path)

if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
