from typing import Dict, List, Any
import uuid
from datetime import datetime

class MemoryStore:
    def __init__(self):
        self.conversations: Dict[str, Dict[str, Any]] = {}

    def new(self, question: str, context: List[Dict], answer: str) -> str:
        cid = str(uuid.uuid4())
        self.conversations[cid] = {
            "id": cid,
            "question": question,
            "context": context,
            "answer": answer,
            "feedback": None,
            "created_at": datetime.utcnow().isoformat() + "Z"
        }
        return cid

    def set_feedback(self, cid: str, fb: int) -> bool:
        if cid not in self.conversations: return False
        self.conversations[cid]["feedback"] = int(fb)
        return True

STORE = MemoryStore()