import sqlite3, faiss, numpy as np
from typing import Optional
from transformers import pipeline
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from rapidfuzz import fuzz

DB_PATH = "tickets.db"
INDEX_PATH = "index.faiss"
IDMAP_PATH = "idmap.npy"

app = FastAPI(title="Ticket Helper API")

# CORS so your React dev server can call this during local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load resources once at startup ----
con = sqlite3.connect(DB_PATH, check_same_thread=False)
cur = con.cursor()

index = faiss.read_index(INDEX_PATH)
idmap = np.load(IDMAP_PATH)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ---- Schemas ----
class SearchReq(BaseModel):
    subject: str
    description: str
    client_ref: str | None = None
    k: int = 5

class CaseReq(BaseModel):
    subject: str
    description: str
    client_ref: str | None = None
    related_ticket_id: int | None = None
    suggested_solution: str | None = None

class PinReq(BaseModel):
    client_ref: str
    ticket_id: int

# ---- Helpers ----
def fetch_ticket(tid:int):
    row = cur.execute("""
      SELECT id,ticket_number,client,subject,date,description,problem,cause,solution,comments,status
      FROM tickets WHERE id=?""",(tid,)).fetchone()
    if not row: return None
    keys = ["id","ticket_number","client","subject","date","description","problem","cause","solution","comments","status"]
    return dict(zip(keys,row))

# Create simple tables for demo
cur.execute("""
CREATE TABLE IF NOT EXISTS cases (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject TEXT, description TEXT, client_ref TEXT,
  related_ticket_id INTEGER, suggested_solution TEXT
);
""")
cur.execute("""
CREATE TABLE IF NOT EXISTS pins (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  client_ref TEXT, ticket_id INTEGER
);
""")
con.commit()

# ---- Routes ----
@app.post("/search")
def search(req: SearchReq):
    query = (req.subject or "").strip() + " \n " + (req.description or "").strip()
    qv = model.encode([query], normalize_embeddings=True).astype(np.float32)
    D, I = index.search(qv, req.k)

    candidates = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0: continue
        tid = int(idmap[idx])
        t = fetch_ticket(tid)
        if not t: continue
        item = {
            "id": t["id"],
            "client": t["client"],
            "subject": t["subject"],
            "problem": t["problem"],
            "cause": t["cause"],
            "solution": t["solution"],
            "comments": t["comments"],
            "score": float(score),
        }
        if req.client_ref and t["client"]:
            if t["client"].strip().lower() == req.client_ref.strip().lower():
                item["dup_score"] = fuzz.token_set_ratio(
                    (req.subject or ""), (t["subject"] or "")
                ) / 100.0
        candidates.append(item)

    # basic thresholds
    candidates = [c for c in candidates if c.get("score", 0) > 0.3]
    top = candidates[0] if candidates else None
    duplicates = [c for c in candidates if c.get("dup_score", 0) >= 0.85]

    return {
        "top_match": top,
        "candidates": candidates,
        "duplicates": duplicates,
        "prepopulate": None if top else {
            "fields": {
                "asset": "",
                "version": "",
                "error_description": "",
                "attachments": "Please add screenshots/logs if available."
            },
            "prompts": [
                "Which product area is impacted?",
                "What version/build are you on?",
                "Exact error text and when it occurs",
                "Troubleshooting already attempted"
            ]
        }
    }

@app.post("/cases")
def create_case(req: CaseReq):
    cur.execute(
        "INSERT INTO cases(subject,description,client_ref,related_ticket_id,suggested_solution) VALUES (?,?,?,?,?)",
        (req.subject, req.description, req.client_ref, req.related_ticket_id, req.suggested_solution),
    )
    con.commit()
    return {"case_id": cur.lastrowid}

@app.post("/pin")
def pin(req: PinReq):
    cur.execute("INSERT INTO pins(client_ref,ticket_id) VALUES (?,?)", (req.client_ref, req.ticket_id))
    con.commit()
    return {"ok": True}

# ---------- NEW: list pins ----------
from typing import Optional  # make sure this import is near the top

@app.get("/pins")
def list_pins(client_ref: Optional[str] = None):
    """
    List pinned solutions. Optional filter by client_ref (firm).
    """
    sql = """
        SELECT pins.id,
               pins.client_ref,
               t.id            AS ticket_id,
               t.ticket_number,
               t.client,
               t.subject,
               t.date
        FROM pins
        LEFT JOIN tickets t ON t.id = pins.ticket_id
    """
    params = []
    if client_ref:
        sql += " WHERE pins.client_ref = ?"
        params.append(client_ref)
    sql += " ORDER BY pins.id DESC"

    rows = cur.execute(sql, params).fetchall()
    out = []
    for r in rows:
        out.append({
            "pin_id": r[0],
            "client_ref": r[1],
            "ticket_id": r[2],
            "ticket_number": r[3],
            "client": r[4],
            "subject": r[5],
            "date": r[6],
        })
    return out


# ---------- NEW: list cases ----------
@app.get("/cases")
def list_cases(client_ref: Optional[str] = None):
    """
    List support cases created via this app. Optional filter by client_ref.
    """
    sql = """
        SELECT id, subject, description, client_ref, related_ticket_id, suggested_solution
        FROM cases
    """
    params = []
    if client_ref:
        sql += " WHERE client_ref = ?"
        params.append(client_ref)
    sql += " ORDER BY id DESC"

    rows = cur.execute(sql, params).fetchall()
    out = []
    for r in rows:
        out.append({
            "case_id": r[0],
            "subject": r[1],
            "description": r[2],
            "client_ref": r[3],
            "related_ticket_id": r[4],
            "suggested_solution": r[5],
        })
    return out
