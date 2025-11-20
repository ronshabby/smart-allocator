import os, sqlite3, sys, traceback
print("START: ingest.py")

try:
    import pandas as pd
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
    print("Imports OK")
except Exception as e:
    print("Import error:", e)
    traceback.print_exc()
    sys.exit(1)

DB_PATH = "tickets.db"
INDEX_PATH = "index.faiss"
IDMAP_PATH = "idmap.npy"
CSV_PATH = "tickets.csv"

print("CWD:", os.getcwd())
print("Looking for CSV at:", os.path.abspath(CSV_PATH))
print("CSV exists?", os.path.exists(CSV_PATH))

try:
    df = pd.read_csv("tickets.csv", sep="|").fillna("")
    print(f"CSV loaded with {len(df)} rows and columns: {list(df.columns)}")
except Exception as e:
    print("Failed to read CSV:", e)
    traceback.print_exc()
    sys.exit(1)

rename = {
    "TicketNumber":"ticket_number","Client":"client","Subject":"subject","Date":"date",
    "Description":"description","Problem":"problem","Cause":"cause",
    "Solution":"solution","Comments":"comments","Status":"status",
}
df = df.rename(columns={k:v for k,v in rename.items() if k in df.columns})
print("Normalized columns:", list(df.columns))

con = sqlite3.connect(DB_PATH)
cur = con.cursor()
cur.execute("""
CREATE TABLE IF NOT EXISTS tickets (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticket_number TEXT, client TEXT, subject TEXT, date TEXT,
  description TEXT, problem TEXT, cause TEXT, solution TEXT, comments TEXT, status TEXT
);
""")
cur.execute("DELETE FROM tickets;"); con.commit()
cols = ["ticket_number","client","subject","date","description","problem","cause","solution","comments","status"]
ins = 0
for _, row in df.iterrows():
    vals = [row.get(c, "") for c in cols]
    cur.execute(f"INSERT INTO tickets ({','.join(cols)}) VALUES ({','.join(['?']*len(cols))})", vals)
    ins += 1
con.commit()
print(f"Inserted {ins} rows into SQLite at {DB_PATH}")

print("Building embeddings… this may download a small model the first time.")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def row_text(r):
    parts = [r.get("subject",""), r.get("description",""), r.get("problem",""),
             r.get("cause",""), r.get("solution",""), r.get("comments","")]
    return " \n ".join([p for p in parts if p])

rows = cur.execute("SELECT id, subject, description, problem, cause, solution, comments FROM tickets").fetchall()
texts = [row_text({"subject":r[1], "description":r[2], "problem":r[3], "cause":r[4], "solution":r[5], "comments":r[6]}) for r in rows]
ids = np.array([r[0] for r in rows], dtype=np.int64)
print(f"Embedding {len(texts)} records…")

emb = model.encode(texts, normalize_embeddings=True)
dim = emb.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(emb.astype(np.float32))
faiss.write_index(index, INDEX_PATH)
np.save(IDMAP_PATH, ids)
con.close()

print(f"✅ Ingested {len(ids)} tickets. Wrote {DB_PATH}, {INDEX_PATH}, {IDMAP_PATH}.")
