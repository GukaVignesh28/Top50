import sqlite3
import os

os.makedirs("data", exist_ok=True)

conn = sqlite3.connect("data/bin_data.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS bin (
    bin TEXT PRIMARY KEY,
    tier TEXT,
    bank TEXT,
    region TEXT
)
""")

cur.execute("INSERT OR IGNORE INTO bin VALUES ('411111', 'Platinum', 'HDFC Bank', 'India')")
cur.execute("INSERT OR IGNORE INTO bin VALUES ('453998', 'Signature', 'ICICI Bank', 'India')")

conn.commit()
conn.close()

print("BIN database created successfully.")
