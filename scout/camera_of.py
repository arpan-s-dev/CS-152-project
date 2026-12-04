"""COLMAP camera id already used by a lens' pictures (names s0<lens>_*), or -1.  camera_of.py <database.db> <lens>"""
import sqlite3
import sys
from pathlib import Path

db, lens = sys.argv[1:3]
row = None
if Path(db).exists():
    try:
        row = sqlite3.connect(db).execute("SELECT camera_id FROM images WHERE name LIKE ? LIMIT 1", (f"s0{lens}_%",)).fetchone()
    except sqlite3.OperationalError:
        pass
print(row[0] if row else -1)
