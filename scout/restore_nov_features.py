"""Put the original November features back into the working database.

815 pictures were re-extracted after the November model was built, so thei
keypoint counts no longer match that model and image_registrator aborts.
Matches that used the replaced features are removed. Matches against pictures
whose features never changed stay.
"""
import sqlite3

MAX_ID = 2147483647
CUR = "/root/cs152/work/student_lounge/colmap/database.db"
SRC = "/root/cs152/work/_exp/lounge_all/database.db"

con = sqlite3.connect(CUR)
con.execute("ATTACH ? AS src", (SRC,))
nov = {name: iid for iid, name in con.execute("SELECT image_id, name FROM src.images")}
cur_ids = {name: iid for iid, name in con.execute("SELECT image_id, name FROM images")}
rows = dict(con.execute("SELECT image_id, rows FROM keypoints"))
changed = []
for name, src_id in nov.items():
    dst_id = cur_ids[name]
    src_rows = con.execute("SELECT rows FROM src.keypoints WHERE image_id=?", (src_id,)).fetchone()[0]
    if rows[dst_id] != src_rows:
        changed.append((dst_id, src_id, name))
print(f"features to restore: {len(changed)}")
for dst_id, src_id, name in changed:
    kp = con.execute("SELECT rows, cols, data FROM src.keypoints WHERE image_id=?", (src_id,)).fetchone()
    ds = con.execute("SELECT rows, cols, data FROM src.descriptors WHERE image_id=?", (src_id,)).fetchone()
    con.execute("UPDATE keypoints SET rows=?, cols=?, data=? WHERE image_id=?", (*kp, dst_id))
    con.execute("UPDATE descriptors SET rows=?, cols=?, data=? WHERE image_id=?", (*ds, dst_id))
con.commit()
changed_ids = {dst_id for dst_id, _, _ in changed}
new_ids = {iid for name, iid in cur_ids.items() if name not in nov}
drop = []
for (pid,) in con.execute("SELECT pair_id FROM matches"):
    a, b = divmod(int(pid), MAX_ID)
    if (a in changed_ids and b in new_ids) or (b in changed_ids and a in new_ids):
        drop.append((pid,))
print(f"matches to drop: {len(drop)}")
con.executemany("DELETE FROM matches WHERE pair_id=?", drop)
con.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", drop)
con.commit()
Path = __import__("pathlib").Path
Path("/root/cs152/work/student_lounge/colmap/restored_ids.txt").write_text(
    "\n".join(str(dst_id) for dst_id, _, _ in changed) + "\n")
print(f"restored {len(changed)} pictures")
