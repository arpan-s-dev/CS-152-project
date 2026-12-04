"""Match the new pictures again, only against the pictures whose features were restored.

The earlier matches indexed the replaced features. Those pairs were deleted.
Pictures whose features never changed keep the matches they already have.
"""
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/c/Users/ranji/152")
from memories.tools.match_gpu import MAX_ID, mutual, unit, walk_of

DB = "/root/cs152/work/student_lounge/colmap/database.db"
SRC = "/root/cs152/work/_exp/lounge_all/database.db"
PAIRS = "/root/cs152/work/student_lounge/colmap/pairs_changed.txt"
OTHER = 8
SCORE_N, FULL_N, NEED = 1536, 5000, 25


def load(con, ids):
    keep, full, small = [], [], torch.zeros(len(ids), SCORE_N, 128, dtype=torch.float16)
    for k, i in enumerate(ids):
        r, c, blob = con.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (i,)).fetchone()
        kp = np.frombuffer(blob, np.float32).reshape(r, c)
        size = kp[:, 2] if c == 4 else np.sqrt(np.abs(kp[:, 2] * kp[:, 5] - kp[:, 3] * kp[:, 4]))
        dr, dblob = con.execute("SELECT rows, data FROM descriptors WHERE image_id=?", (i,)).fetchone()
        order = np.argsort(-size, kind="stable")[:FULL_N]
        desc = torch.from_numpy(np.frombuffer(dblob, np.uint8).reshape(dr, 128)[order].copy())
        keep.append(order)
        full.append(desc)
        m = min(SCORE_N, len(desc))
        small[k, :m] = unit(desc[:m])
    return keep, full, small


def main() -> None:
    con = sqlite3.connect(DB)
    names = dict(con.execute("SELECT image_id, name FROM images"))
    src = sqlite3.connect(SRC)
    nov = {n for (n,) in src.execute("SELECT name FROM images")}
    src.close()
    fresh = sorted(iid for iid, name in names.items() if name not in nov)
    stamp = Path("/root/cs152/work/student_lounge/colmap/restored_ids.txt")
    changed = sorted(int(x) for x in stamp.read_text().split())
    print(f"new pictures {len(fresh)} restored pictures {len(changed)}", flush=True)
    t0 = time.time()
    fk, ff, fs = load(con, fresh)
    ck, cf, cs = load(con, changed)
    print(f"loaded features in {time.time() - t0:.0f} s", flush=True)
    groups = {}
    for k, iid in enumerate(changed):
        groups.setdefault(walk_of(names[iid]), []).append(k)
    gpu_c = cs.cuda()
    score = np.zeros((len(fresh), len(changed)), np.int16)
    with torch.no_grad():
        for x in range(len(fresh)):
            row = fs[x:x + 1].cuda()
            for lo in range(0, len(changed), 32):
                block = gpu_c[lo:lo + 32]
                ok, _ = mutual(torch.einsum("ad,kbd->kab", row[0], block))
                score[x, lo:lo + block.shape[0]] = ok.sum(-1).cpu().numpy()
            if x % 200 == 0:
                print(f"scoring {x}/{len(fresh)} ({time.time() - t0:.0f} s)", flush=True)
    del gpu_c
    torch.cuda.empty_cache()
    pairs = []
    for i in range(len(fresh)):
        for members in groups.values():
            cand = np.array(members)
            best = cand[np.argsort(-score[i, cand], kind="stable")[:OTHER]]
            for j in best:
                pairs.append((i, int(j)))
    print(f"pairs to match {len(pairs)}", flush=True)
    t1, rows, kept = time.time(), [], []
    with torch.no_grad():
        last, fa = -1, None
        for k, (x, y) in enumerate(pairs):
            if x != last:
                fa, last = unit(ff[x].cuda()), x
            ok, j = mutual(fa @ unit(cf[y].cuda()).T)
            q = ok.nonzero()[:, 0].cpu().numpy()
            if len(q) >= NEED:
                matched = np.c_[fk[x][q], ck[y][j.cpu().numpy()[q]]].astype(np.uint32)
                i1, i2 = fresh[x], changed[y]
                if i1 > i2:
                    i1, i2, matched = i2, i1, matched[:, ::-1].copy()
                rows.append((i1 * MAX_ID + i2, len(matched), 2, matched.tobytes()))
                kept.append((names[fresh[x]], names[changed[y]]))
            if len(rows) >= 2000 or k == len(pairs) - 1:
                if rows:
                    con.executemany(
                        "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)", rows)
                    con.commit()
                    rows = []
            if k % 10000 == 0:
                print(f"matching {k}/{len(pairs)} ({time.time() - t1:.0f} s)", flush=True)
    con.close()
    Path(PAIRS).write_text("".join(f"{a} {b}\n" for a, b in kept))
    print(f"matched {len(kept)} of {len(pairs)} ({time.time() - t1:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
