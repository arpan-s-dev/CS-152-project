"""SIFT matching on the GPU, written straight into a COLMAP database (runs inside gsplat's Python: torch + CUDA).

  1. Score EVERY pair of images with each image's largest features: how many mutual nearest neighbours pass the ratio
     test. Chance overlap scores about 25, real overlap hundreds. No poses are needed, so a wrong pose or lens guess
     cannot hide a true overlap.
  2. Match fully only the promising pairs: each image's best partners in its own walk, its best partners in EVERY
     other walk (these tie walks and visits together), and its neighbours in time.

COLMAP then verifies the geometry of the stored matches on all CPU cores (matches_importer, match_type pairs).

Usage: python match_gpu.py <database.db> <pairs_out.txt> [--same 15] [--other 8] [--seq 8]
Pairs that already have matches in the database are left alone, so adding a visit only matches what is new."""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # the project
from memories.geometry import partner_pairs                            # noqa: E402

MAX_ID = 2147483647                 # COLMAP: pair_id = smaller image id * MAX_ID + larger image id
RATIO, MAX_ANGLE = 0.8, 0.7         # Lowe ratio and maximum descriptor angle (radians), COLMAP's defaults


def walk_of(name: str) -> str:      # d03b_00017.jpg -> d03b
    return name.split("_")[0]


def mutual(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Similarities (..., A, B) -> (mask over A: passes ratio, angle and mutual tests; best B for each A)."""
    v, j = s.topk(2, dim=-1)
    ang = torch.arccos(v.float().clamp(-1, 1))
    back = s.argmax(dim=-2)
    me = torch.arange(s.shape[-2], device=s.device)
    ok = (ang[..., 0] < MAX_ANGLE) & (ang[..., 0] < RATIO * ang[..., 1]) & (torch.gather(back, -1, j[..., 0]) == me)
    return ok, j[..., 0]


def unit(d: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(d.float(), dim=-1).half()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("pairs_out")
    for k, v in (("same", 15), ("other", 8), ("seq", 8), ("score-features", 1536), ("full-features", 5000), ("need", 25)):
        ap.add_argument(f"--{k}", type=int, default=v)
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    names = dict(con.execute("SELECT image_id, name FROM images"))
    ids = sorted(names, key=lambda i: names[i])
    n, pos = len(ids), {i: k for k, i in enumerate(ids)}
    done = {tuple(sorted((pos[p // MAX_ID], pos[p % MAX_ID]))) for (p,) in con.execute("SELECT pair_id FROM matches")}

    full, keep, small = [], [], torch.zeros(n, a.score_features, 128, dtype=torch.float16)
    for k, i in enumerate(ids):
        r, c, blob = con.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (i,)).fetchone()
        kp = np.frombuffer(blob, np.float32).reshape(r, c)
        size = kp[:, 2] if c == 4 else np.sqrt(np.abs(kp[:, 2] * kp[:, 5] - kp[:, 3] * kp[:, 4]))
        dr, blob = con.execute("SELECT rows, data FROM descriptors WHERE image_id=?", (i,)).fetchone()
        order = np.argsort(-size, kind="stable")[: a.full_features]
        d = torch.from_numpy(np.frombuffer(blob, np.uint8).reshape(dr, 128)[order].copy())
        keep.append(order)
        full.append(d)
        m = min(a.score_features, len(d))
        small[k, :m] = unit(d[:m])
    walks = [walk_of(names[i]) for i in ids]
    old = [len({p for p in done if k in p}) > 0 for k in range(n)] if len(done) < 5000 else \
          np.isin(np.arange(n), np.unique(np.array(list(done)))).tolist()
    t0, score = time.time(), np.zeros((n, n), np.int16)
    gpu = small.cuda()
    with torch.no_grad():
        for x in range(n):
            todo = [y for y in range(x + 1, n) if not (old[x] and old[y])]
            for lo in range(0, len(todo), 32):
                ys = torch.tensor(todo[lo:lo + 32], device="cuda")
                ok, _ = mutual(torch.einsum("ad,kbd->kab", gpu[x], gpu[ys]))
                score[x, todo[lo:lo + 32]] = ok.sum(-1).cpu().numpy()
            if x % 200 == 0:
                print(f"scoring {x}/{n} ({time.time() - t0:.0f} s)", flush=True)
    score = score + score.T
    pairs = partner_pairs(score, walks, a.same, a.other, a.seq, done)
    pairs = [(x, y) for x, y in pairs if not (old[x] and old[y])]
    print(f"scored {n} images in {time.time() - t0:.0f} s; {len(pairs)} pairs to match fully", flush=True)
    del gpu
    torch.cuda.empty_cache()

    t1, kept, last, fa, rows = time.time(), [], -1, None, []
    with torch.no_grad():
        for k, (x, y) in enumerate(pairs):
            if x != last:
                fa, last = unit(full[x].cuda()), x
            ok, j = mutual(fa @ unit(full[y].cuda()).T)
            q = ok.nonzero()[:, 0].cpu().numpy()
            if len(q) >= a.need:
                m = np.c_[keep[x][q], keep[y][j.cpu().numpy()[q]]].astype(np.uint32)
                i1, i2 = ids[x], ids[y]
                if i1 > i2:
                    i1, i2, m = i2, i1, m[:, ::-1].copy()
                rows.append((i1 * MAX_ID + i2, len(m), 2, m.tobytes()))
                kept.append((names[ids[x]], names[ids[y]]))
            if len(rows) >= 2000 or k == len(pairs) - 1:
                con.executemany("INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)", rows)
                con.commit()
                rows = []
            if k % 10000 == 0:
                print(f"matching {k}/{len(pairs)} ({time.time() - t1:.0f} s)", flush=True)
    con.close()
    with open(a.pairs_out, "w") as fh:
        fh.writelines(f"{x} {y}\n" for x, y in kept)
    print(f"matched {len(kept)} of {len(pairs)} pairs with >= {a.need} matches ({time.time() - t1:.0f} s)")


if __name__ == "__main__":
    main()
