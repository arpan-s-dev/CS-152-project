"""Hide December-to-November links for one registration, then put them back."""
import sqlite3
import sys

MAX_ID = 2147483647
DB = "/root/cs152/work/student_lounge/colmap/database.db"


def kind(name: str) -> str:
    pre = name.split("_")[0]
    if pre in ("d04", "d05", "d06"):
        return "dec"
    if pre in ("s0m", "s0w"):
        return "scout"
    return "nov"


def main() -> None:
    cmd = sys.argv[1]
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS tvg_dec_nov AS SELECT * FROM two_view_geometries WHERE 0")
    parked = con.execute("SELECT COUNT(*) FROM tvg_dec_nov").fetchone()[0]
    if cmd == "hide":
        if parked:
            print(f"already parked {parked}")
            return
        names = dict(con.execute("SELECT image_id, name FROM images"))
        drop = []
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries"):
            a, b = divmod(int(pid), MAX_ID)
            ka, kb = kind(names[a]), kind(names[b])
            if {ka, kb} == {"dec", "nov"}:
                drop.append((int(pid),))
        con.execute("CREATE TEMP TABLE drop_ids(pair_id INTEGER PRIMARY KEY)")
        con.executemany("INSERT INTO drop_ids VALUES (?)", drop)
        con.execute(
            "INSERT INTO tvg_dec_nov SELECT g.* FROM two_view_geometries g "
            "JOIN drop_ids d ON g.pair_id = d.pair_id")
        con.execute("DELETE FROM two_view_geometries WHERE pair_id IN (SELECT pair_id FROM drop_ids)")
        con.commit()
        print(f"parked {len(drop)} December-to-November links")
        return
    if cmd == "restore":
        con.execute("INSERT OR REPLACE INTO two_view_geometries SELECT * FROM tvg_dec_nov")
        n = parked
        con.execute("DELETE FROM tvg_dec_nov")
        con.commit()
        print(f"restored {n} December-to-November links")
        return
    raise SystemExit("use hide or restore")


if __name__ == "__main__":
    main()
