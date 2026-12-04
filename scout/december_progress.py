#!/usr/bin/env python3
"""A live progress panel for scout/december_in_november.sh.

Run it in its own WSL terminal:  python3 scout/december_progress.py
It redraws every 5 seconds and closes by itself when the run ends.
Ctrl-C closes the panel at any time. The training keeps running."""
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

W = Path("/root/cs152/work/student_lounge")
LOG = Path("/root/cs152/work/_exp/december_in_november.log")
STEPS = 30000
VISIT_SECONDS = 31 * 60          # one visit, measured: v5's first run trained in 30.5 minutes, then exported
EXPORT_SECONDS = 60
VISITS = [("v5", "Dec 1, 4:22 PM"), ("v6", "Dec 1, 7:08 PM"), ("v7", "Dec 1, 7:42 PM")]
TQDM = re.compile(r"(\d+)/(\d+) \[([\d:]+)<([\d:]+), *([\d.]+)it/s\]")
GREEN, AMBER, DIM, BOLD, OFF = "\033[32m", "\033[33m", "\033[90m", "\033[1m", "\033[0m"


def seconds(clock: str) -> int:
    return sum(int(v) * 60 ** i for i, v in enumerate(reversed(clock.split(":"))))


def bar(frac: float, width: int = 24) -> str:
    full = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * full + "░" * (width - full)


def minutes(s: float) -> str:
    m = int(round(s / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{max(m, 1)} min"


def this_run() -> list:
    """The log lines of the latest run of the script."""
    lines = LOG.read_text(errors="replace").splitlines() if LOG.exists() else []
    starts = [i for i, line in enumerate(lines) if "waiting for a quiet GPU" in line]
    return lines[starts[-1]:] if starts else []


def steps_done(v: str):
    """(step, elapsed seconds) from the last progress line of a visit's training log."""
    log = W / "logs" / f"train_{v}.log"
    if not log.exists():
        return 0, 0
    with log.open("rb") as fh:
        fh.seek(max(0, log.stat().st_size - 4000))
        found = TQDM.findall(fh.read().decode(errors="replace"))
    return (int(found[-1][0]), seconds(found[-1][2])) if found else (0, 0)


def visit(v: str, run: list, ended: bool) -> dict:
    text = "\n".join(run)
    nxt = f"v{int(v[1:]) + 1}"
    pics = re.search(rf"\] {v}: (\d+) of (\d+) pictures", text)
    out = {"pics": f"{pics.group(1)} pics" if pics else "", "frac": 0.0, "left": VISIT_SECONDS}
    trained = re.search(rf"\] {v}: trained (\{{.*\}})", text)
    if trained or re.search(rf"\] {v}: already trained", text):
        psnr = json.loads(trained.group(1)).get("psnr") if trained else None
        exported = re.search(rf"\] {nxt} \(|\] {nxt}: already", text) or ended
        out.update(frac=1.0, left=0 if exported else EXPORT_SECONDS,
                   state=(f"{GREEN}done{OFF}" if exported else f"{AMBER}exporting{OFF}") +
                   (f"  {psnr:.1f} dB" if psnr else ""))
    elif pics:
        step, elapsed = steps_done(v)
        frac = step / STEPS
        left = elapsed * (1 - frac) / frac + EXPORT_SECONDS if step else VISIT_SECONDS
        out.update(frac=frac, left=left,
                   state=f"{AMBER}{100 * frac:3.0f}%{OFF}  {step:,} of {STEPS:,} steps  about {minutes(left)} left")
    elif re.search(rf"\] {v} \(", text):
        out["state"] = f"{AMBER}picking pictures{OFF}"
    else:
        out["state"] = f"{DIM}waiting{OFF}"
    return out


def gpu() -> str:
    try:
        used, total, busy = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
        return f"{int(used) / 1024:.1f} of {int(total) / 1024:.1f} GB, {busy}% busy"
    except Exception:
        return "not readable"


def running() -> bool:
    return subprocess.run(["pgrep", "-f", r"[d]ecember_in_november\.sh"], capture_output=True).returncode == 0


def draw() -> bool:
    run = this_run()
    finished = any("EXIT 0" in line for line in run)
    alive = running()
    ended = finished or not alive
    rows = [visit(v, run, ended) for v, _ in VISITS]
    total_frac = sum(r["frac"] for r in rows) / len(rows)
    left = sum(r["left"] for r in rows)
    now = datetime.now()
    rule = DIM + "─" * 84 + OFF
    out = [f" {BOLD}December retrain{OFF}  v5, v6 and v7, trained in the November space"
           f"{' ' * 14}{now:%H:%M:%S}", rule]
    for (v, when), r in zip(VISITS, rows):
        out.append(f" {BOLD}{v}{OFF}  {when:<15} {r['pics']:>9}  {bar(r['frac'])}  {r['state']}")
    out.append(rule)
    if finished:
        out.append(f" {GREEN}{BOLD}All three are trained and written into the scene.{OFF}")
        out += [f"   {line}" for line in run if re.match(r"v\d: \d+ frames, PSNR", line)]
    elif not alive:
        out.append(f" {AMBER}The run stopped before the end.{OFF} The log is {LOG}")
    else:
        out.append(f" all three             {bar(total_frac)}  {100 * total_frac:3.0f}%  about {minutes(left)} left, "
                   f"done near {now + timedelta(seconds=left):%H:%M}")
    out.append(f" {DIM}GPU{OFF}   {gpu()}")
    last = next((line for line in reversed(run) if line.startswith("[")), "")
    out.append(f" {DIM}last{OFF}  {last[:76]}")
    out.append(f" {DIM}Ctrl-C closes this panel. The training keeps running.{OFF}")
    print("\033[H" + "\n".join(line + "\033[K" for line in out) + "\033[J", end="", flush=True)
    return ended


def main() -> None:
    print("\033[2J\033[?25l", end="")
    try:
        while not draw():
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        print("\033[?25h")


if __name__ == "__main__":
    main()
