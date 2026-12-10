#!/usr/bin/env python3
"""Record your own dataset on the Pi (or anything with arecord).

Keys at menu:   1 = record POSITIVE   2 = record NEGATIVE   Enter = submit & exit
Keys in review: a = playback          Enter = save         q = discard

Recording stops on Enter, or by itself at 4 s. Saves 16 kHz stereo WAVs to
~/sera-dataset/{positive,negative}/.
"""

import select
import shutil
import signal
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

DEV = "plughw:0,0"
RATE = 16000
MAX_SEC = 4
TMP = "/tmp/sera_take.wav"
BASE = Path.home() / "sera-dataset"


def key(timeout: float = 0.2) -> str:
    """One keypress in raw mode, or '' on timeout."""
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if r else ""


def record() -> float:
    print(f"\n  ● recording (max {MAX_SEC}s, Enter to stop)... ", end="", flush=True)
    p = subprocess.Popen(
        ["arecord", "-D", DEV, "-f", "S16_LE", "-r", str(RATE), "-c", "2", "-q", TMP],
        stdin=subprocess.DEVNULL,
    )
    t0 = time.time()
    try:
        while time.time() - t0 < MAX_SEC:
            print(f"{MAX_SEC - (time.time() - t0):3.1f}s ", end="\r", flush=True)
            if key(0.2) in ("\r", "\n"):
                break
    finally:
        p.send_signal(signal.SIGINT)
        p.wait()
    print(f"  recorded {time.time() - t0:.1f}s — review: [a] play  [Enter] save  [q] discard")
    return time.time() - t0


def play_tmp() -> None:
    subprocess.run(["aplay", "-D", DEV, "-q", TMP],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def review(kind: str) -> None:
    while True:
        k = key(2.0)
        if k == "a":
            play_tmp()
            print("  (played) [a] again  [Enter] save  [q] discard")
        elif k in ("\r", "\n"):
            d = BASE / kind
            d.mkdir(parents=True, exist_ok=True)
            n = len(list(d.glob("*.wav"))) + 1
            dst = d / f"{kind}_{n:03d}.wav"
            shutil.move(TMP, dst)
            print(f"  ✓ saved {dst}")
            return
        elif k == "q":
            print("  ✗ discarded")
            return


def counts() -> tuple[int, int]:
    pos = len(list((BASE / "positive").glob("*.wav"))) if (BASE / "positive").exists() else 0
    neg = len(list((BASE / "negative").glob("*.wav"))) if (BASE / "negative").exists() else 0
    return pos, neg


def main() -> None:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        while True:
            pos, neg = counts()
            print(f"\n=== Sera dataset — pos:{pos} neg:{neg} ===")
            print("[1] record positive  [2] record negative  [Enter] submit & exit")
            k = key(3600)
            if k == "1":
                record()
                review("positive")
            elif k == "2":
                record()
                review("negative")
            elif k in ("\r", "\n"):
                pos, neg = counts()
                print(f"\nSubmitted. Dataset: {BASE}  (pos:{pos} neg:{neg})")
                return
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


if __name__ == "__main__":
    main()
