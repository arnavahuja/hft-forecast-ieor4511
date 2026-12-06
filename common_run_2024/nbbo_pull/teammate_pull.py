"""Pull one block of 2024 WRDS TAQ NBBO days for the shared 40 names and upload each day to the team bucket.

    WRDS_USERNAME=<your wrds login> python teammate_pull.py days_A.txt

Runs 6 days at a time (WRDS allows about 7 connections per account). A day whose download stops growing for
20 minutes is killed and retried. Each finished day is uploaded to gs://hftf-capstone-1109-taq/us/wrds_nbbo/
with gcloud, checked, and deleted locally. Safe to stop (Ctrl-C) and rerun: finished days are skipped.
"""
import os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "wrds_nbbo"
DEST = os.environ.get("NBBO_DEST", "gs://hftf-capstone-1109-taq/us/wrds_nbbo")
PROJECT = "hftf-capstone-1109"
WORKERS, STALL_S, MAX_S, TRIES = int(os.environ.get("WORKERS", 6)), 1200, 4 * 3600, 3


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(HERE / "pull.log", "a") as fh:
        fh.write(line + "\n")


def worker(day):
    """Child process: download one day with a server-side cursor and write Parquet atomically."""
    import pyarrow as pa, pyarrow.parquet as pq
    import wrds
    schema = pa.schema([("date", pa.date32()), ("time_m", pa.time64("us")), ("time_m_nano", pa.int32()),
        ("sym_root", pa.string()), ("sym_suffix", pa.string()), ("qu_seqnum", pa.int64()),
        ("best_bid", pa.float64()), ("best_ask", pa.float64()), ("best_bidsiz", pa.int64()),
        ("best_asksiz", pa.int64()), ("best_bidex", pa.string()), ("best_askex", pa.string()),
        ("nbbo_qu_cond", pa.string()), ("best_ask_qu_cond", pa.string()), ("qu_cancel", pa.string()),
        ("luld_nbbo_indicator", pa.string())])
    cast = {"best_bid": "::float8", "best_ask": "::float8", "best_bidsiz": "::int8", "best_asksiz": "::int8",
            "qu_seqnum": "::int8", "time_m_nano": "::int4"}
    cols = ", ".join(f"{f.name}{cast.get(f.name, '')} as {f.name}" for f in schema)
    syms = [l.strip() for l in open(HERE / "symbols_shared40.txt") if l.strip()]
    inlist = ",".join(f"'{s}'" for s in syms)
    path, t = OUT / f"nbbom_{day}.parquet", time.time()
    tmp = path.with_suffix(".tmp")
    db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])
    raw = db.connection.connection.dbapi_connection
    raw.autocommit = False
    cur = raw.cursor(name=f"c{day}")
    cur.itersize = 2_000_000
    cur.execute(f"select {cols} from taqm_{day[:4]}.nbbom_{day} where sym_root in ({inlist}) "
                f"and time_m between '09:25:00' and '16:05:00'")
    writer, n, names = None, 0, None
    while True:
        rows = cur.fetchmany(2_000_000)
        if not rows:
            break
        names = names or [d[0] for d in cur.description]
        tbl = pa.Table.from_pylist([dict(zip(names, r)) for r in rows], schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(tmp, schema, compression="zstd")
        writer.write_table(tbl); n += len(rows)
    cur.close(); raw.commit(); db.close()
    if writer is None:
        sys.exit(f"{day}: no rows returned")
    writer.close(); tmp.rename(path)
    print(f"{day} {n} rows {path.stat().st_size / 1e6:.0f} MB {time.time() - t:.0f}s", flush=True)


def upload(path):
    name = path.name
    ok = subprocess.run(["gcloud", "storage", "cp", str(path), f"{DEST}/{name}", "--project", PROJECT, "-q"],
                        capture_output=True, text=True)
    if ok.returncode != 0:
        log(f"UPLOAD FAILED {name}: {ok.stderr.strip()[-200:]} (file kept, rerun later)"); return
    # gcloud checks the upload's CRC32C hash itself, so a zero exit means the copy is complete
    path.unlink(); log(f"uploaded {name}")


def pull(day):
    path = OUT / f"nbbom_{day}.parquet"
    done_marker = OUT / f"{day}.uploaded"
    if done_marker.exists():
        return
    for attempt in range(1, TRIES + 1):
        if not path.exists():
            (OUT / f"nbbom_{day}.tmp").unlink(missing_ok=True)
            tmp = OUT / f"nbbom_{day}.tmp"
            p = subprocess.Popen([sys.executable, __file__, "--worker", day],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            last, changed, start = -1, time.time(), time.time()
            while p.poll() is None:
                time.sleep(30)
                size = tmp.stat().st_size if tmp.exists() else 0
                if size != last:
                    last, changed = size, time.time()
                if time.time() - changed > STALL_S or time.time() - start > MAX_S:
                    p.kill(); p.wait(); break
            out, err = p.communicate()
            if p.returncode != 0 or not path.exists():
                why = "stalled, killed" if p.returncode == -9 else (err.strip().splitlines() or ["?"])[-1]
                log(f"{day} try {attempt}: {why}"); time.sleep(30); continue
            log(f"OK {out.strip().splitlines()[-1]}")
        upload(path)
        if not path.exists():
            done_marker.touch()
        return
    log(f"FAILED {day} (rerun the script to retry)")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2]); sys.exit(0)
    if not os.environ.get("WRDS_USERNAME"):
        sys.exit("Set WRDS_USERNAME first, e.g. WRDS_USERNAME=abc123 python teammate_pull.py days_A.txt")
    if not shutil.which("gcloud"):
        sys.exit("gcloud not found: install the Google Cloud CLI and run `gcloud auth login` first")
    days = [d.strip() for d in open(HERE / sys.argv[1]) if d.strip()]
    OUT.mkdir(exist_ok=True)
    log(f"start {sys.argv[1]}: {len(days)} days, {WORKERS} at a time")
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(pull, days))
    left = [d for d in days if not (OUT / f"{d}.uploaded").exists()]
    log(f"ALL DONE: {len(days) - len(left)}/{len(days)} uploaded" + (f", rerun for {left}" if left else ""))
