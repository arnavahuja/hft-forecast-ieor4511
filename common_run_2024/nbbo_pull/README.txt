Pull your block of 2024 WRDS TAQ NBBO (shared 40 names) for the common 30s run

Each of us pulls a different block of days with our own WRDS login. WRDS only sends about
8,000 rows a second per connection, so splitting the days across accounts is the only way
to get the full year today. Your machine uploads each finished day straight to the team bucket.

Blocks
  days_A.txt  2024-04-25 to 2024-07-17  (57 days)
  days_B.txt  2024-07-18 to 2024-10-07  (57 days)
  days_C.txt  2024-10-08 to 2024-12-31  (59 days)
  Rishika's Mac pulls 2024-01-02 to 2024-04-24.

One-time setup (about 5 minutes)
  1. Python 3.10 or newer:   pip install wrds pyarrow
  2. WRDS login saved once (answers the prompts, approve the Duo push):
       python -c "import wrds; wrds.Connection()"
     Say yes when it offers to create the pgpass file.
  3. Google Cloud CLI (https://cloud.google.com/sdk/docs/install), then:
       gcloud auth login
     Use the Google account you gave Rishika; she grants it upload access to the bucket.

Run (keep the laptop awake and plugged in; about 6 to 7 hours)
  Mac:      WRDS_USERNAME=<your wrds username> caffeinate -i python teammate_pull.py days_A.txt
  Windows:  set WRDS_USERNAME=<your wrds username>
            python teammate_pull.py days_A.txt
  (use your own letter instead of A)

What it does
  Downloads 6 days at a time, kills and retries any day that stalls for 20 minutes,
  uploads each finished day, and deletes the local copy. Progress is in pull.log.
  Safe to stop with Ctrl-C and rerun: finished days are skipped.
  When it ends it prints "ALL DONE: n/n uploaded". Send Rishika that line.

Please do not run anything else on WRDS while this runs (each account gets about 7 connections).
