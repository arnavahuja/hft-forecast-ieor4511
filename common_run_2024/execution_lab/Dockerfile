FROM python:3.12-slim
RUN pip install --no-cache-dir polars==2.2.0 pandas==2.2.3 numpy==2.5.5 pyarrow==26.0.1 \
    fastapi==0.165.0 starlette==1.10.0 uvicorn==0.55.0 websockets==17.4
WORKDIR /app
# lab/hft is Rushil's Execution Lab package (visualizer/hft on the rushil branch); data/ holds the forecast
# tapes, per-day quotes, summary.csv, the per-day results (days.csv only) and diagnostics.py's tables. deploy.sh assembles this build context; none of it is in git.
COPY lab/ /app/lab/
COPY data/ /app/data/
COPY lab.py app.py index.html /app/
ENV HFT_LAB=/app/lab XLAB_TAPES=/app/data/tapes XLAB_BARS5S=/app/data/quotes XLAB_SUMMARY=/app/data/summary.csv XLAB_RESULTS=/app/data/results XLAB_DIAG=/app/data/diagnostics
CMD exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --ws-ping-interval 20
