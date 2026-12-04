"""Merge the per-worker manifests sp_2024_5s_w0..w{N-1} into sp_2024_5s."""
import sys
from pathlib import Path

from hft_forecast.data.manifest import Manifest

n = int(sys.argv[1])
directory = Path("data/manifests")
parts = [Manifest.load(directory, f"sp_2024_5s_w{i}") for i in range(n)
         if (directory / f"sp_2024_5s_w{i}.yaml").exists()]
book = Manifest(name="sp_2024_5s", source="wrds_taq", frequency=parts[0].frequency)
for p in parts:
    book = book.merged(p.entries)
print("manifest", book.save(directory), len(book.entries), "partitions,",
      len(book.instruments), "instruments")
