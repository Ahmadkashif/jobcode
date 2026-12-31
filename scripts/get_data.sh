#!/bin/sh
# Fetch the O*NET 31.1 files that this project is built from, into data/. About 8 MB, one file every two seconds.
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
for f in job_titles occupation_data task_statements; do
  [ -s "data/$f.csv" ] && continue
  curl -fsS -m 120 -A "public-data-fetch" -o "data/$f.csv.part" "https://www.onetcenter.org/dl_files/database/db_31_1_csv/$f.csv"
  mv "data/$f.csv.part" "data/$f.csv"
  sleep 2
done
ls -l data
