# Data licences

## O*NET 31.1 Database

- **By:** U.S. Department of Labor, Employment and Training Administration (USDOL/ETA)
- **From:** https://www.onetcenter.org/database.html (Job Titles, Occupation Data and Task Statements, as .csv)
- **Fetched:** 2026-12-31, with `scripts/get_data.sh`, one file every two seconds. The site's robots.txt allows it.
- **Licence, quoted from https://www.onetcenter.org/license_db.html:** "Except as noted below, the content of the O*NET 31.1 Database is licensed under a Creative Commons Attribution 4.0 International License."
- **Files in this repo:** none. `data/` is ignored by git.
- **Made from it and in this repo:**
  - `src/jobcode/occupations.csv`: the 1,016 occupation codes and names, unchanged.
  - `src/jobcode/model.npz`: weights fitted on the titles, names, descriptions and tasks. It holds numbers only, and no titles.
  - `src/jobcode/results.json`: scores.
  - `demo/index.html`: the same weights, codes and names.
- **Changes:** the titles, descriptions and tasks were cut into pieces and turned into weights.

This project includes information from the O*NET 31.1 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license (https://creativecommons.org/licenses/by/4.0/). O*NET® is a trademark of USDOL/ETA. Ahmad Kashif has modified all or some of this information. USDOL/ETA has not approved, endorsed, or tested these modifications.

## Titles in the demo

Written for this project. "Growth Hacker" is also in the official list.
