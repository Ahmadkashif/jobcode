# jobcode: what it must do

**For:** staffing firms, payroll and HR teams, and anyone with a column of job titles that need official US occupation codes.

**Problem:** the same job is written in hundreds of ways, and one title can belong to several official jobs.

## Acceptance criteria

1. Given a title, it returns the five most likely O*NET-SOC codes with a chance for each, and one of three verdicts: likely, choose from the list, a person should look.
2. It copes with adverts: capitals, short forms such as "Sr." and "Dev", "(Remote)", level numbers. It names words it has never seen.
3. It codes a whole .csv column from the command line, and works offline.
4. It is scored on official titles kept aside, next to simple methods, with the ceiling measured first. The top five leads.
5. The official title list is not in the repo, and the shipped weights can't be turned back into it. An attempt to do so is measured.
6. `jobcode demo` runs offline in under 60 seconds and writes one page that holds the whole model.

## Out of scope

- Insurance class codes, pay, or job level.
- Reading a whole job advert. It reads the title only.
- Titles that are not in English.
