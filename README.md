# jobcode

People write the same job in hundreds of ways, and one title can belong to several official jobs. jobcode gives the five official US occupation codes that a title most likely means, and says when a person should look.

![The demo page: a name badge with a job title, and the official jobs it may mean](demo/screenshot.png)

## Quick start

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Checking your own titles needs no download: the fitted model is in the repo.

```sh
uv run jobcode demo                                      # nine titles, writes demo/index.html
uv run jobcode find "Night Shift Forklift Driver" "Growth Hacker"
uv run jobcode table staff.csv --column title --out coded.csv
```

```text
Night Shift Forklift Driver: likely
   81%  53-7051.00  Industrial Truck and Tractor Operators
    4%  53-3032.00  Heavy and Tractor-Trailer Truck Drivers
```

You need the one-time download only to fit or score the model again, or to see if a title is in the official list word for word:

```sh
sh scripts/get_data.sh                                   # O*NET 31.1 files, 8 MB, into data/
uv run jobcode find "Baker" --list data/job_titles.csv
```

## How it works

1. The title is tidied. "(Remote)", "part time" and level numbers at the end go away. Short forms such as "Dev" are written out if the model has never seen them.
2. It is cut into words, pairs of words and parts of words. Each piece becomes one of 32,768 numbers.
3. A small model adds up what each piece says about the 1,016 occupations. It was fitted on 38,029 official titles, plus the official job descriptions and task lists. That takes about three minutes on two processor cores.
4. The chance decides the verdict. The limits were set on titles that were not used in the fit.

The model is 1.6 MB and also runs inside the demo page. There is no language model.

## Measured results

6,774 titles from the official list were kept aside. Titles with the same words in another order always went to the same side.

| Method | Right job in the top five | Right job first |
|---|---|---|
| Match words with the official job descriptions | 40.7% | 22.2% |
| Copy the most similar known title, by words | 68.3% | 36.2% |
| Copy the most similar known title, by parts of words | 70.3% | 37.5% |
| Let the 50 most similar known titles vote | 77.0% | 46.2% |
| **jobcode** | **83.6%** | **59.0%** |

Any job that the official list accepts for the title counts as right.

| It says | Share of titles | Right in the top five | Right first |
|---|---|---|---|
| Likely | 35% | 95% | 85% |
| Choose from the list | 51% | 83% | 50% |
| A person should look | 13% | 55% | 26% |

**The ceiling.** 14.1% of the 44,803 titles are listed under more than one job. If only one listed job, picked at random, counted as right, a perfect method would get 92.2% first. jobcode gets 53.9% on that scale. The list also disagrees with itself: of 590 pairs of titles with the same words (such as "Carpenter Supervisor" and "Carpenters' Supervisor"), only half share a job. So nobody gets near 100%.

**The test part was scored twice.** The first run came before the tidying step was added, the second after it. The model did not change and tidying changed none of the test titles, so the numbers are the same. The test in `tests/` scores it again if you have the download.

**Can the title list be read back out of the weights?** The repo has no titles, only numbers. I tried a generous attack: the attacker is given all 9,912 words of the list, and the model picks the best two-word titles for each job. 50,660 guesses found 1,701 listed titles, 4.5% of the list. The attacker can't tell which 3 in 100 guesses are right. Guessing pairs at random found 8. So the weights leak a little about single titles, but not the list.

Run it again with `scripts/train.py` and `scripts/score.py`. The numbers are in [`src/jobcode/results.json`](src/jobcode/results.json).

## Limits

- **New and joking titles are its weak side.** It only knows the official list. "Growth Hacker" comes out as a forest worker, marked likely, because the list itself says so. "Brand Evangelist" comes out as clergy, marked for a person to check.
- The kept-aside titles come from the same tidy list as the rest. Real job adverts are messier, so expect lower numbers. I have not measured that.
- 15% of the "likely" answers are not right first. Don't use it alone for pay, visas, safety or legal decisions.
- The codes are O*NET-SOC occupation codes. They are not insurance class codes.
- It reads the title only, in English. The same title can mean different jobs at different companies.

## Data source

This project includes information from the [O*NET 31.1 Database](https://www.onetcenter.org/database.html) by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. O*NET® is a trademark of USDOL/ETA. Ahmad Kashif has modified all or some of this information. USDOL/ETA has not approved, endorsed, or tested these modifications. See [DATA_LICENSES.md](DATA_LICENSES.md).

Code: MIT.
