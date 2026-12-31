# Status

**Done.** Tests: `22 passed, 1 skipped` from a clean copy. The skipped one scores the model again and needs the download; with it, `23 passed`. Demo: `uv run jobcode demo` (under a second, offline).

| Criterion | Evidence |
|---|---|
| 1. Five codes and a verdict | `test_everyday_titles`, `test_says_when_a_person_should_look` |
| 2. Messy titles | `test_tidying`, `test_an_unknown_word_is_named_and_never_likely` |
| 3. Command line | `test_table`, `test_find` |
| 4. Score | `src/jobcode/results.json`, `test_score_belongs_to_this_model_and_beats_the_simple_methods`, `test_score_again_with_the_downloaded_list` |
| 5. No title list | `test_no_title_list_is_shipped`, the leak numbers in `results.json` |
| 6. Demo | `test_demo_page`, `test_page_script_agrees_with_python` (needs node, skipped without it) |

## Known gaps

- New and joking titles are often wrong. It follows the official list, also where the list is odd ("Growth Hacker" is a forest worker there).
- Not measured on real job adverts.
