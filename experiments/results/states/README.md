# Results of the twelve states tests

| Folder | What it is |
|---|---|
| `first_engine/` | The first run, committed before anyone reviewed it. Every pass and fail is kept as it was. |
| this folder | The second run, after five reviewers and a referee found faults and the engine was repaired. |

The second run uses the same data and the same pass lines, so it is **not** a fresh test. It shows what the repairs changed. Fresh questions and fresh data are in `experiments/questions/`.

Known faults of the first run:

- **Test 9** scored the system on slightly different pay slices from its rivals, because `exp(log(x))` is not always `x`. 922 of 11,262 men landed in another slice. On equal slices the system scores 2.6793, not 2.6659, and a logit with bends is slightly better.
- **Test 8**: the line "agrees with a log-linear model in 12 of 15" compared two different quantities. On the same quantity they agree in 15 of 15. The recorded fail stays.
- **Test 7**: "10 seasons if the ways are ignored" is unfair to the usual method. A smooth histogram expects about 17.
- **Test 10**: on the two questions with empty cells, the rivals learned from damaged tables and the system from the full one.
- **Test 1**: "no count, no cause" cannot fail. It checks the code, not the idea. The argument is the short proof in `docs/states.md`.
