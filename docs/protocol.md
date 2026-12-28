# Research protocol

How TinyAI's experiments are planned, run and written up. The results are in
`docs/research.md`; this file is the method behind them.

## Constraints

- **CPU first.** Every experiment runs on ordinary x86-64 or Apple silicon CPUs.
  No GPU is assumed.
- **Memory first.** Under 12 GB of system memory is a requirement, not a
  benchmark. Every serious result records peak RSS, model file size, parameter
  count, input size, latency, throughput and hardware.
- **Small primitives.** Predictors classify, score, predict, verify and resolve.
  Open-ended generation is a baseline to compare against, not the target.
- **Representation is a variable.** Tokens are not assumed to be the right
  unit; bits, bytes, characters, words and labels are compared.
- **No hidden network access.** Nothing in `src/tinyai` calls the network during
  inference, and there is no telemetry.

## Planning a step

1. State the question and the smallest experiment that answers it.
2. Write the systems, options, primary comparison, threshold and predictions
   into the experiment script's docstring.
3. Commit that plan before any test data is run. The commit is cited with the
   result, so the order can be checked in the git history.
4. Choose options on development or validation data only.

## Benchmark protocol

For every result quoted in `docs/research.md`:

1. document the dataset and its licence (`docs/datasets.md`);
2. document preprocessing;
3. freeze the train, validation and test split;
4. fix random seeds;
5. record hardware;
6. record runtime versions;
7. separate cold and warm inference;
8. record peak memory;
9. report quality and resources together;
10. keep the raw machine-readable results (`results/`, not committed; each
    write-up names its file).

Differences are reported with 95% intervals from paired resamples. "More
efficient" is never claimed without measurements.

## Honesty

- A fact, number, licence or result that was not read, run or measured is
  written as unknown, never guessed.
- Negative results are reported as plainly as positive ones, and a missed
  threshold is a missed threshold.
- Established techniques are named as such. Contributions come from
  measurements and from the abstraction, not from claiming new algorithms.
- Corrections are added as new entries; earlier entries are not rewritten to
  hide them.

## Writing up

Three layers, in British English, with ISO dates and units on every number:

- `docs/research.md`: the lab notebook. Question, method, results, discussion
  (observation kept apart from interpretation), caveats and conclusion for each
  step.
- `docs/timeline.md`: the explicit chronology, one row per event, with the
  commit that is its evidence.
- `docs/articles/`: standalone articles. An article contains no number that is
  not in the notebook or a raw result file.

`docs/next-steps.md` is the working log: what is done, in progress and pending.
