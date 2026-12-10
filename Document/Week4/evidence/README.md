# Week 4 evidence

Each directory here is named after a run id, and holds the text records
`scripts/week4_collect_evidence.py` copied for that run: `task_summary.json`,
`steps.jsonl`, `run_config.json`, and `warmup.json` when the run had one.
Screenshots and per-frame observation files are deliberately **not** copied - they
are a picture of the whole desktop. `outputs/` is not tracked, so this directory is
what makes a run id quoted in a report resolve on another machine.

## Not every directory here is task evidence

Read the summary before treating one as a result:

| In `task_summary.json` | What it is |
| --- | --- |
| `"execute": true` **and** `"provider"` is a real backend | a real attempt, and the only kind that can count towards the five-task results |
| `"execute": false` | a dry run: actions were resolved and validated, nothing was dispatched |
| `"provider": "mock"` | the model's judgement was simulated; this proves the pipeline, not the agent |

A run can be both - a dry run against a mock model, which is what
`T01_20261001_215642` is. It is kept because it is the first record produced
against a **real screen**: Tesseract read 60 elements from the live desktop, the
plan chose `Edge` from the prompt, and the adapter resolved it against a *later*
frame with the note `re-bound from obs-0001-e000 in an earlier frame`. That is the
"every step is re-located on the current frame" rule being exercised against real
capture and real OCR rather than scripted frames.

The retained Week 4 archive contains 40 run directories: 39 real attempts and
one mock dry run. Six real attempts succeeded across all five task cases.
The other real attempts were 27 failures, four blocked runs and two timeouts.
The per-case attempt/success counts are T01 6/2, T02 17/1, T03 2/1, T04 5/1 and T05 9/1.

The earlier snapshot and the [later T04 summary](T04_20261006_235535/task_summary.json)
are explained in the [basic task report](../Week4_Basic_Task_Test_Report.md).
Use each summary's execution mode and final verification when counting a result.

`live_observation.json` preserves the earlier **darwin observation baseline**,
including its historical task definitions. It is not a current five-task result;
its scope and current-results metadata distinguish it from the Windows runs.
The external diagnostic `T04_20261005_192417` is outside the retained evidence
and excluded from these totals.
