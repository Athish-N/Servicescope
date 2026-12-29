# Printable test appliance

Versions A and B of the test appliance, made for 3D printing and stopwatch trials. The original test files have no screw holes, so they cannot be screwed together. Part names are the same as in the forms in `validation/`.

| | Version A | Version B |
|---|---|---|
| Predicted product score | 69.1 | 76.3 |
| Predicted battery score | 30 (safety rule broken) | 72.9 |
| Steps to the battery | 16 | 11 |
| Estimated time to the battery | 9.6 min | 7.2 min |

## Print

- Print all 12 files in `revA/stl`, and `BASE.stl` from `revB/stl`. Only the base differs, so the other parts fit both versions. The files are already turned the right way up and are designed to print without supports.
- The base is 166 x 96 x 45 mm.
- Print the gasket in a flexible material, or in normal plastic if you have none.
- Print one `HARNESS_CLIP` first. It should press onto its holder by hand. If it is loose or too tight, scale it by 1 to 2%.

## Buy

| Screw (M3, Phillips) | Amount | Holds |
|---|---|---|
| 12 mm | 8 | Cover (6), battery bracket (2) |
| 6 mm | 4 | Circuit board |
| 16 mm | 4 | Fan |

The screws cut their own thread in 2.5 mm holes. After many trials the holes wear out, so print a spare base.

**Use the printed battery block, never a real lithium battery.**

## Time it

1. Print, assemble and check that everything fits. **The files have been checked on the computer only. Nobody has printed them yet.**
2. Ask someone who has not seen the scores to list what blocks each part, in `validation/obstruction_truth.csv`.
3. Time each removal at least 3 times, and write the minutes in `validation/timed_trials.csv`.
4. Compare the times with the predictions of these files:

```powershell
.\.venv\Scripts\python.exe -m core.pipeline compare assemblies/print/revA/appliance_print_revA.step assemblies/print/revB/appliance_print_revB.step --bom-a assemblies/print/revA/bom_print_revA.csv --bom-b assemblies/print/revB/bom_print_revB.csv --out runs/print
```

```powershell
.\.venv\Scripts\python.exe -m core.validate analyze --score-a runs/print/A/appliance_print_revA_score.json --score-b runs/print/B/appliance_print_revB_score.json --experts validation/expert_scores.csv --trials validation/timed_trials.csv --truth validation/obstruction_truth.csv --out validation/validation_report.json
```
