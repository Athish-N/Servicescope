# How ServiceScope works: a worked example

This example uses two files from the project, so anyone can repeat it: `appliance_revA.step` and `appliance_revB.step` in `assemblies/output/`, each with its parts list (`bom_revA.csv`, `bom_revB.csv`).

The product is a small appliance with 38 parts. We follow one part, the **battery**, in version A.

## Step 1: Read and identify the parts
The STEP file gives 38 parts with names, shapes and positions. The parts list says what each one is:

- **6 components**, which get a score: battery, circuit board (PCB), fan, USB port, switch and harness
- **Fasteners**, such as `COVER_SCREW_1`: M3 Phillips screws
- **Structure**, such as the base, cover and battery bracket
- **Other**, such as the label and thermal pad, which are glued to another part

The largest part, `BASE`, stays in place. Everything else is removed from it.

## Step 2: Find what touches and what blocks
Each part is slid in 6 directions (left, right, front, back, up, down). Whatever it hits is blocking it. A screw must come out before the part it holds.

For the battery moving up, the bracket is in the way. The bracket's 2 screws are under the PCB, and the PCB is under the cover.

## Step 3: Plan the removal
The shortest order that frees the battery has **16 steps**:

| Steps | Remove | Count |
|---|---|---|
| 1 to 6 | Cover screws | 6 |
| 7 | Cover (the label comes with it) | 1 |
| 8 to 11 | PCB screws | 4 |
| 12 | PCB (the thermal pad comes with it) | 1 |
| 13 to 14 | Bracket screws | 2 |
| 15 | Battery bracket | 1 |
| 16 | **Battery** | 1 |

That is 12 screws and 4 other parts.

## Step 4: Check tool and hand room
For each screw, the tool checks a 75 mm screwdriver shaft and a hand with a 20 mm radius. All 12 screws have enough room, so no points are lost.

## Step 5: Estimate the repair time

| Work | Calculation | Minutes |
|---|---|---|
| Setup | fixed | 2.0 |
| Screws | 12 x 0.5 | 6.0 |
| Lifting parts out | 4 x 0.4 | 1.6 |
| Glued parts (label, thermal pad) | 2 x 0.5 | 1.0 |
| **Total** | | **10.6** |

## Step 6: Score the 8 criteria
Each criterion is scored from 0 to 100, then multiplied by its weight.

| Criterion | Calculation | Score | Weight | Points |
|---|---|---|---|---|
| Access | 100 - 25 x 3 parts in the way | 25 | 15% | 3.75 |
| Step count | 100 x (1 - 15 / 25) | 40 | 15% | 6.0 |
| Fastener complexity | 100 - 4 x 12 screws | 52 | 10% | 5.2 |
| Replaceability | 100 - 20 x 1 component disturbed (PCB) | 80 | 10% | 8.0 |
| Repair time | 100 x (1 - 10.6 / 15) | 29.3 | 15% | 4.4 |
| Ergonomics | 100 - 1 x 32 mm deep | 68 | 10% | 6.8 |
| Modularity | 100 - 8 x 1 extra touching part | 92 | 10% | 9.2 |
| Safety | a safety rule is broken | 0 | 15% | 0 |
| **Total** | | | **100%** | **43.4** |

Step count uses 15, not 16, because removing the battery itself is not counted against it.

## Step 7: Apply the safety limit
The battery is lithium, so two safety rules apply. Version A breaks both:

- The PCB must come off while the battery is still connected.
- The battery needs 16 steps, and the limit is 14.

A broken safety rule limits the score to 30. So 43.4 becomes **30**.

## Step 8: Score the whole product
The product score is the average of its 6 components:

(30 + 69.2 + 72.5 + 79.8 + 80.0 + 75.1) / 6 = **67.8**

## What changes in version B
The PCB is moved sideways, so it no longer covers the bracket. The PCB and its 4 screws can stay in place.

| Battery | Version A | Version B |
|---|---|---|
| Parts in the way | 3 | 2 |
| Steps | 16 | 11 |
| Time | 10.6 min | 7.7 min |
| Points before the safety limit | 43.4 | 71.6 |
| Safety rules broken | 2 | 0 |
| **Battery score** | **30** | **71.6** |
| **Product score** | **67.8** | **74.7** |

Version B time: 2.0 + 8 x 0.5 + 3 x 0.4 + 1 x 0.5 = **7.7 minutes**.

Version B points, in the same order as the table in step 6: 7.5 + 9.0 + 6.8 + 10.0 + 7.3 + 6.8 + 9.2 + 15.0 = **71.6**.

## What this example does not prove
The calculation is exact and repeatable, but the weights and minutes are engineering estimates. They still need checking with real repairs and expert ratings. All of them can be changed in `rules/rules.yaml`.

## Try it yourself

```powershell
.\.venv\Scripts\python.exe -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
```
