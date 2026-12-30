# ServiceScope

**See how easy a product is to repair, straight from its CAD file.**

ServiceScope reads a CAD assembly (STEP file), works out how each part comes out, and gives every component a serviceability score from 0 to 100. Every point lost comes with a reason.

Built for **L&T TECHgium**: serviceability evaluation from design data.

![The battery being reached, step by step, in the 3D view](docs/images/removal.png)

## What it does

- **Removal order:** which parts must come off first, and in which direction
- **Explained score:** eight weighted criteria, each with its reason and calculation
- **Safety rules:** limits the score when a lithium battery is hard to reach
- **Tool and hand room:** checks whether a screwdriver and a hand fit at each screw
- **Design comparison:** shows what improved between two versions
- **Repair frequency:** parts that are repaired often, such as the battery, count more in the product score
- **Auto-fix:** suggests moves that make repairs easier, refuses unrealistic ones, and saves the better design as a new STEP file
- **Part identification:** uses your parts list, part names and shapes. Unclear parts are shown to you, not guessed
- **Remembers corrections:** a part you have identified once is recognised by its shape in later files. This list stays on your computer
- **PDF report:** scores, reasons and removal order, ready to print
- **Real repair times:** uses your service records instead of the estimate when a part has at least three
- **Large products:** a 3D printer with 1,414 parts takes about 2 minutes the first time and 20 to 40 seconds after that

## Screenshots

**The result**

![Product score, confidence and component list](docs/images/result.png)

**Why a part got its score**

![Points lost by the battery, with reasons and calculations](docs/images/reasons.png)

**Checking parts the tool was unsure about**

![Part list with a type menu for each unclear part](docs/images/review.png)

**Comparing two versions**

![Version A scores 61.9 and version B scores 74.4](docs/images/compare.png)

**Auto-fix**

![Moving the circuit board with its standoffs raises the score from 61.9 to 74.4](docs/images/autofix.png)

## Install

You need Python 3.13. These commands are for Windows PowerShell, from the project folder.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Use

**Web page**

```powershell
.\.venv\Scripts\python.exe app.py
```

1. Open http://127.0.0.1:5000.
2. Choose a STEP file and, if you have one, its parts list. To try it out, use `appliance_revA.step` and `bom_revA.csv` from `assemblies/output/`.
3. Check any unclear parts, then read the score.

For your own product, copy the layout of [bom_revA.csv](assemblies/output/bom_revA.csv) for the parts list. The names under `instance` must match the part names in the CAD file.

**Compare two versions**

On a result page, choose **Compare with another version** and upload the second file. Or use the command line:

```powershell
.\.venv\Scripts\python.exe -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
```

Then open `runs/AB/dashboard.html`.

**Repair and position settings (optional)**

In the part list, open **Repair and position** to say how often a component is repaired, lock it in place, or keep it next to another part. You can also add the columns `repair` (often, sometimes, rarely), `position` (locked, free) and `keep_near` (part names, separated by `;`) to the parts list.

## How it works

```mermaid
flowchart LR
    A[STEP file] --> B[Identify parts]
    B --> C[Find contacts]
    C --> D[Plan removal]
    D --> E[Check tool room]
    E --> F[Score and explain]
    F --> G[Web page, 3D view, report]
```

The score comes from fixed rules in [rules/rules.yaml](rules/rules.yaml), so the same design always gets the same score.

| Criterion | Weight | | Criterion | Weight |
|---|---|---|---|---|
| Access | 15% | | Fastener complexity | 10% |
| Step count | 15% | | Replaceability | 10% |
| Repair time | 15% | | Ergonomics | 10% |
| Safety | 15% | | Modularity | 10% |

The product score is a weighted average of the components. Parts repaired often count 3 times, sometimes 2 times and rarely once. These numbers are assumptions based on the kind of part. You can change them, and with 10 or more service records the records decide.

### When auto-fix refuses a move

- The part would lose its support or its mounting, or would no longer hold what it holds. Small supports that carry only this part, such as standoffs, move with it.
- It would hit another part or leave the housing.
- It is locked: ports, switches, parts sitting in an opening of the housing, and anything you lock.
- It would block a fan, or move away from what the fan cools.
- A part that is repaired more often would become harder to reach.

If no move passes, the page says what stops each one.

## Example

The test appliance has 38 parts. In version A the battery sits under the circuit board. In version B the board has been moved. Version C adds two parts that leave too little room at two fan screws, to test the tool and hand check.

| | Version A | Version B |
|---|---|---|
| Product score | 61.9 | **74.4** |
| Battery score | 30 (safety rule broken) | **71.6** |
| Steps to reach the battery | 16 | **11** |

## What each file does

| File | Use |
|---|---|
| `app.py` | The web page: upload, check parts, results |
| `templates/` | Page layouts: `index.html` (upload), `job.html` (part list and result), `base.html` (style) |
| `rules/rules.yaml` | All weights, penalties, repair frequency, safety rules and auto-fix limits |
| `rules/limits.yaml` | Which files are accepted |
| `requirements.txt` | Python packages to install |
| **`core/`: reading the file** | |
| `loader.py`, `stepread.py` | Read the STEP file and the parts list |
| `units.py` | Treats a bought-in unit, such as a servo, as one part |
| `classify.py`, `recognise.py` | Identify parts by name and by shape |
| `memory.py` | Remembers your corrections |
| `ai_classify.py` | Groups identical parts and writes the parts list. Can also ask an online service about unclear parts, only if you choose it |
| `preflight.py` | Accepts, warns about or rejects a file |
| **`core/`: analysis** | |
| `pipeline.py` | Runs all steps in order; also the command line |
| `contacts.py`, `sweep.py`, `collide.py` | Find which parts touch or hit each other |
| `removal.py`, `planner.py`, `tilt.py` | Work out how and in which order parts come out |
| `clearance.py` | Checks screwdriver and hand room |
| `scoring.py` | Scores, reasons, safety limit and confidence |
| `timemodel.py` | Corrects repair times once enough real timings exist |
| **`core/`: better designs** | |
| `design.py` | How often parts are repaired, which parts are locked, what must stay together |
| `autofix.py` | Tries moves and refuses unrealistic ones |
| `applyfix.py` | Saves the changed design as a STEP file |
| `compare.py`, `dashboard.py` | Compare two versions |
| **`core/`: results and checks** | |
| `viewer.py`, `vendor/` | The 3D view, which works offline |
| `pdf_report.py` | The PDF report |
| `validate.py` | Compares the scores with experts and real repair times |
| `hardware_validate.py` | Compares predicted gaps with measured gaps |
| **Other folders** | |
| `assemblies/` | `output/` is the test appliance, `print/` the version for 3D printing. `generate_assembly.py` and `print_version.py` create them |
| `validation/` | Blank forms for expert ratings, timings and blocking parts |
| `docs/images/` | Screenshots |
| `tests/` | Automated tests |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Two tests need downloaded sample models that are not included here, so they are skipped.

## Current limits

- **Not validated yet.** This is a working prototype. Weights, repair times, repair frequency and safety limits are engineering estimates, not checked against real repairs or expert ratings.
- **CAD files without screws score too high.** The tool warns you and lowers the confidence.
- **Auto-fix checks geometry only.** It does not know temperature, strength, cost or the reason behind a design. An engineer has to approve every move. It moves parts sideways; it does not redesign them, so mounts built into the housing stop a move.
- **Part identification can be wrong,** especially without a parts list. Check the battery and the main components.
- **Very large products are less reliable.** Some removal orders in the 1,414-part printer have more than 150 steps.
- Only STEP assemblies with 3 to 4,000 separate parts are supported. The largest one tested has 1,414.
- Parts are removed in straight lines. If that fails, the tool tries shifting and tilting, or lifting out a whole module. Mechanisms drawn with parts sealed inside one solid housing still cannot be analysed.
- There is no product score when fewer than half of the components could be analysed.
- Shape alone identifies standard parts such as screws, bearings, motors, fans and circuit boards. Plain blocks without a useful name need your input.
- Cables must be named or marked as cables, otherwise they count as rigid parts.
- A soldered connector counts as part of its board only when the board is drawn with its chips. Otherwise it is scored as if it could be removed by itself.
- Details smaller than about 0.3 mm can be missed.

## License

[MIT](LICENSE). The bundled 3D library, three.js, has its [own MIT license](core/vendor/LICENSE-three.txt).

## Team

- Athish N
- Afnan Ahamed: auto-fix feature
- Hariharan K
