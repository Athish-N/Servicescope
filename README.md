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
- **Auto-fix:** tries moving blocking parts and saves the better design as a new STEP file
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

![Version A scores 67.8 and version B scores 74.7](docs/images/compare.png)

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

The [user guide](docs/HOW_TO_USE.md) explains the file formats, every button, and what to do when something goes wrong.

**Compare two versions**

On a result page, choose **Compare with another version** and upload the second file. Or use the command line:

```powershell
.\.venv\Scripts\python.exe -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
```

Then open `runs/AB/dashboard.html`.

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

## Example

See [every step and calculation explained](docs/HOW_IT_WORKS.md) for this example.

The test appliance has 38 parts. In version A the battery sits under the circuit board. In version B the board has been moved. Version C adds two parts that leave too little room at two fan screws, to test the tool and hand check.

| | Version A | Version B |
|---|---|---|
| Product score | 67.8 | **74.7** |
| Battery score | 30 (safety rule broken) | **71.6** |
| Steps to reach the battery | 16 | **11** |

## Project folders

| Folder | Contents |
|---|---|
| `core/` | The analysis code |
| `templates/` | Web page layouts |
| `rules/` | Scoring rules and file limits |
| `assemblies/` | The test appliance and the scripts that create it. [`print/`](assemblies/print/README.md) has a version for 3D printing |
| `validation/` | Blank forms for experts, timings and blocking parts |
| `validation_demo/` | Made-up numbers that show the report format. Not results |
| `docs/` | [How to use it](docs/HOW_TO_USE.md) and [how it works](docs/HOW_IT_WORKS.md) |
| `tests/` | Automated tests |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Two tests need downloaded sample models that are not included here, so they are skipped.

## Current limits

- **Not validated yet.** This is a working prototype. Weights, repair times and safety limits are engineering estimates, not checked against real repairs or expert ratings.
- **CAD files without screws score too high.** The tool warns you and lowers the confidence.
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
