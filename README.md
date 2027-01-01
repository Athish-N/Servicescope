# ServiceScope

**See how easy a product is to repair, straight from its CAD file.**

ServiceScope reads a CAD assembly (STEP file), works out how each part comes out, and gives every component a serviceability score from 0 to 100. Every point lost comes with a reason.

Built for **L&T TECHgium**: serviceability evaluation from design data.

![The battery being reached, step by step, in the 3D view](docs/images/removal.png)

## What it does

- **Removal order:** which parts must come off first, and in which direction
- **Explained score:** eight weighted criteria, each with its reason and calculation
- **Safety PASS or FAIL:** a rule for lithium batteries, see [Safety rules](#safety-rules)
- **Tool and hand room:** checks whether a screwdriver and a hand fit at each screw
- **Battery check:** can the user replace the battery? Yes, no or unknown, following EU 2023/1542, Article 11. A design pre-check, not a compliance test
- **Design comparison:** shows what improved between two versions
- **Repair frequency:** parts that are repaired often, such as the battery, count more in the product score
- **Auto-fix:** suggests design changes that make repairs quicker, gives each a verdict, follows your constraints, and saves the changed design as a new STEP file with a change list
- **Part identification:** uses your parts list, part names and shapes. Unclear parts are shown to you, not guessed
- **Remembers corrections:** a part you have identified once is recognised by its shape in later files. This list stays on your computer
- **Validation test:** freezes the predictions with file fingerprints, then compares them with blind ratings, observed blocking parts and video timings. With too little data it makes no claim. Several products can be tested together
- **Honest about the file:** names empty screw holes, housings drawn as one closed solid, and parts that bend, spring or are glued
- **PDF report:** scores, reasons and removal order, ready to print
- **Real repair times:** shows your service records beside the estimate when a part has at least three
- **Large products:** a 3D printer with 1,414 parts takes a few minutes the first time and 20 seconds to 2 minutes after that, depending on the computer

## Screenshots

**The result**

![Product score, confidence and component list](docs/images/result.png)

**Why a part got its score**

![Points lost by the battery, with reasons and calculations](docs/images/reasons.png)

**Checking parts the tool was unsure about**

![Part list with a type menu for each unclear part](docs/images/review.png)

**Comparing two versions**

![Version A scores 82.5 and version B scores 84.4](docs/images/compare.png)

**Auto-fix**

![Possible changes to version A, each with its verdict, time saved and new score](docs/images/autofix.png)

## Install

On a Windows PC, download the project and double-click `start.bat`, or run this in the project folder:

```powershell
.\start.bat
```

The first time it sets everything up, which needs the internet and about 2 GB. After that it only starts the program and opens the page. It needs 64-bit Python 3.13 and offers to install it if it is missing.

## Use

**Web page**

1. Run `start.bat`. The page is at http://127.0.0.1:5000.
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

**Test the predictions**

On a result page, choose **Start validation test**. The predictions are frozen together with SHA-256 fingerprints of the program, the rules, everything learned from earlier timings, the CAD file and the parts list. Then people fill in four forms that never show a prediction:

| Form | What it gives |
|---|---|
| Rate the components | Rank correlation with the experts, with a 95% interval, and how far they agree with each other |
| Blocking parts | How many of the parts that must come off were found (recall), and how many named parts were right (precision) |
| Checklist by hand | The simple method the tool has to beat |
| Time a video | Time error, and predicted against measured saving between two versions. Keeps person, experience, order, steps, errors and damage; first attempts are not compared. The video stays in your browser and is never uploaded |

A claim needs at least 10 different components rated by 3 people, 6 different components timed 3 times, or 10 blocking parts. Two versions of one product count once, so use three products: tick them on the **Validation tests** page and freeze them together. These minimums are the team's own choice. Below them the page says TOO LITTLE DATA. The page also shows MAPE, bias, Bland-Altman limits, R2, ICC and how well simpler methods do: step count, checklist by hand and plain eDiM times. A product that was used to fit the times is marked NOT A TEST. The method is described in [validation/README.txt](validation/README.txt).

**Two more checks from the command line**

Two people prepare the same CAD file independently, and the results are compared:

```powershell
.\.venv\Scripts\python.exe -m core.repro runs/FIRST runs/SECOND
```

Parts are identified with all names hidden and compared with a parts list made by a person. It lists precision, recall and every safety error:

```powershell
.\.venv\Scripts\python.exe -m core.identify assemblies/output/appliance_revA.step=assemblies/output/bom_revA.csv
```

**Saved results** stay on your computer until you delete them on the **Saved results** page. Only uploads that never got a result are removed by themselves, after a day.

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
| Handling | 15% | | Replaceability | 10% |
| Fastener time | 15% | | Ergonomics | 10% |
| Safety | 15% | | Modularity | 10% |

Each criterion measures something different: the number of screws counts once, in the fastener time. Every result lists which measurement feeds which criterion. Handling means turning, unplugging, unclipping and tilting. Ergonomics is the room for a hand around the part and for tool and hand at each screw.

**Removal time** adds up small standard tasks in seconds, following the eDiM method, with values as printed in [this open article](https://doi.org/10.1007/s13243-023-00124-1). Rivets, nuts, glue and tilting have no published value here and are marked as team assumptions. Only the work on fasteners is scored, against a limit you can set (180 seconds for small appliances, a team assumption). The time is shown as a range, because the real error is not known until people have timed it. Reassembly is shown separately and never scored.

**Every result also shows** safety PASS or FAIL, how much the score changes when any of its numbers changes by 50% or a rule is switched off, the source of every number, and a view aligned with Regulation (EU) 2023/1669 (not a certification; that regulation covers smartphones and tablets only).

### Safety rules

A lithium battery fails when another component has to come off, or comes out in one piece with it, while the battery is still connected.

Many steps are not a hazard: more than 14 give a service-depth warning and cost no points.

It counts as connected until every plug of it in the CAD file is pulled, and until the end when no plug is drawn. A battery whose material is missing or unknown counts as lithium.

A battery that fails gets 0 points for safety and at most 30 in total. The battery and the product are then rated **FAIL (safety)**, whatever the product score is.

The rule is a team assumption, not taken from a standard.

### Not reliable

The rating is **Not reliable** when screws are probably missing in the file or the product is outside the range of the published times. The score is then only for orientation.

### Product score

The product score is limited to 49 ("Poor") when a part that is repaired often has no way out, or only by breaking a rivet or a glued joint. The result says which part.

The product score is a weighted average of the components. Parts repaired often count 3 times, sometimes 2 times and rarely once. These numbers are assumptions based on the kind of part. You can change them, and with 10 or more service records the records decide.

### What auto-fix tries

- Move a part together with its mounts
- Fewer screws
- One screw type, so no second tool is needed
- Snap fits instead of screws
- An access hatch, or a hatch on another side so the part comes out a different way

After each change the geometry is rebuilt and collisions, support, screw engagement, wall thickness, driver room, reassembly, constraints, removal order, safety and score are checked again. The list is sorted by time saved per drawing that has to change.

| Verdict | Meaning |
|---|---|
| Feasible | Everything needed is stated and passes |
| Feasible with modifications | It passes, but something must be altered in CAD, such as screw holes |
| Needs engineering verification | It passes, but something needed was not stated |
| Infeasible | A check fails. The page says which one |

Strength, heat, electrical safety, cost and manufacturability are never calculated. A change stays at "Needs engineering verification" until an engineer has confirmed them by name.

Use the **Constraints** button to state what the CAD file does not say: fixed parts, mounts, cable lengths, slack, bends and routes, thermal contacts, ports, keep-out zones, and what an engineer has confirmed. They are saved in `constraints.yaml`.

### When auto-fix refuses a move

- The part would lose its support or its mounting, or would no longer hold what it holds. Small supports that carry only this part, such as standoffs, move with it.
- It would hit another part or leave the housing.
- It is locked: ports, switches, parts sitting in an opening of the housing, and anything you lock.
- It would block a fan, or move away from what the fan cools.
- A part that is repaired more often would become harder to reach.

If no move passes, the page says what stops each one.

## Example

The test appliance has 41 parts. In version A the battery sits under the circuit board. In version B the board has been moved. Version C adds two parts that leave too little room at two fan screws, to test the tool and hand check.

| | Version A | Version B |
|---|---|---|
| Product score | 82.5 | **84.4** |
| Rating | Good | **Good** |
| Battery score | 76.8 | **82.9** |
| Time to take the battery out | 103 s | **76 s** |
| Steps to take the battery out | 17 (service-depth warning) | **12** |

The scores are close. The gain is in the time and the steps for the battery.

## What each file does

| File | Use |
|---|---|
| `start.bat` | Installs the program the first time and starts it |
| `app.py` | The web page: upload, check parts, results, validation |
| `templates/` | Page layouts: `index.html` (upload), `job.html` (part list and result), `constraints.html`, `results.html` (saved results), `limits.html`, `study.html` and `study_form.html` (validation), `message.html`, `base.html` (style) |
| `rules/rules.yaml` | All weights, penalties, repair frequency, safety rules and auto-fix limits |
| `rules/limits.yaml` | Which files are accepted |
| `requirements.txt` | Python packages to install |
| **`core/`: reading the file** | |
| `loader.py`, `stepread.py` | Read the STEP file and the parts list |
| `frame.py` | Lines the model up with the axes when it is turned in the file |
| `units.py` | Treats a bought-in unit, such as a servo, as one part |
| `classify.py`, `recognise.py` | Identify parts by name and by shape |
| `memory.py` | Remembers your corrections |
| `soft.py` | Finds cables, snap fits, glue, solder, springs and rubber, and says how each is treated |
| `unfamiliar.py` | Finds empty screw holes and housings drawn as one closed solid, and explains a missing score |
| `ai_classify.py` | Groups identical parts and writes the parts list. Can also ask an online service about unclear parts, only if you choose it. Never tested on the real service, so nothing is claimed for it |
| `preflight.py` | Accepts, warns about or rejects a file |
| **`core/`: analysis** | |
| `pipeline.py` | Runs all steps in order; also the command line |
| `contacts.py`, `sweep.py`, `collide.py` | Find which parts touch or hit each other |
| `removal.py`, `planner.py`, `tilt.py` | Work out how and in which order parts come out |
| `clearance.py` | Checks screwdriver and hand room at screws, and finger room at clips, plugs and components |
| `scoring.py` | Scores, reasons, safety limit and confidence |
| `edim.py` | Adds up the removal time from standard task times |
| `access.py` | Measures how hard the fasteners are to reach. Adds no seconds until real timings prove that it helps |
| `standards.py` | The view aligned with Regulation (EU) 2023/1669 |
| `cancel.py` | Lets the web page stop a long analysis |
| `battery.py` | Can the user replace the battery? |
| `sensitivity.py` | How much the result depends on each number, and which one matters most |
| `timemodel.py` | Calibrates or corrects the times once enough real timings exist |
| **`core/`: better designs** | |
| `design.py` | How often parts are repaired, which parts are locked, what must stay together |
| `autofix.py` | Tries moves and refuses unrealistic ones |
| `fixes.py` | The other kinds of change, the verdicts and the ranking |
| `checks.py` | Screw engagement, wall thickness, driver room and reassembly after a change |
| `constraints.py` | Reads and checks `constraints.yaml` |
| `applyfix.py` | Saves the changed design as a STEP file |
| `compare.py`, `dashboard.py` | Compare two versions |
| **`core/`: results and checks** | |
| `viewer.py`, `vendor/` | The 3D view, which works offline |
| `pdf_report.py` | The PDF report |
| `study.py` | Freezes predictions and keeps the filled-in forms |
| `validate.py` | The statistics: compares predictions with experts, timings and observed parts |
| `identify.py` | Identification with hidden names against a person's parts list |
| `repro.py` | Compares two people's preparation of the same CAD file |
| `profile.py` | Time and memory per file |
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

There are 403 tests. Eighteen of them need downloaded sample models or guides that are not included here, so they are skipped.

## Current limits

The page **Limits** in the program says for every result whether it is only implemented, checked on geometry, or validated by trial. Nothing is validated by trial yet.

- **Not validated yet.** The tools for a validation test are ready, but no expert, stopwatch or real repair has been used so far. This is a working prototype. Weights, repair frequency and safety limits are team assumptions. The task times are published for small products up to 4 kg and screws up to M6, but have not been checked on these products, and the range around a time is an assumption too; outside that range the result shows a warning.
- **CAD files without screws score too high.** The tool names empty screw holes and parts that nothing holds, and rates the result Not reliable.
- **Finger room is a hint only.** Its sizes are assumptions, so it costs no points. Cables in the way of a tool are reported, not scored.
- **Auto-fix checks geometry only.** It does not know temperature, strength, cost or the reason behind a design. An engineer has to approve every change. Hatches and snap fits are drawn as simple placeholders that have to be designed properly.
- **Part identification can be wrong,** especially without a parts list. Check the battery and the main components.
- **Very large products are less reliable.** Some removal orders in the 1,414-part printer have more than 150 steps.
- Only STEP assemblies with 3 to 4,000 separate parts are supported. The largest one tested has 1,414.
- Parts are removed in straight lines. If that fails, the tool tries shifting and tilting, or lifting out a whole module. Parts sealed inside a housing drawn as one solid cannot be analysed. The tool names the housing; draw its halves as separate parts.
- There is no product score when fewer than half of the components could be analysed, or when a named part of the file could not be read.
- Shape alone identifies standard parts such as screws, bearings, motors, fans and circuit boards. Plain blocks without a useful name need your input.
- Rubber and springs are treated as rigid, with a note. The force of plugs, snap fits and glue is not known.
- A large file can need more than 2 GB of memory.
- Cables must be named or marked as cables, otherwise they count as rigid parts.
- Draw the battery's plug, socket and wires. Without them the result says that unplugging is missing.
- A soldered connector counts as part of its board only when the board is drawn with its chips. Otherwise it is scored as if it could be removed by itself.
- Details smaller than about 0.3 mm can be missed.

## License

[MIT](LICENSE). The bundled 3D library, three.js, has its [own MIT license](core/vendor/LICENSE-three.txt).

## Team

- Athish N
- Afnan Ahamed: auto-fix feature
- Hariharan K
