# How to use ServiceScope

This guide covers the web page first, then the command line. To see how the score is calculated, read [How it works](HOW_IT_WORKS.md).

## 1. Prepare your files

| File | Needed? | What it is |
|---|---|---|
| CAD assembly | Yes | A STEP file (`.step` or `.stp`) with 3 to 4,000 separate parts, in millimetres |
| Parts list | Recommended | A `.csv` file that says what each part is |
| Service records | Optional | A `.csv` file with real repair times |

If your model is in another CAD format, open it in your CAD program and export it as STEP. Export the whole assembly, not one merged solid.

### Parts list

A correct parts list gives the most reliable result. The names under `instance` must match the part names in the CAD file.

```csv
instance,description,category,material,fastener_type,fastener_size,drive
BATTERY,Battery pack,component,Li-ion,,,
COVER,Top cover,structure,ABS,,,
COVER_SCREW_1,Cover screw,fastener,Steel,screw,M3,Phillips
LABEL,Rating label,other,Paper,adhesive,,
```

| Category | Use it for |
|---|---|
| `component` | Working parts that may need replacing, such as a battery, fan or circuit board. Only these get a score |
| `structure` | Housings, covers and brackets |
| `fastener` | Screws, clips and rivets |
| `other` | Labels, pads, feet and parts soldered to a board |

Always give the battery's material as `Li-ion` if it is a lithium battery. The safety rules depend on it. Other usual spellings, such as `LiPo 3.7V`, also work.

Save the list as CSV, not as an Excel workbook. The tool tells you about parts listed twice with different details and rows that match no part.

### Service records

```csv
part,minutes
BATTERY,11.5
BATTERY,10.8
BATTERY,12.1
```

A component's own repair times replace the estimate once it has at least three records. The middle value (median) is used. Times of zero or less are ignored.

## 2. Start the web page

Install the project first: see [Install](../README.md#install). Then run this from the project folder:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. Your files stay on this computer. Press Ctrl+C in the terminal to stop.

## 3. Upload and analyse

1. Choose the CAD assembly.
2. Add the parts list and service records if you have them.
3. Select **Analyse**.

Small products take a few seconds. Very large ones can take about 2 minutes the first time.

To try it out, use `appliance_revA.step` and `bom_revA.csv` from `assemblies/output/`. The score should be **67.8**.

## 4. Check the unclear parts

If the tool is unsure about any part, it shows a list before scoring.

1. If the suggested type is right, tick **Correct**.
2. If it is wrong, choose the right type from the menu. If you don't know, choose **Not sure**.
3. Check **Base that stays in place**. This is the part that everything else is removed from.
4. Select **Calculate score**.

Suggestions you don't tick are still used, but they lower the confidence.

**Always check the battery and the main components.** If a lithium battery isn't marked as one, its safety rules are not applied.

The tool remembers your answers by shape. Next time, it recognises the same detailed part even under another name. Plain shapes, such as boxes, are only suggested. The answers are saved in `models/learned_parts.json`; delete that file to start again.

## 5. Read the result

| Score | Rating |
|---|---|
| 75 to 100 | Good |
| 50 to 74 | Fair |
| 25 to 49 | Poor |
| Below 25 | Critical |

- **Product score:** the average of the scored components.
- **Analysis confidence:** how complete the CAD data was. It does not say that the score has been proven.
- **Components:** open one to see its lost points, reasons, removal order and suggested improvements.
- **No score:** fewer than half of the components could be analysed, so an average would mislead.

| Button | What it does |
|---|---|
| **Open 3D view** | Shows the product and plays the removal step by step |
| **Edit part list** | Lets you correct part types and score again |
| **Try auto-fix** | Tries moving the blocking parts and saves the best design as a new STEP file. Shown for products with up to 150 parts |
| **PDF report** | Downloads a report to print or share |
| **Text report** | Shows the full details as text |
| **Parts list** | Downloads the part types that were used, as a `.csv` you can reuse |
| **Compare with another version** | Scores a second file and shows both side by side |

Some words in the removal order:

| Word | Meaning |
|---|---|
| unclip | The part is held by a small lip, so it is treated as a snap fit |
| unplug | A cable must be disconnected first |
| tilt, shift first | The part can't come out in a straight line |
| lift out the module | A group of parts comes out together and is opened on the bench |

## 6. Use the command line

One product:

```powershell
.\.venv\Scripts\python.exe -m core.pipeline analyze assemblies/output/appliance_revA.step --bom assemblies/output/bom_revA.csv --out runs/A
```

Then make its PDF report:

```powershell
.\.venv\Scripts\python.exe -m core.pdf_report runs/A
```

Two versions:

```powershell
.\.venv\Scripts\python.exe -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
```

Open `runs/AB/dashboard.html` to see the comparison.

| Option | Use |
|---|---|
| `--fixed NAME` | Choose the part that stays in place |
| `--service FILE.csv` | Use real repair times (one product only) |

## 7. If something goes wrong

| Problem | What to do |
|---|---|
| The file is rejected | Read the reason on the page. The usual cause is a model exported as one merged solid. Export it again as an assembly |
| None of the names in the parts list match | Use the part names from the CAD file under `instance` |
| "... is an Excel workbook" | In Excel, choose Save as > CSV and use that file |
| "The criteria weights add up to ..." | Someone changed `rules/rules.yaml`. The eight weights must add up to 1 |
| "Every direction is blocked by the fixed base" | Choose a different base in the part list. If the housing is drawn as one closed solid, nothing inside it can come out |
| "Parts hold each other in place" | Check for cables. Mark each one as a cable, because the tool treats other parts as rigid |
| The score looks too high | Check that the CAD file contains the screws. Without them, the product looks easier to repair than it is |
| "This file is no longer loaded" | Upload the file again. Only the last few files stay open for editing |

## 8. Check the scores against real repairs

The weights and repair times are engineering estimates. To test them, use the [printable test appliance](../assemblies/print/README.md) and the blank forms in [`validation/`](../validation/README.txt).
