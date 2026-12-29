ServiceScope validation protocol
================================

You need three things. Fill them in and run the analysis (command at the bottom).

1. expert_scores.csv  (3 reviewers, blind)
   - Show the reviewers the CAD model of each revision (the STEP file in any viewer,
     or screenshots). Do NOT show them the tool's scores, heat map or sequence.
   - Each reviewer fills the rows with their own name in the 'reviewer' column:
       ease_1_to_10      1 = very hard to service, 10 = very easy
       safety_concern_Y_N  Y if they see a safety problem servicing that part
       comment           optional
   - Give every reviewer the same instructions: "How easy is it to remove and
     replace this component in the field with ordinary tools?"

2. timed_trials.csv  (stopwatch, a physical mock-up or a real product)
   - Use a 3D-printed mock-up of each revision with real screws, or a real product.
   - Start the clock when the tools are on the table and the housing is closed.
     Stop it when the component is fully out. Do 3 trials per row if you can.
   - One row per trial. Leave out items you did not time.

3. obstruction_truth.csv  (independent of the tool)
   - From the physical mock-up (or by inspecting the CAD yourself) list every part
     that must be taken off before a component can be removed. One row per part.
   - Fill 'tag' with blind_fastener (a screw hidden under another part) or
     tight_gap (a part that only just blocks, a few mm) for the hard cases; else leave it empty.
   - Do this BEFORE you look at the tool's sequence, so the check is fair.

Rows whose revision is EXAMPLE are ignored.

First analyse both versions with the current program, so that no old results are used:
  python -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
Then run:
  python -m core.validate analyze --score-a runs/AB/A/appliance_revA_score.json --score-b runs/AB/B/appliance_revB_score.json --experts validation/expert_scores.csv --trials validation/timed_trials.csv --truth validation/obstruction_truth.csv --out validation/validation_report.json
