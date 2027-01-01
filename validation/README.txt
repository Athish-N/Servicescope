ServiceScope validation protocol
================================

THE EASY WAY: the web page
   1. Analyse version A, then version B with "Compare with another version".
   2. On the result of version B press "Start validation test". This freezes the predictions together with the
      fingerprints of the program, the rules, the CAD files and the parts lists. Send the fingerprint to your mentor.
   3. Let people use the four forms: rate, blocking parts, checklist by hand, time a video. None of them shows a prediction.
   4. The page of the test shows what may be claimed. With too little data it makes no claim.
   Everything is kept in the folder "studies". One person needs one name and answers once per component.
   Two versions of one product count as one product: the appliance has 6 different components, which is NOT enough for the
   ranking. Use 3 different products with at least 10 different components together: analyse each, open "Validation tests",
   tick one result per product and freeze them together. A changed copy of the appliance is not a different product.
   Needed people: 3 experts who rate, and one person outside the team who ticks the blocking parts. As soon as an outsider's
   list exists, only outsiders' lists count.

THE SAME WITH FILES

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
     Stop it when the component is fully out. Do 3 trials per component.
   - Time the removal only, not the reassembly. Practise the order once before the first trial.
   - One row per trial. Leave out items you did not time.
   - Record every attempt, also a bad one:
       experience   first = never taken this component out before, practised = has done it. First attempts are kept but not
                    compared, because the estimate is for someone who knows the product
       order        1, 2, 3 ... in the order this person worked (the web page counts it)
       errors       wrong moves: dropped screw, wrong part, wrong tool
       damage       what broke, empty if nothing did
       video        link or file name

3. obstruction_truth.csv  (independent of the tool)
   - From the physical mock-up (or by inspecting the CAD yourself) list every part
     that must be taken off before a component can be removed. One row per part.
   - Fill 'tag' with blind_fastener (a screw hidden under another part) or
     tight_gap (a part that only just blocks, a few mm) for the hard cases; else leave it empty.
   - Do this BEFORE you look at the tool's sequence, so the check is fair. Column 'outsider': Y if this person is not in the team.

A verdict needs at least 10 different components rated by 3 reviewers, 6 different components timed 3 times each and 10 listed
parts. These minimums are the team's own choice. With less the report says TOO LITTLE DATA.
Rows whose revision is EXAMPLE are ignored.
Do not fit the times (core.timemodel, core.access) on the product that proves the accuracy. The fit writes down which files it
has seen, and a test on the same product is then shown as NOT A TEST.

4. repeatability  (two people, the same CAD file)
   - Each person starts from the CAD file alone, checks the part list and calculates the score. They do not talk to each other.
   - The second person uses another computer, or an own parts list with:
       python -m core.pipeline analyze FILE.step --bom SECOND.csv --no-memory --out runs/SECOND
   - Compare: python -m core.repro runs/FIRST runs/SECOND

REHEARSAL
   python -m core.study rehearse runs/AB/A+runs/AB/B runs/P2 runs/P3 --out rehearsal/one
   fills every form with invented people and numbers, to see that everything works. Every verdict says FAKE DATA. A real test
   refuses fake names and a rehearsal refuses real ones. Never quote a figure from it.

First analyse both versions with the current program, so that no old results are used:
  python -m core.pipeline compare assemblies/output/appliance_revA.step assemblies/output/appliance_revB.step --bom-a assemblies/output/bom_revA.csv --bom-b assemblies/output/bom_revB.csv --out runs/AB
Then run:
  python -m core.validate analyze --score-a runs/AB/A/appliance_revA_score.json --score-b runs/AB/B/appliance_revB_score.json --experts validation/expert_scores.csv --trials validation/timed_trials.csv --truth validation/obstruction_truth.csv --out validation/validation_report.json
