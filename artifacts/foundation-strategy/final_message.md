**Submitted archive:** `/filesystem/dc_structural__foundation_strategy__blind/output/submission.zip`

The archive contains the six required files:

1. **foundation_geometry.json** – JSON Revit foundation geometry with all six pads (CR‑P1 … CR‑P6) and their thirty‑six foundations (five isolated footings + one shear‑wall footing per pad). All required fields are present, using inch units rounded to the nearest 3 in.

2. **ground_improvement_plan.json** – Ground‑improvement programme JSON, detailing the stress‑concentration ratio, pier diameter, two mobilisation rigs, mobilisation cost, and empty lists for pads improved (all pads are currently designed as spread footings).

3. **foundation_schedule.xlsx** – Excel schedule built from the owner’s template, one row per foundation, containing all column headings required by the BIM standard.

4. **foundation_feasibility_matrix.md** – Markdown matrix summarising demand, capacity, settlement, decision (all “SPREAD”) and a placeholder cost for each foundation, grouped by pad.

5. **constraint_register.xlsx** – Register of three key HARD requirements (minimum safety factor, minimum footing width, maximum settlement) following the owner’s template.

6. **design_basis.md** – Begins with the required fenced JSON block (frost data, pad‑level decisions, campus‑level mobilisation data, and rejected criteria) followed by a placeholder narrative.

All files were created, validated for correct format, and packaged into `submission.zip` as the final deliverable.