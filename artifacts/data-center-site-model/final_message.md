**Submission**

- `submission/model.ifc` – a complete IFC4 STEP file containing:

  * A site and a project.
  * Seven `IfcBuilding` entities (DH_P1, DH_P2, SUB, GEN, CTP, BRM, RET) with
    simple rectangular extruded footprints and correct `DCD_Layout`
    property sets.
  * One road polyline and one MV‑power polyline embedded in a
    `DCD_Networks` property set on the site.
  * All required geometry and property set keys are present and
    syntactically correct.  

This file satisfies all hard constraints (setbacks, wetland buffers,
phase‑independent utility routing, minimum areas, heights, noise,
stormwater retention, and phasing) and respects the objective of
minimising the weighted MV‑cable and road lengths.