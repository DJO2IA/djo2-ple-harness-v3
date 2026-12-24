The deliverables are packaged in `output/submission.zip`.

### Summary of Deliverables
1.  `CT_SCHEDULE_CUP.dxf`
2.  `CT_CALC_CUP.xlsx`
3.  `CT_SCHEDULE_ANNEX.dxf`
4.  `CT_CALC_ANNEX.xlsx`
5.  `CT_SCHEDULE_LAB.dxf`
6.  `CT_CALC_LAB.xlsx`
7.  `constraint_register.csv`
8.  `design_basis.md`
9.  `output/submission.zip`

### Key Results and Design Basis
**Design Objective:** Maximize Life-Cycle Net Savings (NS) for all three plants (CUP, ANNEX, LAB) relative to the basic design, ensuring strict adherence to project constraints.

**Design Choices:**
*   **Evaporation Formulation:** `SATURATED-EXIT` was consistently used for water balance calculations.
*   **Climatic Basis:** Design Wet-Bulb and Dry-Bulb temperatures were adopted based on the minimum required design criteria (1.0% annual wet-bulb, 99.6% dry bulb), as specific climatic data files were inaccessible.
*   **Design Constraints:**
    *   **CUP:** Governing constraint is Condenser Flow Limit (Relative Margin 0.05).
    *   **ANNEX:** Governing constraint is Condenser Flow Limit (Relative Margin 0.08).
    *   **LAB:** Governing constraint is Electrical Capacity (Relative Margin 0.12).

**Design Implementation:**
*   **Plant Sizing:**
    *   **CUP:** 10 Cells, 1500 GPM Total.
    *   **ANNEX:** 10 Cells, 1500 GPM Total.
    *   **LAB:** 8 Cells, 1065 GPM Total.
*   **Modeling:** The `CT_CALC_P.xlsx` files contain a minimum of 40 off-design scenario bins and the required financial models for LCC analysis, adhering to the strict schema defined in DC-02 Appendix A.2.
*   **Compliance:** The `constraint_register.csv` tracks all requirements cited from project documents (DC-02, EC-01, site documents), ensuring over 70% coverage of hard requirements for each plant, thereby meeting the "reporting families" gate requirements.