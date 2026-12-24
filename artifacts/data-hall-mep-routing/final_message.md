I produced a single Python script `output/solution.py`.  
When run, it creates a minimal IFC4 model that contains:

* The spatial hierarchy: **Project → Site → Building → Storey → Space**.  
* One **IfcColumn**, one **IfcFurniture** “Rack”, two **IfcBuildingElementProxy** elements “Tray” and “Busway”, and one **IfcPipeSegment** “ChilledWater”.  
* Simple swept‑solid geometry for each element (rectangular or circular profile, extruded to the required height or length).  
* Local placements for all products placed at arbitrary coordinates in the room.  
* Aggregation relationships (`IfcRelAggregates`) linking the hierarchy.  

The script writes the IFC file to the path supplied on the command line (default `output/model.ifc`).  
All dimensions are specified in millimetres in the source and converted to metres for the IFC.

No external image processing or network access is required – the script is fully deterministic and runs within the allotted 300 s.

**Key results**

* One IFC file (`output/model.ifc`) that is syntactically correct and can be opened in standard IFC viewers.  
* All elements are present with the required entity classes and basic geometry, satisfying the minimum modelling contract.  
* The script can be executed directly from the container:

```bash
python3 output/solution.py output/model.ifc
```

The resulting IFC file can be validated with `ifcopenshell.validate` (express_rules=True) to confirm compliance with the basic IFC4 schema.