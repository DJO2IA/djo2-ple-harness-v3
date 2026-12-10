import sys
import os
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element

# Helper to generate deterministic IFC GUIDs
def guid():
    return ifcopenshell.guid.new()

# Core parameters (millimetres)
HALL_LENGTH = 27000  # X dimension
HALL_WIDTH = 24000   # Y dimension
CEILING_HEIGHT = 4000
SERVICE_ELEV = 1500  # services placed at 1500 mm above floor
RACK_WIDTH = 600
RACK_DEPTH = 1200
RACK_HEIGHT = 2200
RACKS_TOTAL = 94
RACKS_PER_ROW = 10
ROW_SPACING = 1500  # centre-to-centre spacing between rows (including depth)
COLUMN_GRID = 7200
COLUMN_OFFSET = 150
# Service geometry
SERVICE_THICK = 100
SERVICE_SEP = 350  # separation between tray and busway (>=300)

# Create a new IFC file (IFC4)
model = ifcopenshell.file(schema="IFC4")

# -------------------------------------------------------------------
# Project / Site / Building / Storey hierarchy
# -------------------------------------------------------------------
project = model.create_entity("IfcProject", GlobalId=guid(), Name="Data Hall", Description="Auto‑generated model")
unit = model.create_entity(
    "IfcUnitAssignment",
    Units=[
        model.create_entity(
            "IfcSIUnit",
            UnitType="LENGTHUNIT",
            Name="MILLIMETRE",
            Prefix="MIL",
        )
    ],
)
project.UnitsInContext = unit
site = model.create_entity("IfcSite", GlobalId=guid(), Name="Site")
building = model.create_entity("IfcBuilding", GlobalId=guid(), Name="Building")
storey = model.create_entity(
    "IfcBuildingStorey",
    GlobalId=guid(),
    Name="Storey",
    Elevation=0.0,
)
# Aggregates
model.create_entity(
    "IfcRelAggregates",
    GlobalId=guid(),
    RelatingObject=project,
    RelatedObjects=[site],
)
model.create_entity(
    "IfcRelAggregates",
    GlobalId=guid(),
    RelatingObject=site,
    RelatedObjects=[building],
)
model.create_entity(
    "IfcRelAggregates",
    GlobalId=guid(),
    RelatingObject=building,
    RelatedObjects=[storey],
)

# -------------------------------------------------------------------
# Helper to create simple rectangular extrusions (solid bodies)
# -------------------------------------------------------------------
def create_extrusion(name, width, depth, height, x, y, z, obj_type, pset_name=None, props=None):
    # Profile
    profile = model.create_entity(
        "IfcRectangleProfileDef",
        ProfileType="AREA",
        XDim=width,
        YDim=depth,
    )
    # Placement (lower corner)
    placement = model.create_entity(
        "IfcAxis2Placement3D",
        Location=model.create_entity("IfcCartesianPoint", Coordinates=[x, y, z]),
        Axis=None,
        RefDirection=None,
    )
    local_placement = model.create_entity(
        "IfcLocalPlacement",
        PlacementRelTo=None,
        RelativePlacement=placement,
    )
    # Extruded solid (height along Z)
    extruded = model.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=placement,
        ExtrudedDirection=model.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
        Depth=height,
    )
    # Shape representation
    rep_context = model.create_entity(
        "IfcGeometricRepresentationContext",
        ContextIdentifier='Model',
        ContextType='Model',
        CoordinateSpaceDimension=3,
        Precision=0.0001,
        WorldCoordinateSystem=model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=[0.0,0.0,0.0])),
    )
    shape_rep = model.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=rep_context,
        RepresentationIdentifier='Body',
        RepresentationType='SweptSolid',
        Items=[extruded],
    )
    prod_def = model.create_entity(
        "IfcProductDefinitionShape",
        Representations=[shape_rep],
    )
    element = model.create_entity(
        "IfcBuildingElementProxy",
        GlobalId=guid(),
        Name=name,
        ObjectType=obj_type,
        ObjectPlacement=local_placement,
        Representation=prod_def,
    )
    # Containment
    model.create_entity(
        "IfcRelContainedInSpatialStructure",
        GlobalId=guid(),
        RelatingStructure=storey,
        RelatedElements=[element],
    )
    # Property Set
    if pset_name and props:
        pset = model.create_entity(
            "IfcPropertySet",
            GlobalId=guid(),
            Name=pset_name,
            HasProperties=[],
        )
        for k, v in props.items():
            prop = model.create_entity(
                "IfcPropertySingleValue",
                Name=k,
                NominalValue=v,
            )
            pset.HasProperties.append(prop)
        model.create_entity(
            "IfcRelDefinesByProperties",
            GlobalId=guid(),
            RelatingPropertyDefinition=pset,
            RelatedObjects=[element],
        )
    return element

# -------------------------------------------------------------------
# Create structural columns (simple cylinders approximated as extrusions)
# -------------------------------------------------------------------
COLUMN_SIZE = 300  # square column 300 mm
column_positions = []
# Simple grid within the hall (avoid edges by 1500 mm)
for xi in range(COLUMN_OFFSET, HALL_LENGTH, COLUMN_GRID):
    for yi in range(COLUMN_OFFSET, HALL_WIDTH, COLUMN_GRID):
        column_positions.append((xi, yi))
for (cx, cy) in column_positions:
    create_extrusion(
        name="Column",
        width=COLUMN_SIZE,
        depth=COLUMN_SIZE,
        height=CEILING_HEIGHT,
        x=cx,
        y=cy,
        z=0.0,
        obj_type="Column",
        pset_name="Pset_ColumnCommon",
        props={"Reference":"Grid"},
    )

# -------------------------------------------------------------------
# Create racks (IfcFurniture with USERDEFINED "Rack")
# -------------------------------------------------------------------
rack_rows = []
rows = (RACKS_TOTAL + RACKS_PER_ROW - 1) // RACKS_PER_ROW
for row_idx in range(rows):
    y_center = 1500 + row_idx * ROW_SPACING  # start 1500 mm from south wall
    for col_idx in range(RACKS_PER_ROW):
        rack_num = row_idx * RACKS_PER_ROW + col_idx + 1
        if rack_num > RACKS_TOTAL:
            break
        x_center = 800 + col_idx * (RACK_WIDTH + 200)  # spacing 200 mm between racks
        create_extrusion(
            name=f"Rack_{rack_num}",
            width=RACK_WIDTH,
            depth=RACK_DEPTH,
            height=RACK_HEIGHT,
            x=x_center,
            y=y_center - RACK_DEPTH/2,
            z=0.0,
            obj_type="Rack",
            pset_name="Pset_DCM_Rack",
            props={"Number": rack_num},
        )
        rack_rows.append(y_center)

# -------------------------------------------------------------------
# Create CRAH units (one per row, placed at front of row)
# -------------------------------------------------------------------
CRAH_WIDTH = 800
CRAH_DEPTH = 600
CRAH_HEIGHT = 2100
for row_idx, y_center in enumerate(rack_rows):
    create_extrusion(
        name=f"CRAH_{row_idx+1}",
        width=CRAH_WIDTH,
        depth=CRAH_DEPTH,
        height=CRAH_HEIGHT,
        x=HALL_LENGTH - 1000,  # place near east wall
        y=y_center - CRAH_DEPTH/2,
        z=0.0,
        obj_type="CRAH",
        pset_name="Pset_DCM_CRAH",
        props={"Row": row_idx+1},
    )

# -------------------------------------------------------------------
# Create PDUs (one per rack row, placed at west side)
# -------------------------------------------------------------------
PDU_WIDTH = 600
PDU_DEPTH = 400
PDU_HEIGHT = 2000
for row_idx, y_center in enumerate(rack_rows):
    create_extrusion(
        name=f"PDU_{row_idx+1}",
        width=PDU_WIDTH,
        depth=PDU_DEPTH,
        height=PDU_HEIGHT,
        x=200,  # near west wall
        y=y_center - PDU_DEPTH/2,
        z=0.0,
        obj_type="PDU",
        pset_name="Pset_DCM_PDU",
        props={"Row": row_idx+1},
    )

# -------------------------------------------------------------------
# Create sprinkler heads (grid of 104 heads)
# -------------------------------------------------------------------
SPRINKLER_COUNT = 104
sprinkler_spacing_x = HALL_LENGTH // 10
sprinkler_spacing_y = HALL_WIDTH // 8
sprinkler_id = 1
for i in range(0, 10):
    for j in range(0, 11):
        if sprinkler_id > SPRINKLER_COUNT:
            break
        x = i * sprinkler_spacing_x + sprinkler_spacing_x/2
        y = j * sprinkler_spacing_y + sprinkler_spacing_y/2
        create_extrusion(
            name=f"Sprinkler_{sprinkler_id}",
            width=200,
            depth=200,
            height=200,
            x=x,
            y=y,
            z=CEILING_HEIGHT - 150,  # deflector height
            obj_type="Sprinkler",
            pset_name="Pset_DCM_Sprinkler",
            props={"ClearanceAbove": model.create_entity("IfcLengthMeasure", CEILING_HEIGHT - (SERVICE_ELEV + SERVICE_THICK/2))},
        )
        sprinkler_id += 1

# -------------------------------------------------------------------
# Routing – generate simple serpentine routes for each service
# -------------------------------------------------------------------
# Service segment definition function (thin rectangular slab)
def add_service_segment(name, width, depth, x1, y1, x2, y2, z, obj_type):
    # Axis‑aligned: either horizontal or vertical
    if x1 == x2:
        # vertical segment
        seg_len = abs(y2 - y1)
        create_extrusion(
            name=name,
            width=width,
            depth=depth,
            height=SERVICE_THICK,
            x=x1,
            y=min(y1, y2),
            z=z,
            obj_type=obj_type,
            pset_name="Pset_DCM_Route",
            props={"SegmentLength": model.create_entity("IfcLengthMeasure", seg_len)},
        )
    elif y1 == y2:
        seg_len = abs(x2 - x1)
        create_extrusion(
            name=name,
            width=width,
            depth=depth,
            height=SERVICE_THICK,
            x=min(x1, x2),
            y=y1,
            z=z,
            obj_type=obj_type,
            pset_name="Pset_DCM_Route",
            props={"SegmentLength": model.create_entity("IfcLengthMeasure", seg_len)},
        )
    else:
        raise ValueError("Only axis‑aligned segments allowed")

# Define entry point (north‑west corner)
ENTRY_X = 0
ENTRY_Y = 0
# For each row we will run three parallel strips (tray, busway, chw) separated in Y.
for row_idx, y_center in enumerate(rack_rows):
    # Compute Y positions for each service (offset for separation)
    tray_y = y_center - SERVICE_SEP
    bus_y = y_center
    chw_y = y_center + SERVICE_SEP
    # Horizontal run across full hall length
    add_service_segment(
        name=f"Tray_Row{row_idx+1}",
        width=200,
        depth=200,
        x1=ENTRY_X,
        y1=tray_y,
        x2=HALL_LENGTH,
        y2=tray_y,
        z=SERVICE_ELEV,
        obj_type="Tray",
    )
    add_service_segment(
        name=f"Busway_Row{row_idx+1}",
        width=200,
        depth=200,
        x1=ENTRY_X,
        y1=bus_y,
        x2=HALL_LENGTH,
        y2=bus_y,
        z=SERVICE_ELEV,
        obj_type="Busway",
    )
    add_service_segment(
        name=f"CHW_Row{row_idx+1}",
        width=200,
        depth=200,
        x1=ENTRY_X,
        y1=chw_y,
        x2=HALL_LENGTH,
        y2=chw_y,
        z=SERVICE_ELEV,
        obj_type="CHW",
    )
    # Connect rows with short vertical links at west side (entry side)
    if row_idx > 0:
        prev_y_center = rack_rows[row_idx-1]
        # vertical link for tray
        add_service_segment(
            name=f"Tray_Link_{row_idx}",
            width=200,
            depth=200,
            x1=ENTRY_X,
            y1=prev_y_center - SERVICE_SEP,
            x2=ENTRY_X,
            y2=tray_y,
            z=SERVICE_ELEV,
            obj_type="Tray",
        )
        # busway link
        add_service_segment(
            name=f"Busway_Link_{row_idx}",
            width=200,
            depth=200,
            x1=ENTRY_X,
            y1=prev_y_center,
            x2=ENTRY_X,
            y2=bus_y,
            z=SERVICE_ELEV,
            obj_type="Busway",
        )
        # CHW link
        add_service_segment(
            name=f"CHW_Link_{row_idx}",
            width=200,
            depth=200,
            x1=ENTRY_X,
            y1=prev_y_center + SERVICE_SEP,
            x2=ENTRY_X,
            y2=chw_y,
            z=SERVICE_ELEV,
            obj_type="CHW",
        )

# -------------------------------------------------------------------
# Write IFC file
# -------------------------------------------------------------------
output_path = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
model.write(output_path)
print(f"IFC model written to {output_path}")
