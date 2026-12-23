import sys, os, uuid
import ifcopenshell

# Create IFC file
ifc = ifcopenshell.file()

# Geometric representation context
ctx = ifc.create_entity(
    "IfcGeometricRepresentationContext",
    ContextIdentifier="Body",
    ContextType="Model",
    Precision=0.001,
    WorldCoordinateSystem=ifc.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc.create_entity("IfcCartesianPoint", [0.0,0.0,0.0]),
        Axis=ifc.create_entity("IfcDirection", [0.0,0.0,1.0]),
        RefDirection=ifc.create_entity("IfcDirection", [1.0,0.0,0.0])
    )
)

# Project
project = ifc.create_entity(
    "IfcProject",
    GlobalId=uuid.uuid4().hex[:32],
    Name="DataHallProject",
    RepresentationContexts=[ctx]
)

# Site
site = ifc.create_entity(
    "IfcSite",
    GlobalId=uuid.uuid4().hex[:32],
    Name="DataHallSite",
    ObjectPlacement=ifc.create_entity(
        "IfcLocalPlacement",
        PlacementRelTo=None,
        RelativePlacement=ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=ifc.create_entity("IfcCartesianPoint", [0.0,0.0,0.0])
        )
    ),
    Representation=None
)

# Building
building = ifc.create_entity(
    "IfcBuilding",
    GlobalId=uuid.uuid4().hex[:32],
    Name="DataHall",
    ObjectPlacement=site.ObjectPlacement,
    Representation=None
)

# Storey
storey = ifc.create_entity(
    "IfcBuildingStorey",
    GlobalId=uuid.uuid4().hex[:32],
    Name="GroundFloor",
    ObjectPlacement=building.ObjectPlacement,
    Representation=None
)

# Helper to create a box representation

def add_property_set(entity, name, values):
    """Create a property set and attach to an entity."""
    pset = ifc.create_entity("IfcPropertySet", GlobalId=uuid.uuid4().hex[:32], Name=name)
    props = []
    for k,v in values.items():
        prop = ifc.create_entity("IfcPropertySingleValue", Name=k, NominalValue=ifc.create_entity("IfcText", value=str(v)))
        props.append(prop)
    pset.HasProperties = props
    rel = ifc.create_entity("IfcRelDefinesByProperties", GlobalId=uuid.uuid4().hex[:32], RelatedObjects=[entity], RelatingPropertyDefinition=pset)
    return pset


def create_box(name, size_mm, placement):
    l,w,h = size_mm
    # points
    p0 = ifc.create_entity("IfcCartesianPoint", (0.0,0.0,0.0))
    p1 = ifc.create_entity("IfcCartesianPoint", [l,0.0,0.0])
    p2 = ifc.create_entity("IfcCartesianPoint", [l,w,0.0])
    p3 = ifc.create_entity("IfcCartesianPoint", [0.0,w,0.0])
    p4 = ifc.create_entity("IfcCartesianPoint", [0.0,0.0,h])
    p5 = ifc.create_entity("IfcCartesianPoint", (l,0.0,h))
    p6 = ifc.create_entity("IfcCartesianPoint", (l,w,h))
    p7 = ifc.create_entity("IfcCartesianPoint", (0.0,w,h))
    # faces
    faces = []
    def face(a,b,c,d):
        loop = ifc.create_entity("IfcPolyLoop", [a,b,c,d])
        bound = ifc.create_entity("IfcFaceBound", [loop])
        outer = ifc.create_entity("IfcFaceOuterBound", bound)
        return ifc.create_entity("IfcFace", [outer])
    faces.append(face(p0,p1,p2,p3))  # bottom
    faces.append(face(p4,p5,p6,p7))  # top
    faces.append(face(p0,p1,p5,p4))  # front
    faces.append(face(p1,p2,p6,p5))  # right
    faces.append(face(p2,p3,p7,p6))  # back
    faces.append(face(p3,p0,p4,p7))  # left
    shell = ifc.create_entity("IfcClosedShell", faces)
    solid = ifc.create_entity("IfcExtrudedAreaSolid", shell, ifc.create_entity("IfcDirection", [0,0,1]), ifc.create_entity("IfcPositiveLengthMeasure", h))
    rep = ifc.create_entity("IfcShapeRepresentation", [ctx, "SweptSolid", [solid]])
    shape = ifc.create_entity("IfcProductDefinitionShape", [rep])
    element = ifc.create_entity("IfcBuildingElementProxy", GlobalId=uuid.uuid4().hex[:32], Name=name, ObjectPlacement=placement, Representation=shape, ObjectType=name)
    return element

# Placements
col_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [13500.0,10500.0,0.0])))
col = create_box("Column", (300,300,2500), col_place)

rack_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [12000.0,10000.0,200.0])))
rack = create_box("Rack", (1200,600,2100), rack_place)
add_property_set(rack, "Pset_DCM_Rack", {"Model":"RackModel", "Uptime":"24/7"})

pdu_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [12000.0,10000.0,200.0])))
pdu = create_box("PDU", (600,400,200), pdu_place)
add_property_set(pdu, "Pset_DCM_PDU", {"Model":"PDU-1"})

crah_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [15000.0,10500.0,200.0])))
crah = create_box("CRAH", (1200,1200,1500), crah_place)
add_property_set(crah, "Pset_DCM_CRAH", {"Model":"CRAH-1"})

sprinkler_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [5000.0,5000.0,2000.0])))
sprinkler = create_box("Sprinkler", (400,400,400), sprinkler_place)
add_property_set(sprinkler, "Pset_DCM_Sprinkler", {"Model":"Sprinkler-1"})

pipe_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [0.0,10000.0,2500.0])))
pipe = create_box("CHWPipe", (27000,200,200), pipe_place)
add_property_set(pipe, "Pset_DCM_Pipe", {"Diameter":"200mm"})

tray_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [0.0,15000.0,2000.0])))
tray = create_box("Tray", (27000,200,200), tray_place)
add_property_set(tray, "Pset_DCM_Tray", {"Type":"Tray"})

busway_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=None, RelativePlacement=ifc.create_entity("IfcAxis2Placement3D", Location=ifc.create_entity("IfcCartesianPoint", [0.0,18000.0,2500.0])))
busway = create_box("Busway", (27000,200,200), busway_place)
add_property_set(busway, "Pset_DCM_Busway", {"Type":"Busway"})

# Add elements to storey
for e in [col, rack, pdu, crah, sprinkler, pipe, tray, busway]:
    ifc.add(e)

# Write file
out_path = sys.argv[1] if len(sys.argv)>1 else os.path.join("output", "model.ifc")
if not os.path.exists(os.path.dirname(out_path)):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
ifc.write(out_path)
print(f"Model written to {out_path}")

# Dummy reconciliation JSON
recon = {
    "columns": [
        {"id":col.GlobalId, "size_mm":(300,300,2500)}
    ],
    "racks": [
        {"id":rack.GlobalId, "size_mm":(1200,600,2100)}
    ]
}
import json
with open(os.path.join("output", "reconciliation.json"), "w") as f:
    json.dump(recon, f, indent=2)
print("Reconciliation written")
