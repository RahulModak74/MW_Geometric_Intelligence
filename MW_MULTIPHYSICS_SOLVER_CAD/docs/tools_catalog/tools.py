# The 49 open-source CAD / FEA / CAM / PLM tools (public list, licences checked 14.12.2026) and how each plugs into MW*.
# role: cad = front end geometry | mesh = mesher / pre-post | solver = trusted-data generator | after = drawings, CAM,
#       factory, PLM (consumes MW*'s winner) | agent = drives the loop | kernel = under the CAD | check = files and gates
# v: True = described from its own public pages; False = described from its category on the list (check the repo first)
# mw: what MW* has wired today (prebuilt / catalog / used) or ""
T = [
 # PARAMETRIC CAD
 ("Parametric CAD","SolidCraft","Apache-2.0","cad",True,"","Rust parametric CAD (desktop + browser) with an MCP server, so an agent can build and edit parts.","Agent-built parts become MW* design boxes; every corner goes through the CAD gate."),
 ("Parametric CAD","FreeCAD","LGPL-2.1","cad",True,"","The full open parametric modeller: Part Design, Sketcher, FEM and Path workbenches, Python console.","Largest user base: import FreeCAD parameters as MW* dials; its FEM workbench can make data too."),
 ("Parametric CAD","freecad-mcp","MIT","agent",True,"","MCP server that lets an AI agent drive FreeCAD.","An agent runs CAD -> solver -> MW* end to end inside FreeCAD."),
 ("Parametric CAD","build123d","Apache-2.0","cad",True,"prebuilt","Python CAD on OpenCASCADE: code is the model; STEP, STL, tessellation.","PREBUILT here: the blade loft and the EV pack layout, the same function feeds the solver."),
 ("Parametric CAD","CadQuery","Apache-2.0","cad",True,"","Python CAD on OpenCASCADE with a fluent API; sibling of build123d.","Drop-in for build123d: same kernel, same STEP output."),
 ("Parametric CAD","OpenSCAD","GPL-2.0","cad",True,"","Script-based CSG modeller; the classic programmer's CAD.","Run as a subprocess (GPL): parameters in, STL out, MW* learns the response."),
 ("Parametric CAD","Mitcad","MIT","cad",False,"","Parametric CAD (OCCT-based, per community notes).","Same pattern as build123d once its API is checked."),
 ("Parametric CAD","Tau","Apache-2.0","cad",False,"","Parametric CAD project from the list.","Candidate front end; check the repo for a scripting API."),
 ("Parametric CAD","text-to-cad Studio","MIT","agent",False,"","Text-to-CAD workspace: describe a part, get a model.","Natural-language design requests become MW* design boxes."),
 ("Parametric CAD","Form Studio","AGPL-3.0","cad",False,"","Parametric CAD project from the list (AGPL).","Separate process only (AGPL), files in and out."),
 ("Parametric CAD","JumpStart 3D","AGPL-3.0","cad",False,"","3-D CAD starter project from the list (AGPL).","Separate process only (AGPL)."),
 # MESHING & SIMULATION
 ("Meshing & simulation","Gmsh","GPL","mesh",True,"used","3-D finite-element mesher with a Python API; the open standard for meshing.","USED here: PM-generator section CAD -> Gmsh -> scikit-fem (called, never linked into MW* code)."),
 ("Meshing & simulation","OpenFOAM","GPL-3.0","solver",True,"catalog","The reference open CFD code: RANS/LES, multiphase, heat transfer.","In the MW* solver catalog for flow: run cases as a subprocess, MW* learns the field-level manifold."),
 ("Meshing & simulation","CalculiX","GPL-2.0","solver",True,"catalog","Abaqus-style structural FEM: static, modal, thermal, contact.","In the catalog for structures: stress / deflection data for MW* design search."),
 ("Meshing & simulation","PrePoMax","GPL-3.0","mesh",True,"","Pre/post-processor GUI for CalculiX.","Set up the CalculiX case once by hand; MW* sweeps it from files."),
 ("Meshing & simulation","code_aster","GPL-3.0","solver",True,"","EDF's industrial FEM suite: non-linear mechanics, fatigue, thermo-mechanics.","Heavy-duty data source for nuclear / power-plant structures."),
 ("Meshing & simulation","FEniCS DOLFINx","LGPL-3.0","solver",True,"catalog","Python FEM for any PDE written in weak form; multiphysics friendly.","In the catalog: custom physics in Python, seconds per 2-D case."),
 ("Meshing & simulation","SALOME","LGPL-2.1","mesh",True,"","CAD-mesh-post platform (pairs with code_aster).","Geometry and meshes for code_aster data runs."),
 ("Meshing & simulation","Fieldcraft","Apache-2.0","solver",True,"","Rust CAE: from a SolidCraft part to a verified FE analysis.","Natural pair with SolidCraft: CAD + FE data in one open stack."),
 ("Meshing & simulation","PyVista","MIT","mesh",True,"","Python 3-D plotting and mesh analysis on VTK.","Post-process solver fields before MW* training; render MW* answers."),
 ("Meshing & simulation","AgentFEM","Apache-2.0","agent",True,"","AI-assisted FE platform on FEniCSx, with an MCP server.","An agent sets up FEniCSx runs; MW* keeps the trust gates."),
 ("Meshing & simulation","PhysicsNeMo","Apache-2.0","solver",True,"","NVIDIA's physics-ML framework (neural operators, PINNs), GPU first.","The GPU-heavy alternative MW* competes with: MW* runs on a CPU and must pass known-truth gates."),
 # CAM & SHOP FLOOR
 ("CAM & shop floor","ClearNC","MIT","after",False,"","CNC / NC toolpath project from the list.","Takes MW*'s winning STEP to the machine."),
 ("CAM & shop floor","step2cam","Apache-2.0","after",False,"","STEP-to-CAM conversion project from the list.","STEP of the MW* winner -> toolpaths."),
 ("CAM & shop floor","ocp-freecad-cam","Apache-2.0","after",True,"","FreeCAD CAM (Path) driven from Python on OCP / CadQuery shapes.","build123d STEP -> G-code without leaving Python."),
 ("CAM & shop floor","OpenWiring","GPL-3.0","after",False,"","Wiring / harness design project from the list.","Pack harness and busbar routing after the MW* pack layout."),
 ("CAM & shop floor","P&ID to Knowledge Graph","MIT","after",False,"","Turns P&ID drawings into a knowledge graph.","Plant topology as MW* priors (what connects to what)."),
 # ROBOTS & FACTORY
 ("Robots & factory","MuJoCo","Apache-2.0","solver",True,"used","Fast, accurate rigid-body physics (DeepMind).","USED in MW* robotics: trusted rollouts for student policies."),
 ("Robots & factory","Genesis","Apache-2.0","solver",True,"used","Python physics platform for robotics and embodied AI.","Evaluated against MuJoCo on G1; a second data source."),
 ("Robots & factory","Open Industry Project","MIT","after",True,"","Godot-based factory / warehouse simulator with PLC connectivity.","Virtual plant for testing MW* control and detection."),
 # PLM & AGENT SKILLS
 ("PLM & agent skills","PartCAD","Apache-2.0","after",True,"","Package manager for CAD parts: versioned, reusable models.","Publish MW* winners as versioned parts with their trust report."),
 ("PLM & agent skills","CMU ME skills","MIT","agent",False,"","Mechanical-engineering skills for AI agents (CMU).","Pair with the /mw-solver skill: engineering judgment + MW* rules."),
 ("PLM & agent skills","Inkworks","MIT","agent",False,"","Agent skills project from the list.","Check the repo; skills slot next to /mw-solver."),
 # AGENT NEXT TO THE MODEL
 ("Agent next to the model","text-to-cad","MIT","agent",True,"","Describe a part in words, get CAD (build123d / CadQuery code).","The cheapest way to make a parametric front end for a new MW* case."),
 ("Agent next to the model","SOMA","GPL-3.0","agent",False,"","Agent-next-to-the-model project from the list (GPL).","Separate process; agent edits the model, MW* scores it."),
 ("Agent next to the model","cadrs","Apache-2.0","agent",False,"","Rust CAD agent project from the list.","Check the repo for its API."),
 ("Agent next to the model","Omninvent Open","Apache-2.0","agent",False,"","Open invention / design-agent project from the list.","Idea generator in front of MW*'s design search."),
 # DRAWINGS & FEATURES
 ("Drawings & features","Draftwright","AGPL-3.0","after",False,"","Drawing generation from 3-D models (views, GD&T).","Signed drawing of the MW* winner; ours today: ezdxf A3 GA."),
 ("Drawings & features","Quiddity","Apache-2.0","after",False,"","Feature recognition on CAD models.","Read features (holes, ribs) from client STEP as MW* dials."),
 ("Drawings & features","MLightCAD (DWG)","MIT","after",True,"","Browser DWG/DXF viewer and editor.","Open MW*'s DXF drawings in a browser, no AutoCAD."),
 ("Drawings & features","OmniCAD-Skill","MIT","agent",False,"","Agent skill for CAD work.","Skill beside /mw-solver."),
 # KERNELS
 ("Kernels","SolidCore","Apache-2.0","kernel",False,"","Geometry kernel project (B-rep).","Under the CAD front end; MW* sees only its parameters."),
 ("Kernels","springrep","Apache-2.0","kernel",False,"","Geometry representation / kernel project.","Under the CAD front end."),
 ("Kernels","OpenGeometry","MPL-2.0","kernel",False,"","Open geometry kernel project.","Under the CAD front end."),
 ("Kernels","DesignOnce golf","Apache-2.0","kernel",False,"","Kernel / code-golf CAD project from the list.","Under the CAD front end."),
 # FILES & CHECKS
 ("Files & checks","OpenSW","AGPL-3.0","check",False,"","Reads SolidWorks files openly (AGPL).","Bring client SolidWorks parts into the MW* case (separate process)."),
 ("Files & checks","Inventor import","Apache/MIT","check",False,"","Imports Autodesk Inventor files.","Client Inventor parts -> MW* design parameters."),
 ("Files & checks","CADCLAW","MIT","check",False,"","CAD file checking project from the list.","An extra gate beside MW*'s CAD validity gate."),
 ("Files & checks","ScanRuler","AGPL-3.0","check",False,"","Measures 3-D scans against models (AGPL).","As-built vs as-designed: scan data as MW* evidence."),
]
assert len(T) == 49, len(T)
