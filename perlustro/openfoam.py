"""Write a ready-to-run OpenFOAM case (snappyHexMesh + simpleFoam, k-omega SST)
for the rider + bike geometry, targeting the ESI OpenFOAM Docker image (v2406+).

Rider, frame and each wheel are separate patches, so drag is split by part.
The ground moves at road speed and the wheels spin at the matching rate
(rotatingWallVelocity), like a rolling-road wind tunnel. forceCoeffs use
Aref = 1 m², so every reported "Cd" is a drag area CdA in m² directly.
After the run, results.py turns the output into numbers and flow pictures.
"""

from __future__ import annotations

import shutil
import stat
from pathlib import Path

import numpy as np

HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  Perlustro preliminary rider CFD case (OpenFOAM, ESI v2406+)
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""

SPEED = 11.11          # m/s (40 km/h)
NU = 1.5e-5
SINK = 0.006           # sink the tyres 6 mm into the road: a contact patch the mesher can handle
PARTS = ("rider", "frame", "wheel_front", "wheel_rear")


def _w(path: Path, cls: str, obj: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER.format(cls=cls, obj=obj) + body)


MESH_LEVELS = {   # name -> (surface levels, near-bike box level, tyre contact level, feature level)
    "coarse": ("(2 3)", 2, 4, 3),
    "medium": ("(3 4)", 3, 5, 4),
    "fine": ("(4 5)", 3, 5, 5),
}


def write_case(geometry_dir: Path, out_dir: Path, cores: int = 4, fine: bool = False,
               iterations: int = 600, mass_kg: float | None = None, ride: dict | None = None,
               mesh: str = "medium", yaw_deg: float = 0.0) -> Path:
    """geometry_dir: the folder cfd.export wrote (rider/frame/wheel STLs + parts.json).
    mass_kg: rider + bike, for the speed-at-power numbers (optional).
    ride: optional {"rho": air density on the ride, "crr": ..., "drivetrain": ..., "field_cda": ...}.
    mesh: "coarse", "medium" or "fine" (for a mesh-independence check).
    yaw_deg: crosswind angle. The bike is turned by this much; the air still
    flows along -x at the apparent-wind speed, so drag is reported along the
    bike's own direction of travel (what slows you down)."""
    if fine:
        mesh = "fine"
    surf_lev, near_lev, contact_lev, feat_lev = MESH_LEVELS[mesh]
    psi = np.radians(yaw_deg)
    rot = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    heading = rot @ np.array([1.0, 0, 0])
    axle = rot @ np.array([0, 1.0, 0])
    ground_speed = SPEED * np.cos(psi)      # crosswind: the bike moves slower than the apparent wind
    import json
    import sys
    import trimesh
    from .cfd import _write_stl
    geometry_dir = Path(geometry_dir)
    meta = json.loads((geometry_dir / "parts.json").read_text())
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    meshes = {}
    for name in PARTS:
        m = trimesh.load(geometry_dir / f"{name}.stl")
        T = np.eye(4)
        T[:3, :3] = rot
        m.apply_transform(T)
        m.apply_translation([0, 0, -SINK])
        meshes[name] = m
        tri = out / "constant" / "triSurface" / f"{name}.stl"
        tri.parent.mkdir(parents=True, exist_ok=True)
        _write_stl(m, tri, name)
    allm = trimesh.util.concatenate(list(meshes.values()))
    lo, hi = allm.bounds
    rider_lo, rider_hi = meshes["rider"].bounds
    L = float(hi[0] - lo[0])
    R = float(meta["wheel_radius"])
    omega = ground_speed / (R - SINK)   # rolling without slipping on the road
    hubs = {k: rot @ np.array(v) - [0, 0, SINK] for k, v in meta["hubs"].items()}

    # Domain: 3 m ahead (inlet at +x), 6 m behind, 2 m each side, 3 m high.
    x0, x1 = float(lo[0]) - 6.0, float(hi[0]) + 3.0
    y0, y1 = (-2.0, 2.0) if not yaw_deg else (-2.5, 2.5)
    z0, z1 = 0.0, 3.0
    base = 0.1
    nx, ny, nz = (int(round((x1 - x0) / base)), int(round((y1 - y0) / base)), int(round((z1 - z0) / base)))
    lev = {n: surf_lev for n in PARTS}

    U = f"({-SPEED} 0 0)"
    k = 1.5 * (SPEED * 0.01) ** 2
    om = k**0.5 / (0.09**0.25 * 0.1)

    _w(out / "system/blockMeshDict", "dictionary", "blockMeshDict", f"""
scale 1;
vertices
(
    ({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0}) ({x0} {y1} {z0})
    ({x0} {y0} {z1}) ({x1} {y0} {z1}) ({x1} {y1} {z1}) ({x0} {y1} {z1})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet  {{ type patch; faces ((1 2 6 5)); }}
    outlet {{ type patch; faces ((0 4 7 3)); }}
    ground {{ type wall;  faces ((0 3 2 1)); }}
    top    {{ type patch; faces ((4 5 6 7)); }}
    sides  {{ type patch; faces ((0 1 5 4) (3 7 6 2)); }}
);
""")
    _w(out / "system/surfaceFeatureExtractDict", "dictionary", "surfaceFeatureExtractDict", "".join(f"""
{n}.stl
{{
    extractionMethod    extractFromSurface;
    includedAngle       150;
    subsetFeatures {{ nonManifoldEdges no; openEdges yes; }}
    writeObj            no;
}}
""" for n in PARTS))
    bx0, bx1 = float(lo[0]) - 2.0, float(hi[0]) + 0.3
    contact = "\n".join(
        f"    contact_{n} {{ type searchableBox; min ({c[0] - 0.12:.3f} -0.06 0); max ({c[0] + 0.12:.3f} 0.06 0.04); }}"
        for n, c in hubs.items())
    _w(out / "system/snappyHexMeshDict", "dictionary", "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       false;

geometry
{{
{chr(10).join(f"    {n}.stl {{ type triSurfaceMesh; name {n}; }}" for n in PARTS)}
    wakeBox   {{ type searchableBox; min ({bx0:.3f} -0.6 0); max ({bx1:.3f} 0.6 {float(hi[2]) + 0.3:.3f}); }}
    nearBox   {{ type searchableBox; min ({float(lo[0]) - 0.5:.3f} -0.4 0); max ({float(hi[0]) + 0.1:.3f} 0.4 {float(hi[2]) + 0.1:.3f}); }}
{contact}
}}

castellatedMeshControls
{{
    maxLocalCells       3000000;
    maxGlobalCells      12000000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;
    features ( {" ".join(f'{{ file "{n}.eMesh"; level {feat_lev}; }}' for n in PARTS)} );
    refinementSurfaces
    {{
{chr(10).join(f"        {n} {{ level {lev[n]}; patchInfo {{ type wall; }} }}" for n in PARTS)}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        wakeBox {{ mode inside; levels ((1e15 2)); }}
        nearBox {{ mode inside; levels ((1e15 {near_lev})); }}
{chr(10).join(f"        contact_{n} {{ mode inside; levels ((1e15 {contact_lev})); }}" for n in hubs)}
    }}
    // deliberately off the block-mesh cell faces
    locationInMesh ({x1 - 0.5 + 0.0317:.4f} 1.5173 2.5131);
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 30;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes true;
    layers {{ }}
    expansionRatio 1.2;
    finalLayerThickness 0.5;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    slipFeatureAngle 30;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}

meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality 1e-15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}

mergeTolerance 1e-6;
""")

    def coeffs(name, patches):
        return f"""
    {name}
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             false;
        patches         ({" ".join(patches)});
        rho             rhoInf;
        rhoInf          1.2;
        CofR            (0 0 0);
        liftDir         (0 0 1);
        dragDir         ({-heading[0]:.6f} {-heading[1]:.6f} 0);
        pitchAxis       ({axle[0]:.6f} {axle[1]:.6f} 0);
        magUInf         {SPEED};
        lRef            {L:.3f};
        Aref            1;
    }}"""

    def forces(name, patches, cofr):
        return f"""
    {name}
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             false;
        patches         ({" ".join(patches)});
        rho             rhoInf;
        rhoInf          1.2;
        CofR            ({cofr[0]:.5f} {cofr[1]:.5f} {cofr[2]:.5f});
    }}"""

    rx_back = float(rider_lo[0])
    hip_z = float(meshes["rider"].vertices[:, 2].mean())
    planes = {
        "side_mid": ((0, 0.0001, 0), (0, 1, 0)),
        "side_leg": ((0, 0.10, 0), (0, 1, 0)),
        "wake_near": ((rx_back - 0.15, 0, 0), (1, 0, 0)),
        "wake_far": ((rx_back - 1.0, 0, 0), (1, 0, 0)),
        "top_hip": ((0, 0, hip_z + 0.0001), (0, 0, 1)),
        "top_knee": ((0, 0, 0.55), (0, 0, 1)),
    }
    plane_txt = "\n".join(f"""            {n}
            {{
                type cuttingPlane;
                planeType pointAndNormal;
                pointAndNormalDict {{ point ({p[0]:.4f} {p[1]:.4f} {p[2]:.4f}); normal ({nn[0]} {nn[1]} {nn[2]}); }}
                interpolate false;
            }}""" for n, (p, nn) in planes.items())
    seed_x = float(hi[0]) + 0.4
    _w(out / "system/controlDict", "dictionary", "controlDict", f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   {iterations};
purgeWrite      2;
writeFormat     binary;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    // Aref = 1, so every Cd below is a drag area CdA in m².
{coeffs("total", PARTS)}
{coeffs("rider", ["rider"])}
{coeffs("frame", ["frame"])}
{coeffs("wheel_front", ["wheel_front"])}
{coeffs("wheel_rear", ["wheel_rear"])}
    // pressure vs skin-friction split
{forces("forces_total", PARTS, (0, 0, 0))}
    // torque on each spinning wheel about its hub (power to spin it = torque x omega)
{forces("spin_wheel_front", ["wheel_front"], hubs["wheel_front"])}
{forces("spin_wheel_rear", ["wheel_rear"], hubs["wheel_rear"])}

    slices
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p U);
        interpolationScheme cell;
        surfaces
        {{
{plane_txt}
            body
            {{
                type patch;
                patches ({" ".join(PARTS)});
                interpolate false;
            }}
        }}
    }}

    streamlines
    {{
        type            streamLine;
        libs            (fieldFunctionObjects);
        executeControl  writeTime;
        writeControl    writeTime;
        setFormat       vtk;
        direction       forward;
        lifeTime        10000;
        nSubCycle       5;
        cloud           particleTracks;
        fields          (U p);
        seedSampleSet
        {{
            type    uniform;
            axis    xyz;
            start   ({seed_x:.4f} 0.0513 0.0517);
            end     ({seed_x:.4f} 0.0513 {float(hi[2]) + 0.1:.4f});
            nPoints 40;
        }}
    }}
}}
""")
    _w(out / "system/fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwindV grad(U);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes   { default limited corrected 0.33; }
wallDist        { method meshWave; }
""")
    _w(out / "system/fvSolution", "dictionary", "fvSolution", """
solvers
{
    p     { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    Phi   { $p; }
    U     { solver smoothSolver; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; nSweeps 1; }
    k     { $U; }
    omega { $U; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent yes;
}
potentialFlow { nNonOrthogonalCorrectors 10; }
relaxationFactors { equations { U 0.9; ".*" 0.5; } }
""")
    _w(out / "system/decomposeParDict", "dictionary", "decomposeParDict", f"""
numberOfSubdomains {cores};
method          scotch;
""")
    _w(out / "constant/transportProperties", "dictionary", "transportProperties", f"""
transportModel  Newtonian;
nu              {NU};
""")
    _w(out / "constant/turbulenceProperties", "dictionary", "turbulenceProperties", """
simulationType  RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }
""")

    def field(name, cls, dim, internal, bc):
        body = f"\ndimensions      {dim};\ninternalField   uniform {internal};\nboundaryField\n{{\n"
        body += '    #includeEtc "caseDicts/setConstraintTypes"\n'
        for patch, spec in bc.items():
            body += f"    {patch:11s} {{ {spec} }}\n"
        body += "}\n"
        _w(out / "0.orig" / name, cls, name, body)

    def walls(spec):
        return {n: spec for n in PARTS}

    def spin(n):
        c = hubs[n]
        return (f"type rotatingWallVelocity; origin ({c[0]:.5f} {c[1]:.5f} {c[2]:.5f}); axis ({axle[0]:.6f} {axle[1]:.6f} 0); "
                f"omega constant {omega:.4f}; value uniform (0 0 0);")

    slip = "type slip;"
    field("U", "volVectorField", "[0 1 -1 0 0 0 0]", U, {
        "inlet": f"type fixedValue; value uniform {U};",
        "outlet": "type inletOutlet; inletValue uniform (0 0 0); value $internalField;",
        # road moving under the bike, along the bike's own direction
        "ground": f"type fixedValue; value uniform ({-heading[0] * ground_speed:.5f} {-heading[1] * ground_speed:.5f} 0);",
        "top": slip, "sides": slip,
        "rider": "type noSlip;", "frame": "type noSlip;",
        "wheel_front": spin("wheel_front"), "wheel_rear": spin("wheel_rear"),
    })
    field("p", "volScalarField", "[0 2 -2 0 0 0 0]", "0", {
        "inlet": "type zeroGradient;", "outlet": "type fixedValue; value uniform 0;",
        "ground": "type zeroGradient;", "top": slip, "sides": slip, **walls("type zeroGradient;"),
    })
    field("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"{k:.5g}", {
        "inlet": "type fixedValue; value $internalField;",
        "outlet": "type inletOutlet; inletValue $internalField; value $internalField;",
        "ground": "type kqRWallFunction; value $internalField;", "top": slip, "sides": slip,
        **walls("type kqRWallFunction; value $internalField;"),
    })
    field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", f"{om:.5g}", {
        "inlet": "type fixedValue; value $internalField;",
        "outlet": "type inletOutlet; inletValue $internalField; value $internalField;",
        "ground": "type omegaWallFunction; value $internalField;", "top": slip, "sides": slip,
        **walls("type omegaWallFunction; value $internalField;"),
    })
    field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", "0", {
        "inlet": "type calculated; value uniform 0;", "outlet": "type calculated; value uniform 0;",
        "ground": "type nutkWallFunction; value uniform 0;", "top": "type calculated; value uniform 0;",
        "sides": "type calculated; value uniform 0;", **walls("type nutkWallFunction; value uniform 0;"),
    })

    allrun = out / "Allrun"
    allrun.write_text("""#!/bin/sh
cd "${0%/*}" || exit
. ${WM_PROJECT_DIR:?}/bin/tools/RunFunctions
restore0Dir
runApplication surfaceFeatureExtract
runApplication blockMesh
runApplication decomposePar -copyZero
runParallel snappyHexMesh -overwrite || { echo "snappyHexMesh failed: see log.snappyHexMesh"; exit 1; }
grep -q "FOAM FATAL" log.snappyHexMesh && { echo "snappyHexMesh failed: see log.snappyHexMesh"; exit 1; }
restore0Dir -processor
runParallel checkMesh
runParallel potentialFoam
runParallel $(getApplication)
runApplication reconstructParMesh -constant
runApplication reconstructPar -latestTime
touch rider.foam
tail -n 3 postProcessing/total/0/coefficient.dat
""")
    ride = ride or {}
    run_info = {"speed_ms": SPEED, "rho": 1.2, "mesh": mesh, "yaw_deg": yaw_deg, "heading": heading.tolist(), "axle": axle.tolist(), "ground_speed_ms": ground_speed, "omega": omega, "wheel_radius": R, "mass_kg": mass_kg,
                "rho_ride": ride.get("rho", 1.2), "crr": ride.get("crr", 0.004),
                "drivetrain": ride.get("drivetrain", 0.025), "field_cda": ride.get("field_cda"),
                "rider_frontal_area": meta.get("rider_frontal_area"),
                "total_frontal_area": meta.get("total_frontal_area"), "hubs": {k: v.tolist() for k, v in hubs.items()},
                "planes": {n: {"point": list(p), "normal": list(nn)} for n, (p, nn) in planes.items()}}
    (out / "case_info.json").write_text(json.dumps(run_info, indent=2))
    here_py = sys.executable or "python3"
    (out / "run_docker.sh").write_text(f"""#!/bin/sh
# Run this case in the ESI OpenFOAM Docker image (downloads it the first time).
cd "$(dirname "$0")" || exit 1
IMAGE="${{OPENFOAM_IMAGE:-opencfd/openfoam-default}}"
TTY=""; [ -t 0 ] && TTY="-it"     # interactive only when run from a terminal
docker run --rm $TTY -v "$PWD":/case \\
  -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \\
  "$IMAGE" bash -c 'for f in /usr/lib/openfoam/openfoam*/etc/bashrc; do . "$f"; done; cd /case && ./Allrun' || exit 1
# The image has no Python, so the numbers and pictures are made here on the Mac.
PY="${{PERLUSTRO_PYTHON:-{here_py}}}"
[ -x "$PY" ] || PY=python3
"$PY" results.py
""")
    (out / "Allclean").write_text("""#!/bin/sh
cd "${0%/*}" || exit
. ${WM_PROJECT_DIR:?}/bin/tools/CleanFunctions
cleanCase0
""")
    for f in (allrun, out / "Allclean", out / "run_docker.sh"):
        f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    shutil.copy(Path(__file__).with_name("cfd_results.py"), out / "results.py")
    (out / "README.md").write_text(f"""# Perlustro rider CFD case (preliminary)

Steady RANS (simpleFoam, k-omega SST, wall functions) around a rider + bike
shape posed from your video, at 40 km/h ({SPEED} m/s), like a rolling-road
wind tunnel: the ground moves at road speed and both wheels spin at
{omega:.1f} rad/s (tyres sit {SINK*1000:.0f} mm into the road to make a contact patch).
Frontal area: rider {meta.get("rider_frontal_area", 0):.3f} m², rider + bike {meta.get("total_frontal_area", 0):.3f} m².

## Run

```
./run_docker.sh
```

Meshes, solves {iterations} iterations on {cores} cores (change `system/decomposeParDict`),
then runs `results.py` on the Mac, which writes `results/`:

- `summary.md` / `summary.json`: CdA in total and per part (rider, frame,
  each wheel), pressure vs skin-friction drag, lift and side force, power to
  spin the wheels, drag watts at 30-45 km/h, speed at 200-300 W, time for
  40 and 180 km, and how steady the result was over the last iterations.
- `side_mid.png`, `side_leg.png`: air speed and streamlines through the
  bike's centre line and through the near leg.
- `top_hip.png`, `top_knee.png`: seen from above at hip and knee height.
- `wake_near.png`, `wake_far.png`: total-pressure loss behind the rider
  (the wake, as a wind-tunnel rake would see it).
- `surface_pressure.png`: pressure on the rider and bike, front and side.
- `convergence.png`: CdA per part through the run.

Pictures need matplotlib (`pip install matplotlib`; Perlustro's own .venv has it).
For 3D streamlines open `rider.foam` in ParaView (3D streamlines are in `postProcessing/sets/streamlines`).

## Coordinates

x = direction of travel (air flows toward −x), y = rider's left, z = up, road at z = 0.

## Caveats

Capsule-and-ellipsoid body, no spokes or cables, no boundary layers, coarse
mesh, steady RANS: compare two positions built the same way rather than
trusting the absolute CdA. Spokes would add roughly 5-10 W at 40 km/h.
If you use the OpenFOAM Foundation image (openfoam.org) instead, rename
`constant/turbulenceProperties` to `momentumTransport`,
`constant/transportProperties` to `physicalProperties`, and use
`surfaceFeatures` instead of `surfaceFeatureExtract`.
""")
    return out
