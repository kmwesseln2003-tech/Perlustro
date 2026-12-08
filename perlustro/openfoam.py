"""Write a ready-to-run OpenFOAM case (snappyHexMesh + simpleFoam, k-omega SST)
for the rider geometry, targeting the ESI OpenFOAM Docker image (v2406+).

The forceCoeffs function uses Aref = 1 m², so the reported "Cd" equals the
drag area CdA in m² directly.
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
LIFT = 0.02            # raise the geometry 2 cm so tyres don't touch the ground


def _w(path: Path, cls: str, obj: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER.format(cls=cls, obj=obj) + body)


def write_case(stl_path: Path, out_dir: Path, frontal_area: float, cores: int = 4, fine: bool = False) -> Path:
    import trimesh
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    m = trimesh.load(stl_path)
    m.apply_translation([0, 0, LIFT - m.bounds[0][2]])
    tri = out / "constant" / "triSurface" / "rider.stl"
    tri.parent.mkdir(parents=True, exist_ok=True)
    from .cfd import _write_stl
    _write_stl(m, tri, "rider")
    (lo, hi) = m.bounds
    L = float(hi[0] - lo[0])

    # Domain: 3 m ahead (inlet at +x), 6 m behind, 2 m each side, 3 m high.
    x0, x1 = float(lo[0]) - 6.0, float(hi[0]) + 3.0
    y0, y1 = -2.0, 2.0
    z0, z1 = 0.0, 3.0
    base = 0.08 if fine else 0.1
    nx, ny, nz = (int(round((x1 - x0) / base)), int(round((y1 - y0) / base)), int(round((z1 - z0) / base)))
    surf = "(4 5)" if fine else "(3 4)"

    U = f"({-SPEED} 0 0)"
    k = 1.5 * (SPEED * 0.01) ** 2
    omega = k**0.5 / (0.09**0.25 * 0.1)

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
    _w(out / "system/surfaceFeatureExtractDict", "dictionary", "surfaceFeatureExtractDict", """
rider.stl
{
    extractionMethod    extractFromSurface;
    includedAngle       150;
    subsetFeatures { nonManifoldEdges no; openEdges yes; }
    writeObj            no;
}
""")
    bx0, bx1 = float(lo[0]) - 2.0, float(hi[0]) + 0.3
    _w(out / "system/snappyHexMeshDict", "dictionary", "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       false;

geometry
{{
    rider.stl {{ type triSurfaceMesh; name rider; }}
    wakeBox   {{ type searchableBox; min ({bx0:.3f} -0.6 0); max ({bx1:.3f} 0.6 {float(hi[2]) + 0.3:.3f}); }}
}}

castellatedMeshControls
{{
    maxLocalCells       2000000;
    maxGlobalCells      10000000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;
    features ( {{ file "rider.eMesh"; level 4; }} );
    refinementSurfaces {{ rider {{ level {surf}; patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions {{ wakeBox {{ mode inside; levels ((1e15 2)); }} }}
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
    layers {{ rider {{ nSurfaceLayers 2; }} }}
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
    _w(out / "system/controlDict", "dictionary", "controlDict", f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         600;
deltaT          1;
writeControl    timeStep;
writeInterval   600;
purgeWrite      2;
writeFormat     binary;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    // Aref = 1, so Cd below is the drag area CdA in m².
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             true;
        patches         (rider);
        rho             rhoInf;
        rhoInf          1.2;
        CofR            (0 0 0);
        liftDir         (0 0 1);
        dragDir         (-1 0 0);
        pitchAxis       (0 1 0);
        magUInf         {SPEED};
        lRef            {L:.3f};
        Aref            1;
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
            body += f"    {patch:7s} {{ {spec} }}\n"
        body += "}\n"
        _w(out / "0.orig" / name, cls, name, body)

    slip = "type slip;"
    field("U", "volVectorField", "[0 1 -1 0 0 0 0]", U, {
        "inlet": f"type fixedValue; value uniform {U};",
        "outlet": "type inletOutlet; inletValue uniform (0 0 0); value $internalField;",
        "ground": f"type fixedValue; value uniform {U};",   # road moving under the rider
        "top": slip, "sides": slip,
        "rider": "type noSlip;",
    })
    field("p", "volScalarField", "[0 2 -2 0 0 0 0]", "0", {
        "inlet": "type zeroGradient;", "outlet": "type fixedValue; value uniform 0;",
        "ground": "type zeroGradient;", "top": slip, "sides": slip, "rider": "type zeroGradient;",
    })
    field("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"{k:.5g}", {
        "inlet": "type fixedValue; value $internalField;",
        "outlet": "type inletOutlet; inletValue $internalField; value $internalField;",
        "ground": "type kqRWallFunction; value $internalField;", "top": slip, "sides": slip,
        "rider": "type kqRWallFunction; value $internalField;",
    })
    field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", f"{omega:.5g}", {
        "inlet": "type fixedValue; value $internalField;",
        "outlet": "type inletOutlet; inletValue $internalField; value $internalField;",
        "ground": "type omegaWallFunction; value $internalField;", "top": slip, "sides": slip,
        "rider": "type omegaWallFunction; value $internalField;",
    })
    field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", "0", {
        "inlet": "type calculated; value uniform 0;", "outlet": "type calculated; value uniform 0;",
        "ground": "type nutkWallFunction; value uniform 0;", "top": "type calculated; value uniform 0;",
        "sides": "type calculated; value uniform 0;", "rider": "type nutkWallFunction; value uniform 0;",
    })

    allrun = out / "Allrun"
    allrun.write_text(f"""#!/bin/sh
cd "${{0%/*}}" || exit
. ${{WM_PROJECT_DIR:?}}/bin/tools/RunFunctions
restore0Dir
runApplication surfaceFeatureExtract
runApplication blockMesh
runApplication decomposePar -copyZero
runParallel snappyHexMesh -overwrite || {{ echo "snappyHexMesh failed: see log.snappyHexMesh"; exit 1; }}
grep -q "FOAM FATAL" log.snappyHexMesh && {{ echo "snappyHexMesh failed: see log.snappyHexMesh"; exit 1; }}
restore0Dir -processor
runParallel checkMesh
runParallel potentialFoam
runParallel $(getApplication)
runApplication reconstructParMesh -constant
runApplication reconstructPar -latestTime
touch rider.foam
python3 cda.py 2>/dev/null || tail -n 5 postProcessing/forceCoeffs1/0/coefficient.dat
""")
    (out / "run_docker.sh").write_text("""#!/bin/sh
# Run this case in the ESI OpenFOAM Docker image (downloads it the first time).
cd "$(dirname "$0")" || exit 1
IMAGE="${OPENFOAM_IMAGE:-opencfd/openfoam-default}"
docker run --rm -it -v "$PWD":/case \\
  -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \\
  "$IMAGE" bash -c 'for f in /usr/lib/openfoam/openfoam*/etc/bashrc; do . "$f"; done; cd /case && ./Allrun'
# The image has no Python, so summarise the drag area here on the Mac.
command -v python3 >/dev/null && python3 cda.py
""")
    (out / "Allclean").write_text("""#!/bin/sh
cd "${0%/*}" || exit
. ${WM_PROJECT_DIR:?}/bin/tools/CleanFunctions
cleanCase0
""")
    for f in (allrun, out / "Allclean", out / "run_docker.sh"):
        f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (out / "cda.py").write_text('''"""Average drag area over the last 100 iterations. Cd here is CdA in m² (Aref = 1)."""
import glob
rows = []
for f in sorted(glob.glob("postProcessing/forceCoeffs1/*/coefficient*.dat")):
    head = None
    for line in open(f):
        if line.startswith("#"):
            parts = line[1:].split()
            if "Cd" in parts:
                head = parts
            continue
        v = line.split()
        if head and len(v) == len(head):
            rows.append(dict(zip(head, map(float, v))))
last = rows[-100:]
cda = sum(r["Cd"] for r in last) / len(last)
print(f"CdA (rider + bike) ~ {cda:.3f} m^2 over the last {len(last)} iterations")
print(f"Drag at 40 km/h ~ {0.5 * 1.2 * 11.11**2 * cda:.1f} N, power to overcome it ~ {0.5 * 1.2 * 11.11**3 * cda:.0f} W")
''')
    (out / "README.md").write_text(f"""# Perlustro rider CFD case (preliminary)

Steady RANS (simpleFoam, k-omega SST, wall functions) around a rough rider +
bike shape posed from your video. Air at 40 km/h ({SPEED} m/s), moving ground.
Rider frontal area of the shape: {frontal_area:.3f} m².

## Run with Docker (ESI OpenFOAM image)

```
cd {out.name}
./run_docker.sh
```

which runs:

```
docker run --rm -it -v "$PWD":/case \\
  -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \\
  opencfd/openfoam-default \\
  bash -c 'for f in /usr/lib/openfoam/openfoam*/etc/bashrc; do . "$f"; done; cd /case && ./Allrun'
python3 cda.py
```

(The image starts in /root, hence the `cd`; it runs as root, hence the two
MPI variables. Tested with opencfd/openfoam-default v2512: about 1.1 million
cells, meshing about 1 minute on 4 cores. Run the full 600 iterations for a
converged CdA; 30 iterations is only a smoke test.)

Uses {cores} cores (change `system/decomposeParDict`). The default mesh is
coarse (a few million cells, roughly 20-60 min on a laptop); `--fine` style
settings are in `system/snappyHexMeshDict` (`refinementSurfaces` level).

## Result

`Cd` in `postProcessing/forceCoeffs1/0/coefficient.dat` is the **drag area
CdA in m²** because `Aref` is 1. `python3 cda.py` averages the last 100
iterations. Open `rider.foam` in ParaView to look at the flow.

## Coordinates

x = direction of travel (air flows toward −x), y = rider's left, z = up,
ground at z = 0, geometry lifted {LIFT*100:.0f} cm so the tyres clear the ground.

## Caveats

Capsule-and-ellipsoid body, no layers, coarse mesh, steady RANS: use it to
compare two positions built the same way, not as an absolute CdA. If you
use the OpenFOAM Foundation image (openfoam.org, v10+) instead, rename
`constant/turbulenceProperties` to `momentumTransport`,
`constant/transportProperties` to `physicalProperties`, and use
`surfaceFeatures` instead of `surfaceFeatureExtract`.
""")
    return out
