# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
#     "numpy",
# ]
# ///
"""
Headless Open-Source PyMOL renderer for human TP53 core domain (PDB: 2OCJ, chain A).

Maps unscaled evolutionary-structural divergence D_KL (in nats) onto the 3D
beta-sandwich cartoon representation, highlights the structural Zn2+ ion and
key functional/core hotspots, saves exact 2D projected residue coordinates for
vector callouts in Figure 3b, and exports both PNG and PyMOL `.pse` session files.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"
OUT_DIR = RES_DIR / "pymol_renders"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3D TP53 core-domain divergence (PDB: 2OCJ, chain A) via headless Open-Source PyMOL."
    )
    parser.add_argument("--pdb_frust", type=Path, default=RES_DIR / "2OCJ_tp53_frustration.pdb")
    parser.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    try:
        import pymol  # pytype: disable=import-error
    except ImportError as exc:
        raise ImportError(
            "Headless PyMOL rendering requires `pymol-open-source-whl` (or PyMOL). "
            "Pre-rendered images are bundled in `thermostate_benchmark_results_v1.0.0.tar.gz`."
        ) from exc

    pymol.pymol_argv = ["pymol", "-cq"]
    pymol.finish_launching()

    from pymol import cmd  # pytype: disable=import-error

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_frust = args.pdb_frust
    if not pdb_frust.exists():
        print(f"ERROR: Required structure file missing: {pdb_frust}")
        cmd.quit()
        sys.exit(1)

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("specular", 0.25)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_smooth_loops", 0)
    cmd.set("cartoon_highlight_color", -1)
    cmd.set("stick_radius", 0.17)

    cmd.load(str(pdb_frust), "tp53_frust")
    total_atoms = cmd.count_atoms("tp53_frust")
    print(f"Loaded 2OCJ structure total atoms: {total_atoms}")
    if total_atoms == 0:
        print("ERROR: 0 atoms loaded for 2OCJ_tp53_frustration.pdb")
        cmd.quit()
        sys.exit(1)

    # Isolate single monomer (Chain A) and its structural Zn2+ ion
    cmd.remove("not (tp53_frust and chain A and (polymer.protein or resn ZN))")
    n_chain_a = cmd.count_atoms("tp53_frust and polymer.protein")
    n_ca = cmd.count_atoms("tp53_frust and polymer.protein and name CA")
    print(f"Chain A protein atoms: {n_chain_a} ({n_ca} CA residues)")

    if n_ca == n_chain_a:
        cmd.set("cartoon_trace_atoms", 1)

    # Convert stored 20 * D_KL B-factors back to physical D_KL (nats)
    cmd.alter("tp53_frust and polymer.protein", "b = b / 20.0")
    cmd.rebuild()

    cmd.hide("everything", "all")
    cmd.select("chainA", "tp53_frust and chain A and polymer.protein")
    cmd.select("znA", "tp53_frust and chain A and resn ZN")
    cmd.select("zn_ligs", "chainA and resi 176+179+238+242")
    cmd.select("key_func", "chainA and resi 239+248+273")
    cmd.select("key_core", "chainA and resi 143+220")

    cmd.show("cartoon", "chainA")
    # Match Matplotlib coolwarm palette across [0.0, 4.25] nats (midpoint ~1.7 nats so 2.2-3.0 nats DNA hotspots glow warm coral/crimson)
    cmd.set_color("cw_blue", [0.165, 0.345, 0.725])
    cmd.set_color("cw_lblue", [0.490, 0.675, 0.945])
    cmd.set_color("cw_neutral", [0.935, 0.935, 0.935])
    cmd.set_color("cw_lred", [0.945, 0.525, 0.415])
    cmd.set_color("cw_red", [0.750, 0.090, 0.165])
    cmd.spectrum(
        "b",
        "cw_blue cw_lblue cw_neutral cw_lred cw_red",
        "chainA",
        minimum=0.0,
        maximum=4.3,
    )

    # Structural Zn2+ coordination sphere
    cmd.show("spheres", "znA")
    cmd.set("sphere_scale", 0.52, "znA")
    cmd.color("tv_orange", "znA")
    cmd.show("sticks", "zn_ligs and not (name C+O+N)")
    cmd.set("stick_transparency", 0.25, "zn_ligs")

    # Highlight key residues discussed in text
    cmd.show("sticks", "(key_func or key_core) and not (name C+O+N)")
    cmd.show("spheres", "(key_func or key_core or (chainA and resi 242)) and name CA")
    cmd.set("sphere_scale", 0.34, "(key_func or key_core or (chainA and resi 242)) and name CA")

    cmd.orient("chainA")
    # Rotate so beta-sandwich core is clear and DNA/Zn2+ interface faces right with well-separated hotspots
    cmd.turn("z", 168)
    cmd.turn("y", -28)
    cmd.turn("x", 14)
    cmd.zoom("chainA", buffer=2.0)

    W, H = 1800, 1300
    png_path = out_dir / "fig3b_2ocj_chainA_divergence.png"
    pse_path = out_dir / "fig3b_2ocj_chainA_divergence.pse"
    cmd.png(str(png_path), width=W, height=H, dpi=300)
    cmd.save(str(pse_path))

    # Project key CA coordinates to 2D normalized/pixel coordinates using PyMOL view matrix
    view = cmd.get_view()
    R = np.array(view[0:9], dtype=float).reshape(3, 3)
    cam_pos = np.array(view[9:12], dtype=float)
    orig_pos = np.array(view[12:15], dtype=float)
    fov = float(cmd.get("field_of_view"))
    dist = abs(float(view[11]))
    half_h = dist * math.tan(math.radians(fov * 0.5))
    half_w = half_h * (W / H)

    ca_coords = {}
    model = cmd.get_model("chainA and name CA")
    for at in model.atom:
        rnum = int(at.resi)
        xyz = np.array(at.coord, dtype=float)
        v_cam = R.T @ (xyz - orig_pos) + cam_pos
        nx = 0.5 + (v_cam[0] / (2.0 * half_w))
        ny = 0.5 - (v_cam[1] / (2.0 * half_h))
        ca_coords[str(rnum)] = {
            "resn": at.resn,
            "b_dkl": round(float(at.b), 4),
            "px": round(nx * W, 2),
            "py": round(ny * H, 2),
            "nx": round(nx, 5),
            "ny": round(ny, 5),
        }

    zn_model = cmd.get_model("znA")
    for at in zn_model.atom:
        xyz = np.array(at.coord, dtype=float)
        v_cam = R.T @ (xyz - orig_pos) + cam_pos
        nx = 0.5 + (v_cam[0] / (2.0 * half_w))
        ny = 0.5 - (v_cam[1] / (2.0 * half_h))
        ca_coords["ZN"] = {
            "resn": "ZN",
            "px": round(nx * W, 2),
            "py": round(ny * H, 2),
            "nx": round(nx, 5),
            "ny": round(ny, 5),
        }

    (out_dir / "fig3b_2ocj_chainA_coords.json").write_text(
        json.dumps({"width": W, "height": H, "residues": ca_coords}, indent=2)
    )
    print(f"Saved {png_path} and {pse_path}")
    cmd.quit()


if __name__ == "__main__":
    main()
