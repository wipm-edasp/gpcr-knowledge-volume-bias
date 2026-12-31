#!/usr/bin/env python3
"""Render P2RY1 experimental structures for Figure 7 with PyMOL.

Run this script with a Python environment that has PyMOL installed, e.g.:

    python render_p2ry1_structures.py

Outputs (in figures/assets/structures/):
    p2ry1_7xxh_2mesadp.png    P2RY1-2MeSADP (from the P2RY1-2MeSADP-G11 complex, 7XXH)
    p2ry1_7xxh_complex.png    P2RY1-2MeSADP-G11 complex (G11 in light grey)
    p2ry1_4xnv_bptu.png       P2RY1-BPTU (allosteric, lipid-facing site, 4XNV)

PDB coordinate files are downloaded from files.rcsb.org on first run and cached
under figures/assets/structures/pdb/.
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

import pymol
pymol.finish_launching(["pymol", "-cq"])
from pymol import cmd

ROOT = Path(os.environ.get("GPCR_ROOT", Path(__file__).resolve().parent.parent))
ASSET_DIR = Path(os.environ.get("GPCR_STRUCT_ASSET_DIR", ROOT / "figures" / "assets" / "structures"))
PDB_DIR = ASSET_DIR / "pdb"
ASSET_DIR.mkdir(parents=True, exist_ok=True)
PDB_DIR.mkdir(parents=True, exist_ok=True)

LIGAND_ATOM_COLORS = [
    ("elem C", "orange"),
    ("elem O", "red"),
    ("elem N", "blue"),
    ("elem S", "yellow"),
    ("elem P", "magenta"),
    ("elem F", "cyan"),
    ("elem I", "purple"),
]


def fetch_pdb(pdb_id):
    path = PDB_DIR / f"{pdb_id}.pdb"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        urllib.request.urlretrieve(url, path)
    return path


def orient_matrix(ca_sel, nterm_sel):
    """Rotation that maps the membrane normal (longest PCA axis) to vertical
    with the extracellular (N-terminal) side pointing up."""
    coords = cmd.get_coords(ca_sel)
    center = coords.mean(0)
    _, _, vt = np.linalg.svd(coords - center, full_matrices=False)
    e1, e2, e3 = vt[0], vt[1], vt[2]
    nt = cmd.get_coords(nterm_sel)
    if nt is not None and len(nt):
        if (nt.mean(0) - center) @ e1 < 0:
            e1 = -e1
    e2 = np.cross(e3, e1)
    e2 = e2 / np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    r = np.vstack([e2, -e1, -e3])
    if np.linalg.det(r) < 0:
        r[0] = -r[0]
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = -r @ center
    return t


def render(pdb_id, receptor_sel, ligand_resn, out_name, gp_sel=None,
           zoom_sel=None, width=1600, height=1600, gp_transparency=0.3):
    pdb_path = fetch_pdb(pdb_id)
    cmd.reinitialize()
    cmd.load(str(pdb_path), "m")
    cmd.hide("everything")
    cmd.show("cartoon", receptor_sel)
    cmd.spectrum("count", "rainbow", receptor_sel)
    if gp_sel:
        cmd.show("cartoon", gp_sel)
        cmd.color("grey75", gp_sel)
        cmd.set("cartoon_transparency", gp_transparency, gp_sel)
    cmd.select("lig", f"resn {ligand_resn}")
    cmd.show("spheres", "lig")
    for elem, color in LIGAND_ATOM_COLORS:
        cmd.color(color, f"lig and {elem}")
    cmd.set("sphere_scale", 0.26, "lig")
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("cartoon_fancy_helices", 1)

    t = orient_matrix(f"m and name CA and ({receptor_sel})",
                      "m and name CA and resi 39-44")
    cmd.transform_object("m", t.flatten().tolist())
    sel = zoom_sel if zoom_sel else receptor_sel
    cmd.zoom(sel + (" or " + gp_sel if gp_sel else "") + " or lig", 2)
    out_path = ASSET_DIR / out_name
    cmd.png(str(out_path), width=width, height=height, dpi=300, ray=1)
    print(f"saved {out_path}")


def main():
    # P2RY1-2MeSADP (receptor chain only; ligand 6AD = 2MeSADP)
    render("7XXH", "chain R", "6AD", "p2ry1_7xxh_2mesadp.png")
    # P2RY1-2MeSADP-G11 active-state complex
    render("7XXH", "chain R", "6AD", "p2ry1_7xxh_complex.png",
           gp_sel="chain A or chain B or chain G")
    # P2RY1-BPTU (receptor + allosteric antagonist BUR; exclude rubredoxin 1001-1054)
    render("4XNV", "chain A and not resi 1001-1054", "BUR", "p2ry1_4xnv_bptu.png")
    cmd.quit()


if __name__ == "__main__":
    main()
