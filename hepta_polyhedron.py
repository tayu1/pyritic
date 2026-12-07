"""
12-Heptagon Star-Pair Polyhedron Builder & Interactive 3D Viewer
---------------------------------------------------------------
Constructs the unique pyritohedral (Th, order 24) closed convex polyhedron
composed of 12 exact regular unit-edge heptagons, 8 exact equilateral unit-edge
big triangles, and 6 pairs of 3-pointed stars (12 small triangles + 36 elongated
triangles):

  - Vertices : 60  (all 60 lie on a single sphere of radius R ≈ 2.222334)
  - Edges    : 126
  - Faces    : 68  (12 heptagons, 8 big triangles, 12 small triangles, 36 elongated triangles)
  - Euler    : V - E + F = 60 - 126 + 68 = 2

Exact edge lengths (unit heptagon edge = 1):
  - Heptagons (12)           : 1.0000 (regular, all interior angles = 128.5714°)
  - Big triangles (8)        : 1.0000 (equilateral)
  - Small star triangles (12): 0.4677, 0.4677, 0.5323
  - Side elongated tris (24) : 1.0000, 1.0000, 0.4677
  - Bridge elongated tris(12): 1.0000, 1.1329, 0.5323 (6 flat 1.0000 x 0.5323 rectangles)

Usage examples (from this folder):
  py hepta_polyhedron.py
  py hepta_polyhedron.py --no-open
  py hepta_polyhedron.py --export-obj hepta.obj --export-stl hepta.stl
"""

from __future__ import annotations

import argparse
import json
import math
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

# Fundamental tetrahedral rotation matrices
R3_PPP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
R3_MPP = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
C2_Z = np.diag([-1.0, -1.0, 1.0])


def get_T_rotations() -> List[np.ndarray]:
    """Return the 12 proper rotation matrices of the chiral tetrahedral group T."""
    signs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    rots = []
    for p in perms:
        for s in signs:
            M = np.zeros((3, 3), dtype=np.float64)
            for i in range(3):
                M[i, p[i]] = float(s[i])
            rots.append(M)
    return rots


def align_3fold_to_Y() -> np.ndarray:
    """
    Orthonormal rotation matrix mapping the (1, 1, 1)/sqrt(3) 3-fold axis to +Y
    so the polyhedron sits with 3 heptagons on top, 6 around the equator, and
    3 on the bottom.
    """
    y_axis = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.array([1.0, -1.0, 0.0], dtype=np.float64)
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    return np.vstack([x_axis, y_axis, z_axis])


def heptagon_angles_deg(V: np.ndarray) -> List[float]:
    angs = []
    n = len(V)
    for k in range(n):
        e1 = V[(k - 1) % n] - V[k]
        e2 = V[(k + 1) % n] - V[k]
        c = float(np.clip(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)), -1.0, 1.0))
        angs.append(math.degrees(math.acos(c)))
    return angs


def solve_regular_Th() -> np.ndarray:
    """
    Solve the unique Th-symmetric polyhedron with 12 exact regular unit-edge
    heptagons and 8 exact equilateral unit-edge big triangles.
    All 60 vertices lie on a single sphere (R ≈ 2.222334).
    """
    R_hept = 1.0 / (2.0 * math.sin(math.pi / 7.0))

    def make_hept(yc: float, zc: float, th: float) -> np.ndarray:
        c = np.array([0.0, yc, zc])
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([0.0, math.cos(th), -math.sin(th)])
        return np.array([
            c + R_hept * (
                math.cos(math.pi / 2.0 + k * 2.0 * math.pi / 7.0) * u
                + math.sin(math.pi / 2.0 + k * 2.0 * math.pi / 7.0) * v
            )
            for k in range(7)
        ])

    x = np.array([1.109179, 1.542888, math.radians(35.712)], dtype=np.float64)

    def res(p: np.ndarray) -> np.ndarray:
        V = make_hept(p[0], p[1], p[2])
        return V[5] - R3_PPP @ V[6]

    for _ in range(40):
        f = res(x)
        if np.linalg.norm(f) < 1e-14:
            break
        J = np.column_stack([(res(x + 1e-8 * np.eye(3)[j]) - f) / 1e-8 for j in range(3)])
        x -= np.linalg.solve(J, f)

    return make_hept(x[0], x[1], x[2])


def build_polyhedron(V0: np.ndarray, orient_3fold: bool = True) -> Dict:
    """
    Generate the full 60-vertex, 126-edge, 68-face polyhedron from canonical
    regular heptagon V0 under tetrahedral rotations T.
    """
    T_rots = get_T_rotations()
    verts_list: List[np.ndarray] = []

    def add_v(pt: np.ndarray) -> int:
        for i, q in enumerate(verts_list):
            if float(np.linalg.norm(pt - q)) < 1e-5:
                return i
        verts_list.append(pt.copy())
        return len(verts_list) - 1

    def orient_out(idxs: List[int]) -> List[int]:
        pts = np.array([verts_list[i] for i in idxs])
        c = pts.mean(axis=0)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if float(np.dot(n, c)) < 0.0:
            return list(reversed(idxs))
        return list(idxs)

    def collect_orbit(seed_polys: List[List[np.ndarray]]) -> List[List[int]]:
        seen = set()
        out = []
        for poly in seed_polys:
            arr = np.array(poly, dtype=np.float64)
            for M in T_rots:
                pts = (M @ arr.T).T
                idxs = orient_out([add_v(pt) for pt in pts])
                key = tuple(sorted(idxs))
                if key not in seen:
                    seen.add(key)
                    out.append(idxs)
        return out

    hepts = [orient_out([add_v(pt) for pt in (M @ V0.T).T]) for M in T_rots]
    big_tris = collect_orbit([
        [V0[5], V0[6], R3_PPP.T @ V0[6]],
        [V0[2], V0[1], R3_MPP.T @ V0[1]],
    ])
    small_tris = collect_orbit([
        [V0[4], C2_Z @ V0[3], R3_PPP @ V0[0]],
    ])
    elong_side = collect_orbit([
        [V0[5], V0[4], R3_PPP @ V0[0]],
        [V0[2], V0[3], R3_MPP @ V0[0]],
    ])
    elong_bridge = collect_orbit([
        [V0[3], V0[4], C2_Z @ V0[3]],
    ])

    # Identify the 6 bridge diagonals explicitly so the UI can toggle them cleanly
    bridge_diag_set = set()
    for M in T_rots:
        a = add_v(M @ V0[3])
        b = add_v(M @ (C2_Z @ V0[3]))
        bridge_diag_set.add((min(a, b), max(a, b)))

    verts = np.array(verts_list, dtype=np.float64)
    if orient_3fold:
        verts = (align_3fold_to_Y() @ verts.T).T

    # Topology & geometry diagnostics
    all_faces = hepts + big_tris + small_tris + elong_side + elong_bridge
    dir_edges = Counter()
    undir_edges = set()
    for f in all_faces:
        nf = len(f)
        for i in range(nf):
            a, b = f[i], f[(i + 1) % nf]
            dir_edges[(a, b)] += 1
            undir_edges.add((min(a, b), max(a, b)))

    bad_edges = sum(1 for e, c in dir_edges.items() if c != 1 or dir_edges[(e[1], e[0])] != 1)
    radii = np.linalg.norm(verts, axis=1)

    def tri_edges(face: List[int]) -> List[float]:
        return sorted(
            round(float(np.linalg.norm(verts[face[i]] - verts[face[(i + 1) % 3]])), 4)
            for i in range(3)
        )

    h_angs = heptagon_angles_deg(np.array([verts[i] for i in hepts[0]]))
    outer_edges = sorted(undir_edges - bridge_diag_set)
    bridge_diags = sorted(bridge_diag_set)

    return {
        "verts": verts,
        "hepts": hepts,
        "big_tris": big_tris,
        "small_tris": small_tris,
        "elong_side": elong_side,
        "elong_bridge": elong_bridge,
        "outer_edges": outer_edges,
        "bridge_diags": bridge_diags,
        "stats": {
            "V": int(len(verts)),
            "E": int(len(undir_edges)),
            "F": int(len(all_faces)),
            "euler": int(len(verts) - len(undir_edges) + len(all_faces)),
            "bad_edges": int(bad_edges),
            "r_min": round(float(radii.min()), 5),
            "r_max": round(float(radii.max()), 5),
            "hept_ang_min": round(float(min(h_angs)), 2),
            "hept_ang_max": round(float(max(h_angs)), 2),
            "small_tri_edges": tri_edges(small_tris[0]),
            "elong_side_edges": tri_edges(elong_side[0]),
            "elong_bridge_edges": tri_edges(elong_bridge[0]),
        },
    }


def export_obj(mesh: Dict, path: Path) -> None:
    verts = mesh["verts"]
    groups = [
        ("heptagons", mesh["hepts"]),
        ("big_triangles", mesh["big_tris"]),
        ("small_triangles", mesh["small_tris"]),
        ("elongated_side", mesh["elong_side"]),
        ("elongated_bridge", mesh["elong_bridge"]),
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# 12-Heptagon Star-Pair Polyhedron (Th, V=60, E=126, F=68)\n")
        for v in verts:
            fh.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        for gname, flist in groups:
            fh.write(f"g {gname}\n")
            for f in flist:
                fh.write("f " + " ".join(str(i + 1) for i in f) + "\n")


def export_stl(mesh: Dict, path: Path) -> None:
    verts = mesh["verts"]
    all_faces = (
        mesh["hepts"] + mesh["big_tris"] + mesh["small_tris"]
        + mesh["elong_side"] + mesh["elong_bridge"]
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("solid hepta_polyhedron\n")
        for f in all_faces:
            p0 = verts[f[0]]
            for i in range(1, len(f) - 1):
                p1, p2 = verts[f[i]], verts[f[i + 1]]
                n = np.cross(p1 - p0, p2 - p0)
                nl = float(np.linalg.norm(n))
                if nl > 1e-12:
                    n = n / nl
                fh.write(f"  facet normal {n[0]:.8f} {n[1]:.8f} {n[2]:.8f}\n")
                fh.write("    outer loop\n")
                for p in (p0, p1, p2):
                    fh.write(f"      vertex {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
                fh.write("    endloop\n")
                fh.write("  endfacet\n")
        fh.write("endsolid hepta_polyhedron\n")


def serialize_mesh(mesh: Dict) -> Dict:
    return {
        "symmetry": "Pyritohedral Th (order 24)",
        "verts": np.round(mesh["verts"], 6).tolist(),
        "hepts": mesh["hepts"],
        "big_tris": mesh["big_tris"],
        "small_tris": mesh["small_tris"],
        "elong_side": mesh["elong_side"],
        "elong_bridge": mesh["elong_bridge"],
        "outer_edges": mesh["outer_edges"],
        "bridge_diags": mesh["bridge_diags"],
        "stats": mesh["stats"],
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
<title>Pyritohedral Polyhedron Viewer</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; height: 100dvh;
    overflow: hidden; overscroll-behavior: none;
    background: #0e1116; color: #e6edf3;
    font-family: system-ui, -apple-system, sans-serif;
    -webkit-tap-highlight-color: transparent;
  }
  canvas {
    display: block; width: 100%; height: 100%;
    cursor: grab; touch-action: none;
    user-select: none; -webkit-user-select: none;
  }
  canvas:active { cursor: grabbing; }
  #hud {
    position: fixed; top: 12px; left: 12px; padding: 10px 12px;
    background: rgba(18, 22, 30, 0.88); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px; font-size: 13px; line-height: 1.5; width: 345px;
    max-height: calc(100vh - 24px); max-height: calc(100dvh - 24px);
    display: flex; flex-direction: column;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    z-index: 10;
  }
  #hud.collapsed { padding: 6px; }
  .hud-top {
    display: flex; align-items: stretch; gap: 6px; flex-shrink: 0;
  }
  #hud:not(.collapsed) .hud-top { margin-bottom: 10px; }
  .hud-toggle {
    flex-shrink: 0; width: 36px; padding: 0;
    display: inline-flex; align-items: center; justify-content: center;
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 7px; color: #cbd5e1;
  }
  .hud-toggle:hover { background: rgba(255,255,255,0.12); color: #fff; }
  .hud-toggle.active { background: #2563eb; border-color: #3b82f6; color: #fff; }
  .hud-toggle svg { width: 17px; height: 17px; display: block; }
  .hud-body {
    overflow-y: auto; -webkit-overflow-scrolling: touch;
    overscroll-behavior: contain; touch-action: pan-y;
    flex: 1 1 auto; min-height: 0;
  }
  #hud.collapsed .hud-body { display: none; }
  .shape-tabs {
    flex: 1 1 auto; min-width: 0;
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px;
    padding: 3px;
    background: rgba(255,255,255,0.05); border-radius: 7px;
    border: 1px solid rgba(255,255,255,0.08);
  }
  .shape-tab {
    background: transparent; color: #9fb0c3; border: none;
    border-radius: 5px; padding: 6px 8px; font-size: 12px; font-weight: 500;
    cursor: pointer; transition: background 0.15s, color 0.15s;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .shape-tab:hover { background: rgba(255,255,255,0.07); color: #e6edf3; }
  .shape-tab.active { background: #2563eb; color: #fff; }
  #rectControls {
    position: fixed; left: 50%; transform: translateX(-50%);
    bottom: 12px; bottom: max(12px, env(safe-area-inset-bottom, 0px));
    width: min(360px, calc(100vw - 24px));
    padding: 8px 12px;
    background: rgba(18, 22, 30, 0.88); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    z-index: 10;
  }
  .slider-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: #cbd5e1; margin-bottom: 4px;
  }
  .slider-val {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    color: #7dd3fc; font-weight: 600;
  }
  #rectControls input[type="range"] {
    width: 100%; accent-color: #38bdf8; cursor: pointer;
    height: 24px; touch-action: pan-x;
  }
  .presets {
    display: flex; gap: 5px; margin-top: 6px; flex-wrap: wrap;
  }
  .presets button {
    padding: 4px 7px; font-size: 11px; flex: 1; min-width: 60px;
  }
  .hidden { display: none !important; }
  #hud .stats {
    color: #9fb0c3; font-size: 11.5px; margin: 2px 0 8px; padding: 7px 8px;
    background: rgba(255,255,255,0.04); border-radius: 5px; white-space: pre-line;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    overflow-x: auto;
  }
  .legend {
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px 8px;
    margin: 6px 0 8px; font-size: 11.5px; color: #cbd5e1;
  }
  .leg-item { display: flex; align-items: center; gap: 6px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; border: 1px solid rgba(255,255,255,0.25); flex-shrink: 0; }
  #hud label.chk {
    display: flex; align-items: center; gap: 8px; margin: 4px 0;
    cursor: pointer; user-select: none; font-size: 12.5px;
  }
  #hud label.chk input[type="checkbox"] {
    width: 15px; height: 15px; flex-shrink: 0; accent-color: #38bdf8;
  }
  #hud .btns { margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    background: #1f2937; color: #e6edf3; border: 1px solid #374151;
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
    touch-action: manipulation;
  }
  button:hover { background: #2d3b4e; }
  button:active { background: #37475e; }
  .hint { color: #7d8b99; font-size: 11px; margin-top: 8px; }
  #mobileHint {
    display: none;
    position: fixed; left: 50%; transform: translateX(-50%);
    bottom: 12px; bottom: max(12px, env(safe-area-inset-bottom, 0px));
    padding: 6px 12px; border-radius: 999px;
    background: rgba(18, 22, 30, 0.72); border: 1px solid rgba(255,255,255,0.1);
    color: #9fb0c3; font-size: 11.5px; white-space: nowrap;
    pointer-events: none; transition: opacity 0.4s ease, bottom 0.2s ease;
    backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
  }
  body.has-bottom-slider #mobileHint {
    bottom: 116px; bottom: calc(112px + max(8px, env(safe-area-inset-bottom, 0px)));
  }
  #mobileHint.fade { opacity: 0; }
  #webglError {
    display: none; position: fixed; inset: 0;
    align-items: center; justify-content: center; padding: 24px;
    text-align: center; background: #0e1116; color: #e6edf3; z-index: 100;
  }
  @media (max-width: 720px) {
    #hud {
      top: 8px; top: max(8px, env(safe-area-inset-top, 0px));
      left: 8px; left: max(8px, env(safe-area-inset-left, 0px));
      right: 8px; right: max(8px, env(safe-area-inset-right, 0px));
      width: auto; max-width: 460px; margin: 0 auto;
      padding: 8px 10px;
      max-height: calc(100vh - 16px);
      max-height: calc(100dvh - max(16px, env(safe-area-inset-top, 0px) + env(safe-area-inset-bottom, 0px)));
    }
    body.has-bottom-slider #hud {
      max-height: calc(100vh - 134px);
      max-height: calc(100dvh - 126px - env(safe-area-inset-top, 0px) - env(safe-area-inset-bottom, 0px));
    }
    #hud.collapsed { padding: 5px; }
    .shape-tab { padding: 8px 6px; font-size: 12.5px; }
    .hud-toggle { width: 40px; }
    .hud-toggle svg { width: 18px; height: 18px; }
    #rectControls {
      left: 8px; left: max(8px, env(safe-area-inset-left, 0px));
      right: 8px; right: max(8px, env(safe-area-inset-right, 0px));
      bottom: 8px; bottom: max(8px, env(safe-area-inset-bottom, 0px));
      transform: none; width: auto; max-width: 460px; margin: 0 auto;
      padding: 8px 10px;
    }
    #rectControls input[type="range"] { height: 30px; }
    .presets button { padding: 7px 6px; font-size: 12px; }
    #hud label.chk { padding: 4px 0; font-size: 13px; }
    #hud label.chk input[type="checkbox"] { width: 18px; height: 18px; }
    #hud .btns button { flex: 1 1 auto; padding: 9px 10px; font-size: 13px; }
    #mobileHint { display: block; }
  }
  @media (max-height: 520px) and (min-width: 560px) {
    #hud {
      top: 8px; top: max(8px, env(safe-area-inset-top, 0px));
      left: 8px; left: max(8px, env(safe-area-inset-left, 0px));
      right: auto; margin: 0;
      width: min(320px, calc(100vw - 16px));
      padding: 8px 10px;
      max-height: calc(100vh - 16px);
      max-height: calc(100dvh - max(16px, env(safe-area-inset-top, 0px) + env(safe-area-inset-bottom, 0px)));
    }
    #hud.collapsed { padding: 5px; }
    #rectControls {
      left: 50%; right: auto; transform: translateX(-50%);
      bottom: 8px; bottom: max(8px, env(safe-area-inset-bottom, 0px));
      width: min(340px, calc(100vw - 16px)); margin: 0;
    }
    #mobileHint { display: block; }
  }
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="webglError">WebGL is not available on this device or browser. Please enable hardware acceleration or try another browser.</div>
<div id="hud">
  <div class="hud-top">
    <div class="shape-tabs" id="shapeTabs" role="tablist" aria-label="Choose shape">
      <button class="shape-tab active" id="tabHept" role="tab" aria-selected="true">12 Heptagons</button>
      <button class="shape-tab" id="tabRect" role="tab" aria-selected="false">12 Rectangles</button>
    </div>
    <button type="button" id="btnToggleHud" class="hud-toggle active" aria-expanded="true" aria-controls="hudBody" aria-label="Toggle controls" title="Controls">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <line x1="4" y1="6" x2="20" y2="6"/><circle cx="9" cy="6" r="2" fill="currentColor"/>
        <line x1="4" y1="12" x2="20" y2="12"/><circle cx="15" cy="12" r="2" fill="currentColor"/>
        <line x1="4" y1="18" x2="20" y2="18"/><circle cx="10" cy="18" r="2" fill="currentColor"/>
      </svg>
    </button>
  </div>

  <div id="hudBody" class="hud-body">
    <div class="stats" id="stats">Loading...</div>

    <div class="legend" id="legend"></div>

    <label class="chk"><input type="checkbox" id="chkFaces" checked /> Show solid faces</label>
    <label class="chk"><input type="checkbox" id="chkColorType" checked /> Color by face type (uncheck = paper white)</label>
    <label class="chk"><input type="checkbox" id="chkEdges" checked /> Show edges</label>
    <label class="chk" id="rowBridgeDiag"><input type="checkbox" id="chkBridgeDiag" checked /> Show bridge diagonals (star split)</label>
    <label class="chk"><input type="checkbox" id="chkVerts" /> <span id="lblVerts">Show 60 vertices</span></label>
    <label class="chk"><input type="checkbox" id="chkAxes" /> Show XYZ axes</label>

    <div class="btns">
      <button id="btnReset">Reset view</button>
      <button id="btnSpin">Stop spin</button>
      <button id="btnObj">Download OBJ</button>
    </div>
    <div class="hint" id="hint">Left-drag: rotate &bull; Right-drag / Shift+drag: pan &bull; Wheel: zoom</div>
  </div>
</div>

<div class="slider-box hidden" id="rectControls">
  <div class="slider-head">
    <span>Regular &Delta; size</span>
    <span class="slider-val" id="triSizeVal">34%</span>
  </div>
  <input type="range" id="triSizeSlider" min="0" max="100" step="1" value="34" />
  <div class="presets">
    <button type="button" data-tri="0">0% Prisms</button>
    <button type="button" data-tri="34">34%</button>
    <button type="button" data-tri="50">50%</button>
    <button type="button" data-tri="100">100% Octa</button>
  </div>
</div>
<div id="mobileHint">1 finger: rotate &bull; 2 fingers: zoom &amp; pan</div>

<script>
const MESH = __MESH_JSON__;

const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl", { antialias: true, alpha: false, powerPreference: "high-performance" })
  || canvas.getContext("experimental-webgl", { antialias: true });
if (!gl) {
  document.getElementById("webglError").style.display = "flex";
  throw new Error("WebGL not supported");
}

const faceVS = `
  attribute vec3 aPos;
  attribute vec3 aNormal;
  attribute vec3 aColor;
  uniform mat4 uMVP;
  uniform mat3 uNormalMat;
  varying vec3 vNormal;
  varying vec3 vColor;
  void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    vNormal = normalize(uNormalMat * aNormal);
    vColor = aColor;
  }
`;
const faceFS = `
  precision mediump float;
  varying vec3 vNormal;
  varying vec3 vColor;
  uniform float uAlpha;
  void main() {
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;
    vec3 l1 = normalize(vec3(0.45, 0.78, 0.65));
    vec3 l2 = normalize(vec3(-0.65, -0.35, 0.45));
    float d1 = max(dot(n, l1), 0.0);
    float d2 = max(dot(n, l2), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    float shade = 0.28 + 0.58 * d1 + 0.22 * d2 + 0.12 * hemi;
    gl_FragColor = vec4(vColor * min(shade, 1.08), uAlpha);
  }
`;

const lineVS = `
  attribute vec3 aPos;
  uniform mat4 uMVP;
  uniform float uPointSize;
  void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = uPointSize;
  }
`;
const lineFS = `
  precision mediump float;
  uniform vec4 uColor;
  void main() {
    gl_FragColor = uColor;
  }
`;

function makeProgram(vs, fs) {
  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  return p;
}

const faceProg = makeProgram(faceVS, faceFS);
const lineProg = makeProgram(lineVS, lineFS);

const fLoc = {
  aPos: gl.getAttribLocation(faceProg, "aPos"),
  aNormal: gl.getAttribLocation(faceProg, "aNormal"),
  aColor: gl.getAttribLocation(faceProg, "aColor"),
  uMVP: gl.getUniformLocation(faceProg, "uMVP"),
  uNormalMat: gl.getUniformLocation(faceProg, "uNormalMat"),
  uAlpha: gl.getUniformLocation(faceProg, "uAlpha"),
};
const lLoc = {
  aPos: gl.getAttribLocation(lineProg, "aPos"),
  uMVP: gl.getUniformLocation(lineProg, "uMVP"),
  uColor: gl.getUniformLocation(lineProg, "uColor"),
  uPointSize: gl.getUniformLocation(lineProg, "uPointSize"),
};

const faceBuf = { buf: gl.createBuffer(), count: 0 };
const outerEdgeBuf = { buf: gl.createBuffer(), count: 0 };
const bridgeEdgeBuf = { buf: gl.createBuffer(), count: 0 };
const vertBuf = { buf: gl.createBuffer(), count: 0 };
const axisX = { buf: gl.createBuffer(), count: 2 };
const axisY = { buf: gl.createBuffer(), count: 2 };
const axisZ = { buf: gl.createBuffer(), count: 2 };

function sub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function dot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function norm(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }

// Auto-detect whether MESH uses align_3fold_to_Y() (default) or cubic axes,
// so all 8 octahedron regular triangles & Th symmetry axes match identically on switch.
const IS_3FOLD_ALIGNED = MESH.big_tris.some(f => {
  const n = norm(cross(sub(MESH.verts[f[1]], MESH.verts[f[0]]), sub(MESH.verts[f[2]], MESH.verts[f[0]])));
  return Math.abs(Math.abs(n[1]) - 1) < 1e-3;
});
const S2 = Math.SQRT2, S3 = Math.sqrt(3), S6 = Math.sqrt(6);
const R_3FOLD_Y = [
  [ 1 / S2, -1 / S2,  0      ],
  [ 1 / S3,  1 / S3,  1 / S3 ],
  [-1 / S6, -1 / S6,  2 / S6 ],
];
function alignToHeptFrame(p, scale = 1.0) {
  if (!IS_3FOLD_ALIGNED) return [p[0] * scale, p[1] * scale, p[2] * scale];
  return [
    (R_3FOLD_Y[0][0]*p[0] + R_3FOLD_Y[0][1]*p[1] + R_3FOLD_Y[0][2]*p[2]) * scale,
    (R_3FOLD_Y[1][0]*p[0] + R_3FOLD_Y[1][1]*p[1] + R_3FOLD_Y[1][2]*p[2]) * scale,
    (R_3FOLD_Y[2][0]*p[0] + R_3FOLD_Y[2][1]*p[1] + R_3FOLD_Y[2][2]*p[2]) * scale,
  ];
}

// Build the pyritohedral (Th) 12-rectangle / 8-regular-triangle / 12-right-triangle polyhedron.
// Parameter sPct in [0, 100] is the side length of the 8 regular triangles as % of the full
// octahedron |x|+|y|+|z| = 1 (100% = full octahedron, 0% = 6 triangular prisms on a cube).
const RECT_VIEW_SCALE = 2.35;
function buildRectOctaMesh(sPct) {
  const s = Math.max(0, Math.min(100, sPct)) / 100;
  const a = (1 - s) / 3;
  const c = 1 - a;
  const b = 1 - 2 * a;

  const cubicVerts = [];
  const vmap = new Map();
  function addV(p) {
    const key = Math.round(p[0]*1e7) + "," + Math.round(p[1]*1e7) + "," + Math.round(p[2]*1e7);
    let id = vmap.get(key);
    if (id === undefined) {
      id = cubicVerts.length;
      vmap.set(key, id);
      cubicVerts.push(p);
    }
    return id;
  }
  function orientFace(pts, desiredN) {
    const raw = pts.map(addV);
    const clean = [];
    for (let i = 0; i < raw.length; i++) {
      if (clean.length === 0 || clean[clean.length - 1] !== raw[i]) clean.push(raw[i]);
    }
    if (clean.length > 1 && clean[0] === clean[clean.length - 1]) clean.pop();
    if (clean.length < 3) return null;
    // Find first non-collinear triple to compute face normal reliably
    let n = [0, 0, 0];
    for (let i = 1; i < clean.length - 1; i++) {
      const cr = cross(sub(cubicVerts[clean[i]], cubicVerts[clean[0]]), sub(cubicVerts[clean[i+1]], cubicVerts[clean[0]]));
      if (dot(cr, cr) > 1e-16) { n = cr; break; }
    }
    if (dot(n, n) < 1e-16) return null;
    if (dot(n, desiredN) < 0) clean.reverse();
    return clean;
  }
  function cyc(p, k) {
    if (k === 0) return p;
    if (k === 1) return [p[2], p[0], p[1]];
    return [p[1], p[2], p[0]];
  }

  const greens = [];
  const rects = [];
  const rectsTopo = [];
  const oranges = [];

  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const f = orientFace([
          [sx * b, sy * a, sz * a],
          [sx * a, sy * b, sz * a],
          [sx * a, sy * a, sz * b],
        ], [sx, sy, sz]);
        if (f) greens.push(f);
      }
    }
  }

  for (let k = 0; k < 3; k++) {
    for (const sz of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const dn = cyc([0, sy, sz], k);
        const fq = orientFace([
          cyc([-a, 0, sz * c], k),
          cyc([+a, 0, sz * c], k),
          cyc([+a, sy * b, sz * a], k),
          cyc([-a, sy * b, sz * a], k),
        ], dn);
        const ft = orientFace([
          cyc([-a, 0, sz * c], k),
          cyc([+a, 0, sz * c], k),
          cyc([+a, sy * a, sz * b], k),
          cyc([+a, sy * b, sz * a], k),
          cyc([-a, sy * b, sz * a], k),
          cyc([-a, sy * a, sz * b], k),
        ], dn);
        if (fq) rects.push(fq);
        if (ft) rectsTopo.push(ft);
      }
      for (const sx of [-1, 1]) {
        const dn = cyc([sx, 0, 0], k);
        const fo = orientFace([
          cyc([sx * a, 0, sz * c], k),
          cyc([sx * a, +a, sz * b], k),
          cyc([sx * a, -a, sz * b], k),
        ], dn);
        if (fo) oranges.push(fo);
      }
    }
  }

  // Compact to only referenced vertices
  const allTopo = [...greens, ...rectsTopo, ...oranges];
  const remap = new Map();
  const compactCubic = [];
  function mapIdx(id) {
    let nid = remap.get(id);
    if (nid === undefined) {
      nid = compactCubic.length;
      remap.set(id, nid);
      compactCubic.push(cubicVerts[id]);
    }
    return nid;
  }
  const remappedGreens = greens.map(f => f.map(mapIdx));
  const remappedRects = rects.map(f => f.map(mapIdx));
  const remappedRectsTopo = rectsTopo.map(f => f.map(mapIdx));
  const remappedOranges = oranges.map(f => f.map(mapIdx));

  // Extract unique undirected edges from topological manifold faces
  const edgeSet = new Map();
  for (const f of [...remappedGreens, ...remappedRectsTopo, ...remappedOranges]) {
    for (let i = 0; i < f.length; i++) {
      const u = f[i], v = f[(i + 1) % f.length];
      const lo = Math.min(u, v), hi = Math.max(u, v);
      const ek = lo + "," + hi;
      if (!edgeSet.has(ek)) edgeSet.set(ek, [lo, hi]);
    }
  }
  const outerEdges = Array.from(edgeSet.values());

  // Transform vertices into world space (matched to heptagon frame & visual scale)
  const vertsWorld = compactCubic.map(p => alignToHeptFrame(p, RECT_VIEW_SCALE));
  const vertsUnit = compactCubic.map(p => alignToHeptFrame(p, 1.0));

  const V = compactCubic.length;
  const E = outerEdges.length;
  const F = remappedGreens.length + remappedRectsTopo.length + remappedOranges.length;
  const greenSide = s * S2;
  const rectW = 2 * a;
  const rectL = b * S2;
  const rightLeg = a * S2;
  const rightHyp = 2 * a;

  return {
    symmetry: "Pyritohedral Th (order 24)",
    verts: vertsWorld,
    vertsUnit,
    greens: remappedGreens,
    rects: remappedRects,
    rectsTopo: remappedRectsTopo,
    oranges: remappedOranges,
    outer_edges: outerEdges,
    stats: {
      V, E, F, euler: V - E + F,
      sPct,
      greenSide,
      rectW,
      rectL,
      rightLeg,
      rightHyp,
      nGreens: remappedGreens.length,
      nRects: remappedRects.length,
      nOranges: remappedOranges.length,
    },
  };
}

const COLORS_TYPED = {
  hept:         [0.26, 0.48, 0.84],
  big:          [0.44, 0.70, 0.43],
  small:        [0.91, 0.57, 0.20],
  elong_side:   [0.60, 0.64, 0.70],
  elong_bridge: [0.52, 0.56, 0.62],
};
const COLORS_PAPER = {
  hept:         [0.93, 0.92, 0.89],
  big:          [0.89, 0.89, 0.86],
  small:        [0.86, 0.85, 0.82],
  elong_side:   [0.91, 0.90, 0.87],
  elong_bridge: [0.90, 0.89, 0.86],
};
const COLORS_RECT_TYPED = {
  rect:   [0.26, 0.48, 0.84],
  green:  [0.44, 0.70, 0.43],
  orange: [0.91, 0.57, 0.20],
};
const COLORS_RECT_PAPER = {
  rect:   [0.92, 0.91, 0.88],
  green:  [0.89, 0.89, 0.86],
  orange: [0.85, 0.84, 0.81],
};

function uploadSimple(obj, arr, strideFloats) {
  gl.bindBuffer(gl.ARRAY_BUFFER, obj.buf);
  gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
  obj.count = arr.length / strideFloats;
}

const hudEl = document.getElementById("hud");
const btnToggleHud = document.getElementById("btnToggleHud");
const hintEl = document.getElementById("hint");
const mobileHintEl = document.getElementById("mobileHint");
const statsEl = document.getElementById("stats");
const legendEl = document.getElementById("legend");
const tabHept = document.getElementById("tabHept");
const tabRect = document.getElementById("tabRect");
const rectControls = document.getElementById("rectControls");
const triSizeSlider = document.getElementById("triSizeSlider");
const triSizeVal = document.getElementById("triSizeVal");
const rowBridgeDiag = document.getElementById("rowBridgeDiag");
const lblVerts = document.getElementById("lblVerts");

const chkFaces = document.getElementById("chkFaces");
const chkColorType = document.getElementById("chkColorType");
const chkEdges = document.getElementById("chkEdges");
const chkBridgeDiag = document.getElementById("chkBridgeDiag");
const chkVerts = document.getElementById("chkVerts");
const chkAxes = document.getElementById("chkAxes");

function setHudCollapsed(collapsed) {
  hudEl.classList.toggle("collapsed", collapsed);
  btnToggleHud.classList.toggle("active", !collapsed);
  btnToggleHud.setAttribute("aria-expanded", String(!collapsed));
  btnToggleHud.setAttribute("aria-label", collapsed ? "Show controls" : "Hide controls");
  btnToggleHud.title = collapsed ? "Show controls" : "Hide controls";
}
btnToggleHud.addEventListener("click", () => {
  setHudCollapsed(!hudEl.classList.contains("collapsed"));
});
const isCompactScreen = window.matchMedia("(max-width: 720px), (max-height: 520px)").matches;
const isTouchDevice = window.matchMedia("(pointer: coarse)").matches || ("ontouchstart" in window);
if (isCompactScreen) setHudCollapsed(true);
if (isTouchDevice) {
  hintEl.textContent = "1 finger: rotate \u2022 2 fingers: zoom & pan";
}

let currentShape = "hept"; // "hept" | "rect"
let rectTriPct = 34;
let currentRectMesh = null;

const currentRadius = MESH.stats.r_max;
let yaw = 0.52, pitch = 0.34, dist = currentRadius * 2.95, panX = 0, panY = 0;
let autoSpin = true;

function packEdges(verts, elist) {
  const arr = new Float32Array(elist.length * 6);
  let o = 0;
  for (let i = 0; i < elist.length; i++) {
    const pa = verts[elist[i][0]], pb = verts[elist[i][1]];
    arr[o++] = pa[0]; arr[o++] = pa[1]; arr[o++] = pa[2];
    arr[o++] = pb[0]; arr[o++] = pb[1]; arr[o++] = pb[2];
  }
  return arr;
}

function buildGeometry() {
  const faceFloats = [];
  function pushGroup(verts, flist, col, useCentroidFan = false) {
    for (let i = 0; i < flist.length; i++) {
      const f = flist[i];
      if (f.length < 3) continue;
      // Compute face normal from first non-collinear triple
      let n = [0, 0, 1];
      for (let k = 1; k < f.length - 1; k++) {
        const cr = cross(sub(verts[f[k]], verts[f[0]]), sub(verts[f[k + 1]], verts[f[0]]));
        if (dot(cr, cr) > 1e-16) { n = norm(cr); break; }
      }
      if (useCentroidFan && f.length > 3) {
        const ctr = [0, 0, 0];
        for (let k = 0; k < f.length; k++) {
          ctr[0] += verts[f[k]][0];
          ctr[1] += verts[f[k]][1];
          ctr[2] += verts[f[k]][2];
        }
        ctr[0] /= f.length; ctr[1] /= f.length; ctr[2] /= f.length;
        for (let k = 0; k < f.length; k++) {
          const tri = [ctr, verts[f[k]], verts[f[(k + 1) % f.length]]];
          for (let t = 0; t < 3; t++) {
            const p = tri[t];
            faceFloats.push(p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2]);
          }
        }
      } else {
        const p0 = verts[f[0]];
        for (let k = 1; k < f.length - 1; k++) {
          const tri = [p0, verts[f[k]], verts[f[k + 1]]];
          for (let t = 0; t < 3; t++) {
            const p = tri[t];
            faceFloats.push(p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2]);
          }
        }
      }
    }
  }

  let verts;
  if (currentShape === "hept") {
    verts = MESH.verts;
    const pal = chkColorType.checked ? COLORS_TYPED : COLORS_PAPER;
    pushGroup(verts, MESH.hepts, pal.hept);
    pushGroup(verts, MESH.big_tris, pal.big);
    pushGroup(verts, MESH.small_tris, pal.small);
    pushGroup(verts, MESH.elong_side, pal.elong_side);
    pushGroup(verts, MESH.elong_bridge, pal.elong_bridge);
    uploadSimple(faceBuf, new Float32Array(faceFloats), 9);
    uploadSimple(outerEdgeBuf, packEdges(verts, MESH.outer_edges), 3);
    uploadSimple(bridgeEdgeBuf, packEdges(verts, MESH.bridge_diags), 3);

    legendEl.innerHTML =
      `<div class="leg-item"><span class="swatch" style="background:#427ad6;"></span>Heptagons (12)</div>` +
      `<div class="leg-item"><span class="swatch" style="background:#70b36e;"></span>Regular &Delta; (8)</div>` +
      `<div class="leg-item"><span class="swatch" style="background:#e89133;"></span>Small Star &Delta; (12)</div>` +
      `<div class="leg-item"><span class="swatch" style="background:#99a3b3;"></span>Elongated &Delta; (36)</div>`;
    lblVerts.textContent = `Show ${MESH.stats.V} vertices`;
    rowBridgeDiag.classList.remove("hidden");
    rectControls.classList.add("hidden");
    document.body.classList.remove("has-bottom-slider");

    const st = MESH.stats;
    statsEl.textContent =
      `${MESH.symmetry}\n` +
      `V=${st.V}  E=${st.E}  F=${st.F}  (V-E+F=${st.euler})\n` +
      `Vertex radius: R = ${st.r_min.toFixed(4)} (all 60 equal)\n` +
      `Heptagon angles: ${st.hept_ang_min.toFixed(2)}° (exact regular)\n` +
      `Small tri: ${st.small_tri_edges.join(", ")}\n` +
      `Side elong: ${st.elong_side_edges.join(", ")}\n` +
      `Bridge tri: ${st.elong_bridge_edges.join(", ")}`;
  } else {
    currentRectMesh = buildRectOctaMesh(rectTriPct);
    verts = currentRectMesh.verts;
    const pal = chkColorType.checked ? COLORS_RECT_TYPED : COLORS_RECT_PAPER;
    pushGroup(verts, currentRectMesh.rectsTopo, pal.rect, true);
    pushGroup(verts, currentRectMesh.greens, pal.green);
    pushGroup(verts, currentRectMesh.oranges, pal.orange);
    uploadSimple(faceBuf, new Float32Array(faceFloats), 9);
    uploadSimple(outerEdgeBuf, packEdges(verts, currentRectMesh.outer_edges), 3);
    uploadSimple(bridgeEdgeBuf, new Float32Array(0), 3);

    const st = currentRectMesh.stats;
    legendEl.innerHTML =
      `<div class="leg-item"><span class="swatch" style="background:#427ad6;"></span>Rectangles (${st.nRects})</div>` +
      `<div class="leg-item"><span class="swatch" style="background:#70b36e;"></span>Regular &Delta; (${st.nGreens})</div>` +
      `<div class="leg-item"><span class="swatch" style="background:#e89133;"></span>Right 90&deg; &Delta; (${st.nOranges})</div>`;
    lblVerts.textContent = `Show ${st.V} vertices`;
    rowBridgeDiag.classList.add("hidden");
    rectControls.classList.remove("hidden");
    document.body.classList.add("has-bottom-slider");
    triSizeVal.textContent = `${st.sPct}%`;

    const modeLabel =
      st.sPct === 100 ? "Full regular octahedron" :
      st.sPct === 0   ? "6 triangular prisms on cube" :
                        "Octahedron + 6 triangular prisms";
    const rectInfo = st.nRects > 0
      ? `${st.rectW.toFixed(4)} × ${st.rectL.toFixed(4)} (ratio ${(Math.max(st.rectW, st.rectL) / Math.min(st.rectW, st.rectL)).toFixed(2)})`
      : `0 (collapsed to octa edges)`;
    const rightInfo = st.nOranges > 0
      ? `legs ${st.rightLeg.toFixed(4)}, hyp ${st.rightHyp.toFixed(4)}`
      : `0 (collapsed to octa verts)`;
    statsEl.textContent =
      `${currentRectMesh.symmetry}\n` +
      `V=${st.V}  E=${st.E}  F=${st.F}  (V-E+F=${st.euler})\n` +
      `State: ${modeLabel}\n` +
      `Regular Δ (${st.nGreens}): side = ${st.greenSide.toFixed(4)} (${st.sPct}%)\n` +
      `Rectangles (${st.nRects}): ${rectInfo}\n` +
      `Right 90° Δ (${st.nOranges}): ${rightInfo}`;
  }

  const vArr = new Float32Array(verts.length * 3);
  for (let i = 0, o = 0; i < verts.length; i++) {
    vArr[o++] = verts[i][0]; vArr[o++] = verts[i][1]; vArr[o++] = verts[i][2];
  }
  uploadSimple(vertBuf, vArr, 3);

  const axLen = currentRadius * 1.25;
  uploadSimple(axisX, new Float32Array([0,0,0, axLen,0,0]), 3);
  uploadSimple(axisY, new Float32Array([0,0,0, 0,axLen,0]), 3);
  uploadSimple(axisZ, new Float32Array([0,0,0, 0,0,axLen]), 3);
}

function setShape(shape) {
  if (currentShape === shape) return;
  currentShape = shape;
  const isHept = shape === "hept";
  tabHept.classList.toggle("active", isHept);
  tabHept.setAttribute("aria-selected", String(isHept));
  tabRect.classList.toggle("active", !isHept);
  tabRect.setAttribute("aria-selected", String(!isHept));
  // Preserve yaw, pitch, dist, panX, panY so the 8 regular triangles stay in the exact same orientation!
  buildGeometry();
}

tabHept.addEventListener("click", () => setShape("hept"));
tabRect.addEventListener("click", () => setShape("rect"));

triSizeSlider.addEventListener("input", () => {
  rectTriPct = Number(triSizeSlider.value);
  buildGeometry();
});
document.querySelectorAll(".presets button").forEach(btn => {
  btn.addEventListener("click", () => {
    rectTriPct = Number(btn.dataset.tri);
    triSizeSlider.value = String(rectTriPct);
    buildGeometry();
  });
});

chkColorType.addEventListener("change", buildGeometry);

document.getElementById("btnReset").onclick = () => {
  yaw = 0.52; pitch = 0.34; dist = currentRadius * 2.95; panX = 0; panY = 0;
};
const btnSpin = document.getElementById("btnSpin");
btnSpin.onclick = () => {
  autoSpin = !autoSpin;
  btnSpin.textContent = autoSpin ? "Stop spin" : "Auto-spin";
};

document.getElementById("btnObj").onclick = () => {
  let lines, filename;
  if (currentShape === "hept") {
    lines = ["# 12-Heptagon Star-Pair Polyhedron (Regular Heptagons, Th)"];
    for (const v of MESH.verts) lines.push(`v ${v[0]} ${v[1]} ${v[2]}`);
    const groups = [
      ["heptagons", MESH.hepts],
      ["big_triangles", MESH.big_tris],
      ["small_triangles", MESH.small_tris],
      ["elongated_side", MESH.elong_side],
      ["elongated_bridge", MESH.elong_bridge],
    ];
    for (const [name, flist] of groups) {
      lines.push(`g ${name}`);
      for (const f of flist) lines.push("f " + f.map(i => i + 1).join(" "));
    }
    filename = "hepta_polyhedron.obj";
  } else {
    const rm = currentRectMesh || buildRectOctaMesh(rectTriPct);
    lines = [`# 12-Rectangle Octahedron-Prism Polyhedron (Th, regular_tri=${rm.stats.sPct}%)`];
    for (const v of rm.vertsUnit) lines.push(`v ${v[0].toFixed(6)} ${v[1].toFixed(6)} ${v[2].toFixed(6)}`);
    const groups = [
      ["rectangles", rm.rects],
      ["regular_triangles", rm.greens],
      ["right_triangles", rm.oranges],
    ];
    for (const [name, flist] of groups) {
      if (flist.length === 0) continue;
      lines.push(`g ${name}`);
      for (const f of flist) lines.push("f " + f.map(i => i + 1).join(" "));
    }
    filename = `rect_octa_polyhedron_${rm.stats.sPct}pct.obj`;
  }
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

function mul4(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return out;
}
function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]); }
function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return new Float32Array([1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]); }
function translate(x, y, z) { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1]); }
function mat3FromMat4(m) { return new Float32Array([m[0],m[1],m[2], m[4],m[5],m[6], m[8],m[9],m[10]]); }

function getEffectiveDist() {
  const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
  return dist / Math.min(1, aspect);
}
function getWorldPerPx() {
  return (2 * getEffectiveDist() * Math.tan(Math.PI / 8)) / Math.max(1, canvas.clientHeight);
}

const activePointers = new Map();
let dragging = false, panMode = false, lx = 0, ly = 0;
let pinchDist = 0, pinchMidX = 0, pinchMidY = 0;
let hintDismissed = false;

function dismissMobileHint() {
  if (!hintDismissed && mobileHintEl) {
    hintDismissed = true;
    mobileHintEl.classList.add("fade");
  }
}

function initPinchState() {
  const pts = Array.from(activePointers.values());
  if (pts.length < 2) return;
  pinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
  pinchMidX = (pts[0].x + pts[1].x) * 0.5;
  pinchMidY = (pts[0].y + pts[1].y) * 0.5;
}

canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("touchmove", e => e.preventDefault(), { passive: false });
canvas.addEventListener("gesturestart", e => e.preventDefault(), { passive: false });
canvas.addEventListener("gesturechange", e => e.preventDefault(), { passive: false });

canvas.addEventListener("pointerdown", e => {
  if (e.pointerType === "mouse" && e.button !== 0 && e.button !== 1 && e.button !== 2) return;
  e.preventDefault();
  dismissMobileHint();
  try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });
  dragging = true;
  if (activePointers.size === 1) {
    panMode = (e.pointerType === "mouse") && (e.button === 2 || e.button === 1 || e.shiftKey);
    lx = e.clientX; ly = e.clientY;
  } else if (activePointers.size === 2) {
    panMode = false;
    initPinchState();
  }
});

canvas.addEventListener("pointermove", e => {
  const p = activePointers.get(e.pointerId);
  if (!p) return;
  e.preventDefault();
  p.x = e.clientX;
  p.y = e.clientY;

  if (activePointers.size === 1) {
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (panMode) {
      const scale = getWorldPerPx();
      panX += dx * scale;
      panY -= dy * scale;
    } else {
      const rotSens = e.pointerType === "touch" ? 0.008 : 0.0065;
      yaw += dx * rotSens;
      pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * rotSens));
    }
  } else if (activePointers.size >= 2) {
    const pts = Array.from(activePointers.values());
    const d = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    const mx = (pts[0].x + pts[1].x) * 0.5;
    const my = (pts[0].y + pts[1].y) * 0.5;
    if (pinchDist > 1 && d > 1) {
      dist *= pinchDist / d;
      dist = Math.max(0.8, Math.min(currentRadius * 18, dist));
    }
    const scale = getWorldPerPx();
    panX += (mx - pinchMidX) * scale;
    panY -= (my - pinchMidY) * scale;
    pinchDist = d;
    pinchMidX = mx;
    pinchMidY = my;
  }
});

function releasePointer(e) {
  if (!activePointers.has(e.pointerId)) return;
  activePointers.delete(e.pointerId);
  if (activePointers.size === 0) {
    dragging = false;
    panMode = false;
  } else if (activePointers.size === 1) {
    const rem = activePointers.values().next().value;
    lx = rem.x; ly = rem.y;
    panMode = false;
  } else {
    initPinchState();
  }
}
canvas.addEventListener("pointerup", releasePointer);
canvas.addEventListener("pointercancel", releasePointer);
canvas.addEventListener("lostpointercapture", releasePointer);
window.addEventListener("pointerup", releasePointer);
window.addEventListener("pointercancel", releasePointer);

canvas.addEventListener("wheel", e => {
  e.preventDefault();
  dist *= Math.exp(e.deltaY * 0.0011);
  dist = Math.max(0.8, Math.min(currentRadius * 18, dist));
}, { passive: false });

let currentDpr = 1;
function resize() {
  currentDpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(canvas.clientWidth * currentDpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * currentDpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    gl.viewport(0, 0, w, h);
  }
}

function drawLines(bufObj, mode, color, mvp, ptSize = 5.0) {
  if (bufObj.count === 0) return;
  gl.useProgram(lineProg);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufObj.buf);
  gl.enableVertexAttribArray(lLoc.aPos);
  gl.vertexAttribPointer(lLoc.aPos, 3, gl.FLOAT, false, 12, 0);
  gl.uniformMatrix4fv(lLoc.uMVP, false, mvp);
  gl.uniform4fv(lLoc.uColor, color);
  gl.uniform1f(lLoc.uPointSize, ptSize);
  gl.drawArrays(mode, 0, bufObj.count);
}

gl.enable(gl.DEPTH_TEST);
gl.enable(gl.BLEND);
gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
gl.enable(gl.POLYGON_OFFSET_FILL);
gl.polygonOffset(1.0, 1.0);

buildGeometry();

function frame() {
  resize();
  if (autoSpin && !dragging) yaw += 0.0055;
  gl.clearColor(0.055, 0.067, 0.086, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const aspect = canvas.width / Math.max(1, canvas.height);
  const effDist = dist / Math.min(1, aspect);
  const proj = perspective(Math.PI / 4, aspect, 0.1, 300.0);
  const rot = mul4(rotX(pitch), rotY(yaw));
  const view = mul4(translate(panX, panY, -effDist), rot);
  const mvp = mul4(proj, view);

  if (chkAxes.checked) {
    drawLines(axisX, gl.LINES, [0.95, 0.30, 0.30, 0.70], mvp);
    drawLines(axisY, gl.LINES, [0.30, 0.90, 0.45, 0.70], mvp);
    drawLines(axisZ, gl.LINES, [0.35, 0.60, 0.98, 0.70], mvp);
  }

  if (chkFaces.checked && faceBuf.count > 0) {
    gl.useProgram(faceProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, faceBuf.buf);
    gl.enableVertexAttribArray(fLoc.aPos);
    gl.vertexAttribPointer(fLoc.aPos, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(fLoc.aNormal);
    gl.vertexAttribPointer(fLoc.aNormal, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(fLoc.aColor);
    gl.vertexAttribPointer(fLoc.aColor, 3, gl.FLOAT, false, 36, 24);
    gl.uniformMatrix4fv(fLoc.uMVP, false, mvp);
    gl.uniformMatrix3fv(fLoc.uNormalMat, false, mat3FromMat4(rot));
    gl.uniform1f(fLoc.uAlpha, 1.0);
    gl.drawArrays(gl.TRIANGLES, 0, faceBuf.count);
    gl.disableVertexAttribArray(fLoc.aNormal);
    gl.disableVertexAttribArray(fLoc.aColor);
  }

  if (chkEdges.checked) {
    const edgeCol = chkFaces.checked
      ? (chkColorType.checked ? [0.06, 0.09, 0.13, 0.92] : [0.12, 0.12, 0.12, 0.95])
      : [0.35, 0.85, 0.95, 0.95];
    drawLines(outerEdgeBuf, gl.LINES, edgeCol, mvp);
    if (chkBridgeDiag.checked) {
      const diagCol = chkFaces.checked
        ? (chkColorType.checked ? [0.06, 0.09, 0.13, 0.78] : [0.18, 0.18, 0.18, 0.88])
        : [0.98, 0.57, 0.24, 0.95];
      drawLines(bridgeEdgeBuf, gl.LINES, diagCol, mvp);
    }
  }

  if (chkVerts.checked) {
    drawLines(vertBuf, gl.POINTS, [1.0, 0.95, 0.45, 0.95], mvp, 5.5 * currentDpr);
  }

  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def write_html(mesh: Dict, out_path: Path) -> None:
    html = HTML_TEMPLATE.replace("__MESH_JSON__", json.dumps(serialize_mesh(mesh)))
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & view the 12-heptagon star-pair polyhedron (Th).")
    parser.add_argument(
        "--axis",
        choices=["3fold", "cubic"],
        default="3fold",
        help="Vertical axis orientation (default: 3fold).",
    )
    parser.add_argument(
        "--out-html",
        type=Path,
        default=Path(__file__).resolve().parent / "hepta_polyhedron.html",
        help="Output HTML viewer path.",
    )
    parser.add_argument("--export-obj", type=Path, default=None, help="Optional .obj export path.")
    parser.add_argument("--export-stl", type=Path, default=None, help="Optional .stl export path.")
    parser.add_argument("--no-open", action="store_true", help="Generate HTML without launching the browser.")
    args = parser.parse_args()

    mesh = build_polyhedron(solve_regular_Th(), orient_3fold=(args.axis == "3fold"))
    st = mesh["stats"]
    print(f"12-Heptagon Star-Pair Polyhedron (Th, axis={args.axis})")
    print(f"  Topology : V={st['V']}, E={st['E']}, F={st['F']} (V-E+F={st['euler']}, bad_edges={st['bad_edges']})")
    print(f"  Faces    : 12 heptagons, 8 big triangles, 12 small triangles, 36 elongated triangles (6 star pairs)")
    print(f"  Radii    : min={st['r_min']}, max={st['r_max']}")
    print(f"  Hept ang : {st['hept_ang_min']}° .. {st['hept_ang_max']}° (regular = 128.57°)")
    print(f"  Small tri: {st['small_tri_edges']}")
    print(f"  Side tri : {st['elong_side_edges']}")
    print(f"  Bridge   : {st['elong_bridge_edges']}")

    if args.export_obj:
        export_obj(mesh, args.export_obj)
        print(f"Exported OBJ: {args.export_obj}")
    if args.export_stl:
        export_stl(mesh, args.export_stl)
        print(f"Exported STL: {args.export_stl}")

    write_html(mesh, args.out_html)
    print(f"Wrote interactive viewer: {args.out_html}")
    if not args.no_open:
        webbrowser.open(args.out_html.as_uri())


if __name__ == "__main__":
    main()
