# =============================================================================
# EMerge Simulation Template: WAV-CMP-02 - WR90 Multi-Hole Directional Broadwall Coupler
#
# Copyright (C) 2026 Nathaniel Dunham
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
#
# -----------------------------------------------------------------------------
# AI ASSISTANCE NOTICE:
# This script was generated or assisted using Large Language Models (LLMs).
# In accordance with EU copyright principles, pure AI-generated output resides
# in the public domain (CC0 1.0 Universal). Human edits, architectural layout,
# and solver integrations are licensed under GNU GPL v2.
# =============================================================================

# -----------------------------------------------------------------------------
# WR90 6-Section Broad-Wall Waveguide Directional Coupler
#
# This demo models an X-band (WR90) 6-section broad-wall directional coupler
# using two rows of symmetric round coupling apertures between stacked main and
# auxiliary waveguides. 
#
# Notes:
#   - Operating band: 8.69 - 11.07 GHz (WR90 standard dimensions in inches).
#   - Mesh resolution is set to 0.15 wavelengths with frequency grouping so the
#     model runs comfortably on 16 GB RAM machines. For tighter verification
#     accuracy (higher RAM/runtime), reduce mesh_res toward 0.085.
#   - Demo by [Author Name or GitHub Handle]
# -----------------------------------------------------------------------------

import emerge as em
import numpy as np
from emerge.plot import plot_sp

############################################################
#                     UNITS & CONSTANTS                    #
############################################################

# EMerge works in SI units internally, so it's convenient to define a few
# unit helpers at the top of the script.
mm = 0.001      # meters per millimeter
mil = 0.0254 * mm
inch = 25.4 * mm

MHz = 1e6
GHz = 1e9

C0 = 299792458
Z0 = 376.73031366857
PI = 3.14159265358979323846
EPS0 = 8.854187818814e-12
MU0 = 1 / (C0 * C0 * EPS0)

############################################################
#                   DESIGN / GEOMETRY PARAMETERS           #
############################################################

# --- Frequency ------------------------------------------------------------
f1 = 8.69 * GHz          # sweep start frequency (Hz)
f2 = 11.07 * GHz         # sweep stop frequency (Hz)
f0 = 0.5 * (f1 + f2)     # center frequency for 3D field visualization (Hz)
n_points = 15            # coarse sweep points (interpolated via Vector Fitting)

# --- Waveguide & Coupler Dimensions (WR90) --------------------------------
wga = 0.9000 * inch      # waveguide broad wall width (a)
wgb = 0.4000 * inch      # waveguide narrow wall height (b)
t_wall = 0.0500 * inch   # common broad-wall thickness between waveguides
x0 = 0.1800 * inch       # transverse offset of each hole row from centerline
L_spacing = 0.3445 * inch  # center-to-center longitudinal hole spacing
L_feed = 0.9000 * inch   # straight waveguide feed length at each end

# Round coupling-hole diameters for the 6-section symmetric Chebyshev taper
hole_diameters = np.array([
    0.22173,
    0.27178,
    0.28518,
    0.28518,
    0.27178,
    0.22173,
]) * inch
n_hole_sections = 20     # facet count for cylindrical coupling apertures

# Derived longitudinal coordinates and total waveguide length
y_holes = [i * L_spacing for i in range(len(hole_diameters))]
total_array_len = y_holes[-1] if len(y_holes) > 1 else 0.0
total_wg_len = total_array_len + 2.0 * L_feed

# --- Mesh / Solver Settings -----------------------------------------------
mesh_res = 0.15          # wavelength fraction (use ~0.085 for tighter accuracy)
freq_groups = 4          # frequency grouping for lower peak RAM usage

############################################################
#                    MATERIAL DEFINITIONS                  #
############################################################

# The internal waveguide and coupling-aperture volumes use EMerge's default
# air/vacuum material, and outer walls default to PEC in EMerge 3.0.

############################################################
#                      SIMULATION SETUP                    #
############################################################

model = em.Simulation("WR90_BroadWall_Coupler")
model.check_version("3.0.0")  # Checks version compatibility.

############################################################
#                          GEOMETRY                        #
############################################################

# Main (lower) and auxiliary (upper) WR90 waveguide air volumes
wg_main = em.geo.Box(wga, total_wg_len, wgb, (-wga / 2.0, -L_feed, 0.0))
wg_aux = em.geo.Box(wga, total_wg_len, wgb, (-wga / 2.0, -L_feed, wgb + t_wall))

# Two symmetric rows of round coupling holes bridging the common broad wall
for y_p, d_hole in zip(y_holes, hole_diameters):
    em.geo.Cylinder(
        radius=d_hole / 2.0,
        height=t_wall,
        cs=em.GCS.displace(-x0, y_p, wgb),
        Nsections=n_hole_sections,
    )
    em.geo.Cylinder(
        radius=d_hole / 2.0,
        height=t_wall,
        cs=em.GCS.displace(+x0, y_p, wgb),
        Nsections=n_hole_sections,
    )

############################################################
#                      COMMIT GEOMETRY                     #
############################################################

# Once the geometry is finalized, hand it over to the solver.
model.commit_geometry()

############################################################
#                    SOLVER / MESH SETTINGS                 #
############################################################

model.mw.set_frequency_range(f1, f2, n_points)
model.mw.set_resolution(mesh_res)

# Optional: switch to the SPARTA GPU solver, or other installed solver if desired
model.set_solver(em.solvers.Sparta).set_options(mode="CPU")

############################################################
#                    GENERATE & VIEW MESH                   #
############################################################

model.generate_mesh()
model.view(plot_mesh=True)

############################################################
#                    BOUNDARY CONDITIONS                    #
############################################################

# Port 1: Input (Main)   | Port 2: Through (Main)
# Port 3: Isolated (Aux) | Port 4: Coupled (Aux)
model.mw.bc.RectangularWaveguide(wg_main.front, 1)
model.mw.bc.RectangularWaveguide(wg_main.back, 2)
model.mw.bc.RectangularWaveguide(wg_aux.front, 3)
model.mw.bc.RectangularWaveguide(wg_aux.back, 4)

############################################################
#                       RUN SIMULATION                      #
############################################################

data = model.mw.run_sweep(frequency_groups=freq_groups)
# Alternative: data = model.mw.run_adaptive_sweep()

############################################################
#                   POST-PROCESSING: S-PARAMS                #
############################################################

g = data.scalar.grid
fdense = g.dense_f(601)
S11 = g.model_S(1, 1, fdense)
S21 = g.model_S(2, 1, fdense)
S31 = g.model_S(3, 1, fdense)
S41 = g.model_S(4, 1, fdense)

plot_sp(
    fdense,
    [S11, S21, S31, S41],
    labels=[
        "S11 (Main Return Loss)",
        "S21 (Main Through)",
        "S31 (Isolated Port 3)",
        "S41 (Coupled Port 4)",
    ],
    dblim=[-60, 0],
)

############################################################
#                     3D FIELD VISUALIZATION                 #
############################################################
# Keep in mind, very little energy is coupling (~20dB) which is hard to see in the field animation


field = data.field.find(freq=10e9)
display = model.display
display.populate()
display.animate().add_field(field.grid(N=100_000).scalar('Ez','complex'), symmetrize=True)
display.show()