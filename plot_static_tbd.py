# Test of the static plots (plot_2d) with one snapshot of psydac/fem/generate_plot_data_13Okt/field_info.h5.
# The cases are in groups, each group asks before it is run and shows its plots. Run from anywhere: python plot_static_tbd.py
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# This file sits next to the psydac/ source tree. Drop that directory so
# `import psydac` is the package installed in the environment.
sys.path[:] = [
    p for p in sys.path
    if (Path.cwd() if p == "" else Path(p)).resolve() != ROOT
]

import h5py
from sympde.topology import Square
from psydac.api.postprocessing import PostProcessManager


def _load_local(name, folder=("psydac", "fem")):
    path = ROOT.joinpath(*folder) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pu = _load_local("plotting_utilities2")
get_mapping = _load_local("anisotropic_maxwell_to_be_deleted").get_mapping

domain = get_mapping("WigglyHalfAnnulus", R0=2, R1=4)(Square("S", bounds1=(0, 1), bounds2=(0, 1)))

data = ROOT / "psydac" / "fem" / "generate_plot_data_13Okt" / "field_info.h5"
out  = ROOT / "zz_static_plots"
out.mkdir(exist_ok=True)
snapshot = 50

# --- load one snapshot into FemFields E (vector-valued, hcurl) and B (scalar, l2)
with h5py.File(data, "r") as f:
    ppm = PostProcessManager(domain=domain, space_file=data.parent / f.attrs["spaces"], fields_file=str(data))
    ppm.load_snapshot(snapshot, "E", "B")
    E, B = ppm.fields["E"], ppm.fields["B"]
    t = f[f"snapshot_{snapshot:04d}"].attrs["t"]
    ppm.close()

# --- grid values (instead of FemFields), to test that path as well
mappings = E.space.symbolic_space.domain.mappings
etas, xx, yy = pu.get_plotting_grid(mappings, N=(50, 200))
E_vals = pu.get_grid_vals(E, etas, list(mappings.values()))     # [x-component, y-component], one entry per patch
B_vals = pu.get_grid_vals(B, etas, list(mappings.values()))





# #* auto-titles
# # this should automatically complete the titles
# # it should also never plot the absolute value of anything
# # it should also not plot B twice (components and magnitude)
# pu.plot_2d((E, {"fem_field": B, "cmap": "viridis"}), titles=("E", "B"), components=True, magnitude=True, show_plot=True)

# pu.plot_2d(({"fem_field": E, "components": "x", "cmap":"plasma"}, {"fem_field": E, "components": "y", "cmap":"hsv"}, {"fem_field": B, "cmap": "viridis"}), titles=("E", "B"), components=True, magnitude=True, show_plot=True)

# # this should plot the normal basic names, not magnitudified names
# pu.plot_2d((E, B), titles=("E", "B"), magnitude=True, show_plot=True)

# # this should just not fail
# pu.plot_2d((E, B), titles=("E1", "E2", "E3", "B"), components=True, magnitude=True, show_plot=True)





# pu.plot_2d((E, B), titles=("E_x", "E_y", "||E||", "B"), components=True, magnitude=True, show_plot=True)

# pu.plot_2d((E, B), titles=("||E||", "E_x", "E_y", "B"), magnitude=True, components=True, show_plot=True)





if input("check titles, magnitude and components: ") == "y":
    pu.plot_2d(
        (E, B), names=("E", "B"),
        components=True, magnitude=True, show_plot=True
    )

# pu.plot_2d(
#     {
#         "E": E,
#         "B": {"fem_field": B, "cmap": "plasma"},
#     },
#     components=True, magnitude=True, show_plot=False
# )



if input("check more titles than functions: ") == "y":
    pu.plot_2d(
        (E, B), titles=("magnitude of E", "comp1 of E", "comp2 of E", "B"),
        components=True, magnitude=True, show_plot=True
    )



#* logical=True => plot over the logical domain (eta1, eta2) instead of the physical one
if input("check logical domain: ") == "y":
    # raw values, no push-forward: E gives its logical components, B is not divided by det(J)
    pu.plot_2d((E, B), names=("E", "B"), components=True, logical=True, show_plot=True)

    # per function: E logical, B physical; the lines are drawn over the matching domain
    pu.plot_2d(({"fem_field": E, "logical": True}, B), names=("E", "B"), components=True,
               plot_patch_boundaries=True, show_plot=True)


#* logical=True with multiple patches: the patches are placed next to each other along eta1, with their own ticks and end lines
if input("check logical domain with multiple patches: ") == "y":
    # no multipatch simulation file exists, so E and B have random coefficients (see multipatch_fields_tbd.py)
    E_mp, B_mp = _load_local("multipatch_fields_tbd", folder=()).random_multipatch_fields()[0]
    pu.plot_2d((E_mp, B_mp), names=("E", "B"), components=True, plot_patch_boundaries=True, show_plot=True)                 # physical
    pu.plot_2d((E_mp, B_mp), names=("E", "B"), components=True, plot_patch_boundaries=True, logical=True, show_plot=True)   # logical



#* color_scale: 'auto' | 'linear' ('uniform') | 'log' | 'symlog'; auto chooses linear, log (all values > 0) or symlog by how evenly the values use the colors
if input("check color_scale: ") == "y":
    for scale in ("auto", "linear", "log", "symlog"):   # 'log' warns and uses 'symlog', because E and B have values <= 0
        pu.plot_2d((E, B), titles=(f"x(E), {scale}", f"y(E), {scale}", f"B, {scale}"), components=True, color_scale=scale, show_plot=True)

    # linthresh: linear range around 0 of symlog (default: median of the nonzero |values|)
    pu.plot_2d(B, titles="B, symlog, linthresh=1", color_scale="symlog", linthresh=1, show_plot=True)

    # the scale also applies to the contour lines and the colored vector field
    pu.plot_2d(B, color_scale="symlog", contour=True, show_plot=True)
    pu.plot_2d(E, plot_type="vector_field", vf_color="magnitude", contourf=True, color_scale="auto", show_plot=True)



#* titles='auto' (default) with names, or manual titles (one per plot). A count that does not match gives no titles, with a warning.
if input("check titles and names: ") == "y":
    pu.plot_2d((E, B), components=True, show_plot=True)                                                     # auto, no names: no titles
    print("\n\n")
    pu.plot_2d((E, B), names=("E", "B"), components=True, magnitude=True, show_plot=True)                   # ||E||, x(E), y(E), B
    print("\n\n")
    pu.plot_2d((E, B), names=("E",), components=True, show_plot=True)                                       # wrong number of names: warning, no titles
    print("\n\n")
    pu.plot_2d((E, B), titles=("Ex", "Ey", "B"), components=True, show_plot=True)                           # one per plot: used as given
    print("\n\n")
    pu.plot_2d((E, B), titles=("E", "B"), components=True, show_plot=True)                                  # count does not match: warning, no titles
    print("\n\n")
    pu.plot_2d((E, B), titles=("a", "b", "c"), names=("E", "B"), components=True, show_plot=True)           # both given: warning, names win
    print("\n\n")
    pu.plot_2d((E, B), names="auto", show_plot=True)                                                        # 'auto' only works for plot_2d_time: warning, no titles


