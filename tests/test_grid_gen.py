"""Regression tests for Z axis grid generation.

Requires the openEMS python bindings (CSXCAD), run with `pytest tests` from the openEMS venv.
"""

from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("CSXCAD")

from gerber2ems.config import Config, LayerKind  # noqa: E402
from gerber2ems.grid_gen import GridGenerator  # noqa: E402

EXAMPLE_CONFIG = Path(__file__).parent.parent / "examples" / "stub_short" / "simulation.json"


def copper(name: str) -> dict:
    """Return stackup entry of a copper layer."""
    return {"name": name, "type": "copper", "thickness": 0.035, "epsilon": None}


def dielectric(thickness: float) -> dict:
    """Return stackup entry of a dielectric layer with thickness given in millimeters."""
    return {"name": "dielectric", "type": "core", "thickness": thickness, "epsilon": 4.18}


def metal_layer_offsets() -> list[float]:
    """Return Z offsets of metal layers, calculated in the same way as when copper is added to simulation."""
    offsets: list[float] = []
    offset = 0.0
    for layer in Config().layers:
        if layer.kind == LayerKind.SUBSTRATE:
            offset -= layer.thickness
        elif layer.kind == LayerKind.METAL:
            offsets.append(offset)
    return offsets


@pytest.mark.parametrize(
    "thicknesses",
    [
        [0.12],  # 0.12 mm -> 1200.0 (exact)
        [0.102],  # 0.102 mm -> 1019.9999999999999
        [0.087],
        [0.204],
        [0.102, 0.305, 0.102],
    ],
)
def test_metal_layers_are_on_z_grid(thicknesses: list[float]) -> None:
    """Each metal layer has to lie exactly on a Z grid line, otherwise it is not meshed by openEMS."""
    Config.load(EXAMPLE_CONFIG, Namespace(update_config=False))
    layers = [copper("F.Cu")]
    for idx, thickness in enumerate(thicknesses):
        layers += [dielectric(thickness), copper(f"In{idx + 1}.Cu")]
    Config.load_stackup({"layers": layers, "format_version": "1.0"})

    grid_gen = GridGenerator.__new__(GridGenerator)  # skip __init__, it requires gerber files
    grid_gen.add_z_lines = []
    z_lines = grid_gen.generate_z()

    for offset in metal_layer_offsets():
        assert min(abs(z - offset) for z in z_lines) < 1e-6, f"no Z grid line at metal layer offset {offset}"
