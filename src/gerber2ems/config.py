"""Contains classes that describe the configuration."""

from __future__ import annotations

import csv
import enum
import json
import logging
import sys
from argparse import Namespace
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum, StrEnum
from math import cos, isfinite, pi, sin, sqrt
from pathlib import Path
from typing import Any, Self, TypeAlias

import numpy as np
import yaml
from serde import Untagged, coerce, field, from_dict, serde, to_dict
from serde.json import to_json

from gerber2ems.common import PadProp, Point, mm_to_sim
from gerber2ems.constants import (
    ALLOWED_FREQ_ROUND_UP_PERCENTAGE,
    CONFIG_FORMAT_VERSION,
    DEFAULT_FREQ_MULTIPLIER,
    DEFAULT_MSL_LENGTH,
    DEFAULT_MSL_WIDTH,
    DEFAULT_VERTICAL_LENGTH,
    FAB_DIR,
    GUIDELINES_FILE,
    UNIT_MULTIPLIER,
)

logger = logging.getLogger(__name__)
port_count: int = 0

ComplexD1: TypeAlias = np.ndarray[tuple[int], np.dtype[np.complex128]]
FloatD1: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]


class PortType(StrEnum):
    """Describes Simulation Port type."""

    MSL = enum.auto()
    """MSL port between pad and plane underneath"""
    LUMPED = enum.auto()
    """Lumped port between pad and plane underneath"""
    VERTICAL = enum.auto()
    """Lumped port between pad and virtual GND plane above board surface"""


@serde(type_check=coerce, tagging=Untagged, skip_if_none=True)
@dataclass
class PortConfig:
    """Class representing and parsing port config."""

    name: str = field(default="Unnamed", alias=["number"])  # type: ignore
    type: PortType = PortType.MSL
    """Describes Simulation Port type."""
    position: Point | None = field(default=None, skip=True)
    """[DEPRECATED: Use PortConfig.pad]"""
    direction: float | None = field(default=None, skip=True)
    width: float | None = None
    """[DEPRECATED: Use PortConfig.pad]"""
    length: float | None = None
    impedance: float = 50
    layer: int = 0
    plane: int | None = None
    pad: PadProp | None = None
    """`pad.position` describes physical pad this port connects to.
    
    In the config it's stored in millimeters, its position points to the center of the pad
    (as opposed to the middle of the edge, when defining ports via pnp file)"""
    reference_pad: Sequence[PadProp | str] = field(default_factory=list)
    """List of pads that are reference point for port (eg. ground pin of IC)
    Can be either `PadProp` or name of pad"""
    db_margin: float = field(default=-15, alias=["dB_margin"])  # type: ignore
    excite: bool = False

    def __post_init__(self) -> None:
        """Resolve vertical port properties."""
        if self.type == PortType.VERTICAL:
            self.plane = None
        else:
            self.reference_pad = []

    @staticmethod
    def with_name(p: str) -> PortConfig:
        """Create PortConfig with specified name."""
        pc = PortConfig()
        pc.name = p
        return pc

    def vertical_height(self) -> float:
        """Return vertical port height."""
        return self.length or mm_to_sim(DEFAULT_VERTICAL_LENGTH)

    def get_ref_pads(self) -> list[PadProp]:
        """Return reference pad position & size."""
        for i in range(len(self.reference_pad)):
            pad = self.reference_pad[i]
            if isinstance(pad, str):
                f"{self.name} reference_pad {i} ({pad}) has not been resolved: run `gerber2ems --vertical`"
        return [pad.sim_pad() for pad in self.reference_pad if not isinstance(pad, str)]

    def get_pad(self) -> PadProp:
        """Return simulation pad position & size."""
        if self.pad:
            return self.pad.sim_pad()
        if self.type == PortType.VERTICAL:
            raise AssertionError(
                "Ports vertical are expected to have `.pad` defined! Have you run `gerber2ems --vertical`?"
            )
        if self.position is None or self.direction is None:
            raise AssertionError("PortConfig position&direction are expected to be loaded before adding ports")

        w = (self.width or mm_to_sim(DEFAULT_MSL_WIDTH)) * UNIT_MULTIPLIER
        h = (self.length or mm_to_sim(DEFAULT_MSL_LENGTH)) * UNIT_MULTIPLIER
        if self.type == PortType.LUMPED:
            size = Point(w, w)
            pos = Point(self.position.x, self.position.y)
            self.pad = PadProp(pos.sim_to_mm(), size.sim_to_mm())
            return self.pad.sim_pad()

        angle = self.direction / 360 * 2 * pi
        size = Point(w * round(cos(angle)) - h * round(sin(angle)), w * round(sin(angle)) + h * round(cos(angle)))
        pos = Point(self.position.x - (h / 2) * sin(angle), self.position.y + (h / 2) * cos(angle))
        self.pad = PadProp(pos.sim_to_mm(), size.sim_to_mm())

        return self.pad.sim_pad()

    def update_from_pad(self, pad: PadProp, close_gnd_pads: list[PadProp], default_name: str) -> None:
        """Update port properties using pad data."""
        self.pad = pad
        if self.width:
            self.pad.size = Point(self.width, self.width).sim_to_mm()

        self.plane = None
        self.reference_pad = close_gnd_pads
        self.name = default_name if self.name in ("Unnamed", "", None) else self.name

    def matches_pad_pos(self, pad: PadProp) -> bool:
        """Return true if port position matches pad position."""
        if self.pad:
            return pad.position.distance_to(self.pad.position) < 0.1
        if self.position:
            return pad.position.distance_to(self.position.sim_to_mm()) < 0.1
        return False

    def default_plane_idx(self) -> int:
        """Return default index of layer that should be used as reference plane for port.

        Returns first internal layer for ports placed on top, and last internal layer for ports on bottom.
        """
        return 1 if self.layer == 0 else len(Config().get_metals()) - 2


@serde(type_check=coerce, skip_if_default=True)
class Interface:
    """Interface config."""

    name: str | None = None
    min_frequency: float = 0
    max_frequency: float | None = None
    se_impedance_nominal: float | None = None
    se_impedance_tolerance: float | None = None
    diff_impedance_nominal: float | None = None
    diff_impedance_tolerance: float | None = None
    skew_intra_pair: float | None = None
    skew_inter_pair: float | None = None
    skew_clock_data: float | None = None
    rise_fall_time: float | None = None

    def print_summary(self) -> None:
        """Print summary of interface, skipping default values."""
        interface_debug = ""

        for parameter in (
            "rise_fall_time",
            "max_frequency",
            "se_impedance_nominal",
            "se_impedance_tolerance",
            "diff_impedance_nominal",
            "diff_impedance_tolerance",
            "skew_intra_pair",
            "skew_inter_pair",
            "skew_clock_data",
        ):
            value = getattr(self, parameter)

            if value and isfinite(value):
                interface_debug += f"\t\t {parameter + ':':<25} {value}\n"

        if interface_debug:
            logger.info("Interface: %s\n%s", self.name, interface_debug)


@serde(type_check=coerce, skip_if_default=True)
class TransceiverSimple:
    """Simplified model of transceiver."""

    c_pkg: float = 1e-12
    c_comp: float = 0.1e-12
    l_pkg: float = 0
    r_pkg: float = 0.1
    r_drive: float = 50  # Corresponds to 20mA drive at 1V
    v_low: float = 0.0
    v_high: float = 1.0

    def simple_model_receive(self) -> TransceiverSimple:
        """Return simplified model of transceiver working as receiver."""
        return self

    def simple_model_source(self) -> TransceiverSimple:
        """Return simplified model of transceiver working as source."""
        return self

    def impedance(self, omega: FloatD1) -> ComplexD1:
        """Return impedance-frequency characteristic of transceiver."""
        z_die = 1.0 / (1.0 / self.r_drive + 1j * omega * self.c_comp)
        z_series = self.r_pkg + 1j * omega * self.l_pkg + z_die
        z = 1.0 / (1j * omega * self.c_pkg + 1.0 / z_series)
        return z.astype(np.complex128, copy=False)

    @classmethod
    def default_receive(cls) -> Self:
        """Default parameters for receiver."""
        return cls(0.8e-12, 0.1e-12, 0.5e-9, 0.01, 1e6, 0, 1)

    @classmethod
    def default_source(cls) -> Self:
        """Default parameters for source."""
        return cls(0.8e-12, 0.1e-12, 0.5e-9, 0.01, 25, 0, 1)


@serde(type_check=coerce, skip_if_default=True)
class TransceiverIBIS:
    """Model of transceiver from IBIS."""

    path: str
    pin: str
    alias: str | None = None

    def simple_model_receive(self) -> TransceiverSimple:
        """Return simplified model of transceiver working as receiver."""
        raise NotImplementedError("Handling of IBIS model of transceiver is not implemented!")

    def simple_model_source(self) -> TransceiverSimple:
        """Return simplified model of transceiver working as source."""
        raise NotImplementedError("Handling of IBIS model of transceiver is not implemented!")


@serde(type_check=coerce, skip_if_default=True)
class Channel:
    """Channel config."""

    bitrate: float = 500e6
    source: TransceiverSimple | TransceiverIBIS = field(default_factory=TransceiverSimple.default_source)
    receiver: TransceiverSimple | TransceiverIBIS = field(default_factory=TransceiverSimple.default_receive)


@serde(type_check=coerce)
class DifferentialPairConfig:
    """Class representing and parsing differential pair config."""

    start_p: int = field(default=0)
    stop_p: int = field(default=1)
    start_n: int = field(default=2)
    stop_n: int = field(default=3)
    name: str | None = field(default=None)
    nets: list[str] = field(default_factory=list)
    correct: bool = field(default=True, skip=True)
    interface: list[Interface] = field(default_factory=list, skip_if_default=True)
    channel: Channel = field(default_factory=Channel, skip_if_default=True)

    def __post_init__(self) -> None:
        """Validate trace config."""
        global port_count
        if self.name is None:
            self.name = f"{self.start_p}_{self.stop_p}_{self.start_n}_{self.stop_n}"
        for f in ["start_p", "stop_p", "start_n", "stop_n"]:
            pn = getattr(self, f)
            if pn >= port_count:
                logger.warning(f"Differential pair {self.name} is defined to use not existing port number {pn} as {f}")
                self.correct = False


@serde(type_check=coerce)
class SingleEndedConfig:
    """Class representing and parsing single-ended config."""

    start: int = field(default=0)
    stop: int = field(default=1)
    name: str | None = field(default=None)
    nets: list[str] = field(default_factory=list)
    correct: bool = field(default=True, skip=True)
    interface: list[Interface] = field(default_factory=list, skip_if_default=True)
    channel: Channel = field(default_factory=Channel, skip_if_default=True)

    def __post_init__(self) -> None:
        """Validate trace config."""
        global port_count
        if self.name is None:
            self.name = f"{self.start}_{self.stop}"
        for f in ["start", "stop"]:
            pn = getattr(self, f)
            if pn >= port_count:
                logger.warning(f"Trace {self.name} is defined to use not existing port number {pn} as {f}")
                self.correct = False


class LayerConfig:
    """Class representing and parsing layer config."""

    def __init__(self, config: Any) -> None:
        """Initialize LayerConfig based on passed json object."""
        self.kind = self.parse_kind(config["type"])
        self.thickness = 0
        self.name = config["name"]
        if config["thickness"] is not None:
            self.thickness = mm_to_sim(config["thickness"])
        if self.kind == LayerKind.METAL:
            self.file = config["name"].replace(".", "_")
        elif self.kind == LayerKind.SUBSTRATE:
            self.epsilon = config["epsilon"]

    def __repr__(self) -> str:
        """Get human-readable string describing layer."""
        return f"Layer kind:{self.kind} thickness: {self.thickness}"

    @staticmethod
    def parse_kind(kind: str) -> LayerKind:
        """Parse type name to enum."""
        if kind in ["core", "prepreg"]:
            return LayerKind.SUBSTRATE
        if kind == "copper":
            return LayerKind.METAL
        return LayerKind.OTHER


class LayerKind(Enum):
    """Enum describing layer type."""

    SUBSTRATE = 1
    METAL = 2
    OTHER = 3


@serde(type_check=coerce)
class Frequency:
    """Frequency config."""

    start: float | None = None
    stop: float | None = None

    def resolve_stop_freq(self, interfaces_in_use: Iterable[Interface]) -> None:
        """Resolve stop frequency based on interfaces used in simulation."""
        max_freq = 0.0
        for inter in interfaces_in_use:
            max_freq = max(max_freq, inter.max_frequency or 0.0)

        multiplied_freq = limited_ceil(max_freq * DEFAULT_FREQ_MULTIPLIER, ALLOWED_FREQ_ROUND_UP_PERCENTAGE)
        stop = self.stop
        if stop and stop < multiplied_freq:
            logger.warning(
                f"Stop frequency {stop / 1e6} MHz is lower than interface max frequency {multiplied_freq / 1e6} MHz"
            )
        if not stop:
            self.stop = multiplied_freq
            logger.info(f"Set stop frequency to {multiplied_freq / 1e6} MHz")


@serde(type_check=coerce)
class Via:
    """Via config."""

    plating_thickness: float = field(default=50)
    filling_epsilon: float = field(default=1)


@serde(type_check=coerce)
class Margin:
    """Margin config (how far outside area of interest should grid span)."""

    xy: float = field(default=1500)
    z: float = field(default=2000)
    from_trace: bool = field(default=True)


@serde(type_check=coerce)
class CellRatio:
    """Cell Ratio config (Optimal scaling between neighboring grid cell sizes)."""

    xy: float = field(default=1.2)
    z: float = field(default=1.5)


@serde(type_check=coerce)
class Grid:
    """Grid generation config (configures simulation grid density)."""

    inter_layers: int = field(default=4)
    optimal: float = field(default=50)
    diagonal: float = field(default=50)
    perpendicular: float = field(default=200)
    max: float = field(default=500)
    margin: Margin = field(default_factory=Margin)
    cell_ratio: CellRatio = field(default_factory=CellRatio)


@serde(type_check=coerce)
class _Config:
    """Main config class."""

    format_version: str = field(default=CONFIG_FORMAT_VERSION)
    all_ports: list[PortConfig] = field(default_factory=list, rename="ports")
    frequency: Frequency = field(default_factory=Frequency)
    max_steps: int | None = field(default=None, skip_if_default=True)
    sim_length: float | None = field(default=None)
    pixel_size: int = field(default=5.0)
    via: Via = field(default_factory=Via)
    grid: Grid = field(default_factory=Grid)
    traces: list[SingleEndedConfig] = field(default_factory=list)
    diff_pairs: list[DifferentialPairConfig] = field(default_factory=list, rename="differential_pairs")

    pcb_width: int = field(default=0, skip=True)
    pcb_height: int = field(default=0, skip=True)
    layers: list[LayerConfig] = field(default_factory=list, skip=True)
    trace_under_test: str | None = None
    arguments: Namespace = field(
        default_factory=Namespace, skip=True, deserializer=lambda _: None, serializer=lambda _: None
    )
    unit_multiplier_applied: float = field(default=1, skip=True)

    def _validate_grid_settings(self) -> None:
        """Validate grid setting."""
        assert self.frequency.stop
        min_wavelength = 3e8 * 1e6 / sqrt(4.13) / self.frequency.stop  # min wavelength (in microns)
        self.grid.max = min(int(min_wavelength / 10), self.grid.max)
        self.grid.perpendicular = min(self.grid.perpendicular, self.grid.max)
        self.grid.diagonal = min(self.grid.diagonal, self.grid.perpendicular)
        self.grid.optimal = min(self.grid.diagonal, self.grid.optimal)
        self.format_version = CONFIG_FORMAT_VERSION
        if not self.max_steps and not self.sim_length:
            self.sim_length = 5

    def _apply_unit_multiplier(self, restore: bool = False) -> None:
        mul = 1 / self.unit_multiplier_applied if restore else UNIT_MULTIPLIER
        self.grid.max *= mul
        self.grid.diagonal *= mul
        self.grid.optimal *= mul
        self.grid.perpendicular *= mul
        self.grid.margin.xy *= mul
        self.grid.margin.z *= mul
        self.via.plating_thickness *= mul
        self.unit_multiplier_applied *= mul

    def _correct_trace_config(self) -> None:
        for trace in self.traces:
            if not self.all_ports[trace.start].excite and self.all_ports[trace.start].excite:
                trace.start, trace.stop = trace.stop, trace.start
        for pair in self.diff_pairs:
            if not self.all_ports[pair.start_p].excite and self.all_ports[pair.start_p].excite:
                pair.start_p, pair.stop_p = pair.stop_p, pair.start_p
            if not self.all_ports[pair.start_n].excite and self.all_ports[pair.start_n].excite:
                pair.start_n, pair.stop_n = pair.stop_n, pair.start_n

    @property
    def ports(self) -> list[PortConfig]:
        if not self.trace_under_test:
            return self.all_ports
        port_idx = []
        for trace in self.traces:
            if self.trace_under_test == trace.name:
                port_idx = [trace.start, trace.stop]
        for pair in self.diff_pairs:
            if self.trace_under_test == pair.name:
                port_idx = [pair.start_p, pair.stop_p, pair.start_n, pair.stop_n]
        return [self.all_ports[p] for p in sorted(port_idx)] or self.all_ports

    @property
    def tut(self) -> SingleEndedConfig | DifferentialPairConfig | None:
        if not self.trace_under_test:
            if self.diff_pairs:
                return self.diff_pairs[0]
            if self.traces:
                return self.traces[0]
            return None

        for trace in (*self.diff_pairs, *self.traces):
            assert isinstance(trace, (SingleEndedConfig, DifferentialPairConfig))
            if self.trace_under_test == trace.name:
                return trace

        if self.diff_pairs and not self.diff_pairs[0].name:
            return self.diff_pairs[0]
        if self.traces and not self.traces[0].name:
            return self.traces[0]
        raise ValueError(f"Trace under test (`{self.trace_under_test}`) not found in config!")

    def tut_port_indexes(self) -> list[int]:
        """Return indexes of ports used by trace under test."""
        tut = self.tut
        if isinstance(tut, DifferentialPairConfig):
            return [tut.start_p, tut.stop_p, tut.start_n, tut.stop_n]
        if isinstance(tut, SingleEndedConfig):
            return [tut.start, tut.stop]
        return list(range(len(self.all_ports)))


class Config:
    """Config validation and parsing singleton class."""

    _instance = None
    _config: _Config
    _guidelines: Guidelines
    _path: Path | None = None

    def __new__(cls, *args: Any) -> Config:
        """Get already existing instance of Config or create new if it does not exist."""
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
        return cls._instance

    @classmethod
    def set_config(cls, cfg: _Config) -> None:
        """Initialize inner config."""
        Config()._config = cfg

    @classmethod
    def load_guidelines(cls) -> None:
        """Load interface parameters from guidelines."""
        assert cls._instance
        cls._instance._guidelines = Guidelines.load()

        interfaces: list[Interface] = []
        for trace in (*cls._instance._config.traces, *cls._instance._config.diff_pairs):
            assert isinstance(trace, (SingleEndedConfig, DifferentialPairConfig))
            interfaces += trace.interface

        for interface in interfaces:
            cls._instance._guidelines.resolve_interface_params(interface)
            interface.print_summary()

        cls._instance._config.frequency.resolve_stop_freq(interfaces)

    @classmethod
    def load(cls, cfg_path: Path, args: Namespace) -> None:
        """Load config file."""
        global port_count
        if cls._instance is None:
            cls._instance = Config()

        logger.info("Parsing config")
        json_cfg = get_cfg_json(cfg_path, args.update_config)

        version = json_cfg.get("format_version", None)
        if is_cfg_version_invalid(version):
            logger.error("Config format (%s) is not supported (supported: %s)", version, CONFIG_FORMAT_VERSION)
            sys.exit(1)

        port_count = len(json_cfg["ports"])
        cls._instance._config = from_dict(_Config, json_cfg)
        for idx, port in enumerate(cls._instance._config.all_ports):
            port.name = port.name if port.name.isdecimal() else str(idx)
        cls._instance._config.arguments = args
        cls._instance._config._apply_unit_multiplier()
        cls._path = cfg_path

        cls.load_guidelines()
        cls._instance._config._validate_grid_settings()

    def save(self) -> None:
        """Save config file."""
        if not self._path:
            raise AssertionError("Config has no filesystem path defined!")
        cfg = deepcopy(self._config)
        cfg._apply_unit_multiplier(True)
        with self._path.open(mode="w", encoding="utf-8") as file:
            file.write(to_json(cfg, indent=4))

    def __getattr__(self, name: str) -> Any:
        """Get value of field from internal config structure."""
        return getattr(self._config, name)

    @classmethod
    def load_stackup(cls, stackup: dict[str, Any]) -> None:
        """Load stackup from json object."""
        if not cls._instance:
            return
        layers = []
        for layer in stackup["layers"]:
            layers.append(LayerConfig(layer))
        cls._instance._config.layers = list(
            filter(
                lambda layer: layer.kind in [LayerKind.METAL, LayerKind.SUBSTRATE],
                layers,
            )
        )

    def get_substrates(self) -> list[LayerConfig]:
        """Return substrate layers configs."""
        return list(filter(lambda layer: layer.kind == LayerKind.SUBSTRATE, self.layers))

    def get_metals(self) -> list[LayerConfig]:
        """Return metals layers configs."""
        return list(filter(lambda layer: layer.kind == LayerKind.METAL, self.layers))


def is_cfg_version_invalid(version: str | None) -> bool:
    """Check if config format version is supported."""
    return (
        version is None
        or not version.split(".")[0] == CONFIG_FORMAT_VERSION.split(".")[0]
        or version.split(".")[1] > CONFIG_FORMAT_VERSION.split(".")[1]
    )


def get_cfg_json(cfg_path: Path, update_config: bool) -> dict[str, Any]:
    """Read config file and load it to dictionary.

    If update_config switch is enabled and there is no config file at provided path, returns config stub dictionary.
    """
    logger.info(f"Loading config from {cfg_path}")
    if not cfg_path.is_file() and update_config:
        cfg_path.touch()

    if not cfg_path.is_file():
        logger.error("Config file doesn't exist: %s", cfg_path)
        sys.exit(1)

    json_cfg: dict[str, Any] = {}
    with cfg_path.open(mode="r", encoding="utf-8") as file:
        try:
            json_cfg = json.load(file)
        except json.JSONDecodeError as error:
            logger.error("JSON decoding failed at %d:%d: %s", error.lineno, error.colno, error.msg)
            sys.exit(1)

    if len(json_cfg) == 0:
        json_cfg = {"format_version": CONFIG_FORMAT_VERSION}
    ports = json_cfg.setdefault("ports", [])
    if not ports:
        ports_numbers = [p[0] for p in get_ports_from_all_pos_files()]
        ports.extend(to_dict(PortConfig.with_name(str(p))) for p in ports_numbers)
        ports[-1].excite = True
        if len(ports) >= 4:
            ports[-3].excite = True

    traces, diffs = json_cfg.get("traces", []), json_cfg.get("differential_pairs", [])
    for trace in (*traces, *diffs):
        if isinstance(trace.get("interface"), dict):
            trace["interface"] = [trace["interface"]]
    if not diffs and not traces:
        tut = json_cfg.get("trace_under_test")
        dtut = {"name": tut} if tut else {}
        if len(ports) in [2, 3] and not traces:
            json_cfg["traces"] = [{"start": len(ports) - 1, "stop": len(ports) - 2, **dtut}]
        if len(ports) >= 4 and not diffs:
            json_cfg["differential_pairs"] = [
                {
                    "start_p": len(ports) - 1,
                    "stop_p": len(ports) - 2,
                    "start_n": len(ports) - 3,
                    "stop_n": len(ports) - 4,
                    **dtut,
                }
            ]
    return json_cfg


def get_ports_from_file(filename: Path) -> list[tuple[int, Point, float]]:
    """Parse pnp CSV file and return all ports in format (number, (x, y), direction)."""
    ports = []
    with open(filename, "r", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile, delimiter=",", quotechar='"')
        next(reader, None)  # skip the headers
        for row in reader:
            if "Simulation_Port" in row[2] or "Simulation-Port" in row[2]:
                number = int(row[0][2:])
                ports.append(
                    (
                        number - 1,
                        Point(mm_to_sim(float(row[3])), mm_to_sim(float(row[4]))),
                        float(row[5]),
                    )
                )
                logging.debug("Found port #%i position in pos file", number)

    return ports


def get_ports_from_all_pos_files(path: Path = FAB_DIR) -> list[tuple[int, Point, float]]:
    """Parse all pnp files and return all ports in format (number, (x, y), direction)."""
    ports_pnp = []
    for filename in path.glob("*pos.csv"):
        ports_pnp += get_ports_from_file(filename)
    return ports_pnp


def limited_ceil(value: float, max_percent: int = 1) -> float:
    """Round up to the coarsest power of 10 that adds at most max_percent."""
    result = value
    max_percent_mul = 1 + max_percent / 100
    for digits in range(1, len(str(value)) + 1):
        step = 10**digits
        rounded = -(-value // step) * step  # round up to a multiple of step
        if rounded > value * max_percent_mul:
            break
        result = rounded
    return result


@serde(type_check=coerce)
class GuidelineInterfaceImpedanceVal:
    """Represents impedance (value + tolerance) specification."""

    nominal: float = 50
    tolerance: float = 15


@serde(type_check=coerce)
class GuidelineInterfaceImpedance:
    """Represents interface impedances description in guidelines.yml."""

    se: GuidelineInterfaceImpedanceVal = field(default_factory=GuidelineInterfaceImpedanceVal)
    diff: GuidelineInterfaceImpedanceVal | None = field(default_factory=GuidelineInterfaceImpedanceVal)


@serde(type_check=coerce)
class GuidelineInterfaceSkew:
    """Represents interface skew description in guidelines.yml."""

    intra_pair: float | None = None
    inter_pair: float | None = None
    clock_data: float | None = None


@serde(type_check=coerce)
class GuidelineInterface:
    """Represents single interface description in guidelines.yml."""

    frequency: float = 0
    rise_fall_time: float | None = None
    skew: GuidelineInterfaceSkew = field(default_factory=GuidelineInterfaceSkew)
    impedance: GuidelineInterfaceImpedance = field(default_factory=GuidelineInterfaceImpedance)


@serde(type_check=coerce)
class Guidelines:
    """Represents structure of guidelines.yml - file that stores nominal params of popular interface."""

    interfaces: dict[str, GuidelineInterface] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = GUIDELINES_FILE) -> Self:
        """Load guidelines yaml."""
        with open(path, "r") as file:
            try:
                data = yaml.safe_load(file)
            except data.YAMLError as error:
                logger.error("Yaml parsing failed at %d:%d: %s", error.lineno, error.colno, error.msg)
                sys.exit(1)
        return from_dict(cls, data)

    def resolve_interface_params(self, interface: Interface) -> None:
        """Resolve interface parameters, loading interfaces by name from guidelines.yml."""
        if interface.name:
            guideline_interface = self.interfaces.get(interface.name)
            if guideline_interface is None:
                logger.warning("Interface not found in the interface list")
                names = "\n".join("\t" * 5 + n for n in self.interfaces if not n.startswith("."))
                logger.debug(f"Available interface names:\n{names}")
                guideline_interface = GuidelineInterface()
        else:
            logger.debug("Interface name is undefined")
            guideline_interface = GuidelineInterface()

        interface.rise_fall_time = interface.rise_fall_time or guideline_interface.rise_fall_time
        interface.max_frequency = interface.max_frequency or guideline_interface.frequency

        if interface.rise_fall_time:
            knee_frequency = limited_ceil(0.35 / interface.rise_fall_time, ALLOWED_FREQ_ROUND_UP_PERCENTAGE)
            logger.info(f"Knee frequency: {knee_frequency / 1e6} MHz")
            if interface.max_frequency is None or interface.max_frequency * DEFAULT_FREQ_MULTIPLIER < knee_frequency:
                interface.max_frequency = knee_frequency

        impedance = guideline_interface.impedance
        if impedance.diff:
            interface.diff_impedance_nominal = interface.diff_impedance_nominal or impedance.diff.nominal
            interface.diff_impedance_tolerance = interface.diff_impedance_tolerance or impedance.diff.tolerance
        interface.se_impedance_nominal = interface.se_impedance_nominal or impedance.se.nominal
        interface.se_impedance_tolerance = interface.se_impedance_tolerance or impedance.se.tolerance

        skew = guideline_interface.skew
        interface.skew_clock_data = interface.skew_clock_data or skew.clock_data
        interface.skew_inter_pair = interface.skew_inter_pair or skew.inter_pair
        interface.skew_intra_pair = interface.skew_intra_pair or skew.intra_pair
