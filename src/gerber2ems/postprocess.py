"""Module contains functions useful for postprocessing data."""

import csv
import logging
import re
import sys
from cmath import rect
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import skrf
from matplotlib.axes import Axes

from gerber2ems.config import Config, DifferentialPairConfig, Interface, SingleEndedConfig
from gerber2ems.constants import PLOT_STYLE, RESULTS_DIR, SIMULATION_DIR

logger = logging.getLogger(__name__)
cfg = Config()
sparam_path_pat = "Sx{0}.csv"


class Postprocesor:
    """Class used to postprocess and display simulation data."""

    def __init__(self, frequencies: np.ndarray, port_count: int) -> None:
        """Initialize postprocessor."""
        self.frequencies = frequencies  # Frequency list for which parameters are calculated
        self.count = port_count  # Number of ports

        self.interfaces = np.empty([self.count], Interface)
        self.interfaces[:] = np.nan

        self.incident = np.empty(
            [self.count, self.count, len(self.frequencies)], np.complex128
        )  # Incident wave phasor table ([measured_port][excited_port][frequency])
        self.incident[:] = np.nan
        self.reflected = np.empty(
            [self.count, self.count, len(self.frequencies)], np.complex128
        )  # Reflected wave phasors table ([measured_port][excited_port][frequency])
        self.reflected[:] = np.nan
        self.reference_zs = np.array([p.impedance for p in cfg.all_ports])

        self.s_params = np.empty(
            [self.count, self.count, len(self.frequencies)], np.complex128
        )  # S-parameter table ([output_port][input_port][frequency])
        self.s_params[:] = np.nan
        self.impedances = np.empty([self.count, len(self.frequencies)], np.complex128)
        self.impedances[:] = np.nan
        self.diff_impedances = np.empty([min(len(cfg.diff_pairs), 1), len(self.frequencies)], np.complex128)
        self.diff_impedances[:] = np.nan
        self.delays = np.empty(
            [self.count, self.count, len(self.frequencies)], np.float64
        )  # Group delay table ([output_port][input_port][frequency])
        self.delays[:] = np.nan

    def add_port_data(
        self,
        port: int,
        excited_port: int,
        incident: np.ndarray,
        reflected: np.ndarray,
    ) -> None:
        """Add port data to postprocessor.

        Data consists of incident and reflected phasor data in relation to frequency
        """
        if self.is_valid(self.incident[port][excited_port]):
            logger.warning("This port data has already been supplied, overwriting")
        self.incident[port][excited_port] = incident
        self.reflected[port][excited_port] = reflected

    def calculate_sparams(self) -> None:
        """Calculate all needed parameters for further processing. Should be called after all ports are added."""
        logger.info("Processing all data from simulation. Calculating S-parameters and impedance")
        for i, _ in enumerate(self.incident):
            if self.is_valid(self.incident[i][i]):
                for j, _ in enumerate(self.incident):
                    if self.is_valid(self.reflected[j][i]):
                        self.s_params[j][i] = self.reflected[j][i] / self.incident[i][i]

    def calculate_diff_sparams(self, pi: int, ni: int, pj: int, nj: int) -> np.ndarray:
        """Differential response at pair i for differential excitation of pair j."""
        s = self.s_params
        return 0.5 * (s[pi][pj] - s[pi][nj] - s[ni][pj] + s[ni][nj])

    def calculate_diff_impedance(self) -> None:
        """Calculate all needed parameters for further processing. Should be called after all ports are added."""
        logger.info("Processing all data from simulation. Calculating differential S-parameters and impedance")
        tut = cfg.tut
        if isinstance(tut, DifferentialPairConfig):
            idx = 0
            pair = tut
            if (
                pair.correct
                and self.is_valid(self.s_params[pair.start_p][pair.start_p])
                and self.is_valid(self.s_params[pair.start_n][pair.start_n])
            ):
                s11 = self.s_params[pair.start_p][pair.start_p]
                s21 = self.s_params[pair.start_n][pair.start_p]
                s12 = self.s_params[pair.start_p][pair.start_n]
                s22 = self.s_params[pair.start_n][pair.start_n]
                gamma = ((2 * s11 - s21) * (1 - s22 - s12) + (1 - s11 - s21) * (1 + s22 - 2 * s12)) / (
                    (2 - s21) * (1 - s22 - s12) + (1 - s11 - s21) * (1 + s22)
                )
                if (
                    self.reference_zs[pair.start_p]
                    == self.reference_zs[pair.start_n]
                    == self.reference_zs[pair.stop_p]
                    == self.reference_zs[pair.stop_n]
                ):
                    z0 = self.reference_zs[pair.start_p]
                    self.diff_impedances[idx] = z0 * (1 + gamma) / (1 - gamma)
            self.verify_boundaries(idx, True)

    def process_data(self) -> None:
        """Calculate all needed parameters for further processing. Should be called after all ports are added."""
        logger.info("Processing all data from simulation. Calculating Delay & Impedance")

        tut = cfg.tut
        if isinstance(tut, SingleEndedConfig):
            self.interfaces[tut.start] = tut.interface
            self.interfaces[tut.stop] = tut.interface
        if isinstance(tut, DifferentialPairConfig):
            self.interfaces[tut.start_p] = tut.interface
            self.interfaces[tut.stop_p] = tut.interface
            self.interfaces[tut.start_n] = tut.interface
            self.interfaces[tut.stop_n] = tut.interface

        for i, reference_z in enumerate(self.reference_zs):
            s_param = self.s_params[i][i]
            if not np.isnan(reference_z) and self.is_valid(s_param):
                self.impedances[i] = reference_z * (1 + s_param) / (1 - s_param)
                self.verify_boundaries(i)

        self.calculate_diff_impedance()

        for i in range(self.count):
            if self.is_valid(self.s_params[i][i]):
                for j in range(self.count):
                    if self.is_valid(self.s_params[j][i]):
                        phase = np.unwrap(np.angle(self.s_params[j][i]))
                        group_delay = -(
                            np.convolve(phase, [1, -1], mode="valid")
                            / np.convolve(self.frequencies, [1, -1], mode="valid")
                            / 2
                            / np.pi
                        )
                        group_delay = np.append(group_delay, group_delay[-1])
                        self.delays[j][i] = group_delay

    def get_s_param(self, output_port: int, input_port: int) -> Optional[np.ndarray]:
        """Return specified S parameter."""
        if output_port >= self.count:
            logger.error("Port no. %d doesn't exist", output_port)
            return None
        if input_port >= self.count:
            logger.error("Port no. %d doesn't exist", output_port)
            return None
        s_param = self.s_params[output_port][input_port]
        if self.is_valid(s_param):
            return s_param
        logger.error("S%d%d wasn't calculated", output_port, input_port)
        return None

    def export_touchstone(self) -> None:
        """Export calculated S-parameters to a standard Touchstone file format (.sNp)."""
        try:
            import skrf as rf
            logger.info(f"Exporting data to a {self.count}-port Touchstone file...")

            # Initialize the complex s-matrix array with shape: (Points, PortsIn, PortsOut)
            # self.s_params is structured as [port_j][port_i][frequency_idx]
            # skrf expects the shape: (number_of_frequency_points, num_ports, num_ports)
            num_freqs = len(self.frequencies)
            s_matrix = np.zeros((num_freqs, self.count, self.count), dtype=complex)

            # Map the self.s_params internal list arrays to the s-matrix grid
            for i in range(self.count):
                for j in range(self.count):
                    if self.is_valid(self.s_params[j][i]):
                        s_matrix[:, j, i] = self.s_params[j][i]

            # Pack parameters into a scikit-rf Network structure (assuming 50 Ohm reference impedance)
            ntwk = rf.Network(f=self.frequencies, f_unit='Hz', s=s_matrix, z0=50)

            # Dynamically derive the extension matching the port configuration (.s2p, .s4p, etc.)
            ts_filename = cfg.arguments.output / f"simulation_results.s{self.count}p"
            ntwk.write_touchstone(str(ts_filename))

            logger.info(f"✨ Successfully generated Touchstone file: {ts_filename}")
        except ImportError:
            logger.error("Failed to export Touchstone file: 'scikit-rf' (skrf) is not installed in your environment.")
        except Exception as e:
            logger.error(f"Failed to export Touchstone file: {e}")


    def render_s_params(self) -> None:
        """Render all S parameter plots to files."""
        logger.info("Rendering S-parameter plots")
        plt.style.use(PLOT_STYLE)
        for i in range(self.count):
            if self.is_valid(self.s_params[i][i]):
                if cfg.arguments.plot_phase:
                    fig, (ax1, ax2) = plt.subplots(2)
                else:
                    fig, ax1 = plt.subplots()
                for j in range(self.count):
                    s_param = self.s_params[j][i]
                    if i + 1 > 9 or j + 1 > 9:
                        s_label = "$S_{" + f"{j + 1},{i + 1}" + "}$"
                    else:
                        s_label = "$S_{" + f"{j + 1}{i + 1}" + "}$"
                    if self.is_valid(s_param):
                        ax1.plot(
                            self.frequencies / 1e9,
                            20 * np.log10(np.abs(s_param)),
                            label=s_label,
                        )
                fig.legend(loc="center left", bbox_to_anchor=(0.92, 0.5))
                fig.supxlabel("Frequency [GHz]")
                ax1.set_ylabel("Magnitude [dB]")
                ax1.grid(True)
                bottom, top = ax1.get_ylim()
                ax1.set_ylim([min(bottom, -60), max(top, 5)])

                if cfg.arguments.plot_phase:
                    for j in range(self.count):
                        s_param = self.s_params[j][i]
                        if i > 9 or j > 9:
                            s_label = "$S_{" + f"{j + 1},{i + 1}" + "}$"
                        else:
                            s_label = "$S_{" + f"{j + 1}{i + 1}" + "}$"
                        if self.is_valid(s_param):
                            ax2.plot(
                                self.frequencies / 1e9,
                                np.unwrap(np.angle(s_param, deg=True)),
                                label=s_label,
                            )
                    ax2.set_ylabel("Phase [°]")
                    ax2.grid(True)

                fig.savefig(
                    cfg.arguments.output / f"S_x{i + 1}.png", bbox_inches="tight", transparent=cfg.arguments.transparent
                )

    def render_diff_pair_s_params(self) -> None:
        """Render differential pair S parameter plots to files."""
        logger.info("Rendering differential pair S-parameter plots")
        plt.style.use(PLOT_STYLE)
        tut = cfg.tut
        if isinstance(tut, DifferentialPairConfig):
            pair = tut
            if (
                pair.correct
                and self.is_valid(self.s_params[pair.start_p][pair.start_p])
                and self.is_valid(self.s_params[pair.start_n][pair.start_n])
            ):
                fig, axes = plt.subplots()
                ports = [pair.start_p, pair.start_n, pair.stop_p, pair.stop_n]
                p1, n1, p2, n2 = ports
                s_param = self.calculate_diff_sparams(p1, n1, p1, n1)
                if self.is_valid(s_param):
                    axes.plot(
                        self.frequencies / 1e9,
                        20 * np.log10(np.abs(s_param)),
                        label="$SDD_{11}$",
                    )
                s_param = self.calculate_diff_sparams(p2, n2, p1, n1)
                if self.is_valid(s_param):
                    axes.plot(
                        self.frequencies / 1e9,
                        20 * np.log10(np.abs(s_param)),
                        label="$SDD_{21}$",
                    )
                axes.legend(loc="center left", bbox_to_anchor=(1, 0.5))
                axes.set_xlabel("Frequency [GHz]")
                axes.set_ylabel("Magnitude [dB]")
                axes.grid(True)
                bottom, top = axes.get_ylim()
                axes.set_ylim((min(bottom, -60), max(top, 5)))
                fig.savefig(
                    cfg.arguments.output / "SDD_Diff", bbox_inches="tight", transparent=cfg.arguments.transparent
                )

    def render_diff_impedance(self) -> None:
        """Render differential pair impedance plots to files."""
        logger.info("Rendering differential pair impedance plots")
        plt.style.use(PLOT_STYLE)

        tut = cfg.tut
        if isinstance(tut, DifferentialPairConfig):
            idx = 0
            pair = tut
            if (
                pair.correct
                and self.is_valid(self.s_params[pair.start_p][pair.start_p])
                and self.is_valid(self.s_params[pair.start_n][pair.start_n])
            ):
                fig, axes = plt.subplots()
                if self.is_valid(self.diff_impedances[idx]):
                    impedance = self.diff_impedances[idx]

                    fig, axs = plt.subplots(2)
                    axs[0].plot(self.frequencies / 1e9, np.abs(impedance))
                    axs[1].plot(
                        self.frequencies / 1e9,
                        np.angle(impedance, deg=True),
                        linestyle="dashed",
                        color="orange",
                    )

                    axs[0].set_ylabel("Magnitude, $|Z_{diff}| [\\Omega]$")
                    axs[1].set_ylabel("Angle, $arg(Z_{diff}) [^\\circ]$")
                    axs[1].set_xlabel("Frequency [GHz]")
                    axs[0].grid(True)
                    axs[1].grid(True)

                    interfaces = self.interfaces[pair.start_p]
                    if np.ndim(interfaces) > 0:
                        for interface in interfaces:
                            if cfg.arguments.boundaries and interface.diff_impedance_nominal is not None:
                                self.draw_boudaries(interface, axs, True)

                    bottom, top = axs[0].get_ylim()
                    axs[0].set_ylim([min(bottom, 0), max(top, 200)])
                    bottom, top = axs[1].get_ylim()
                    axs[1].set_ylim([min(bottom, -90), max(top, 90)])

                    fig.savefig(
                        cfg.arguments.output / "Z_diff.png", bbox_inches="tight", transparent=cfg.arguments.transparent
                    )
                else:
                    logger.error(
                        f"Reference impedances for ports in differential pair {pair.name} are not all equal. Cannot calculate impedance"  # noqa: E501
                    )

    def calculate_min_max_impedance(self, s11_margin: np.ndarray, z0: float) -> Tuple[float, float]:
        """Calculate aproximated min-max values for impedance (it assumes phase is 0)."""
        angles = [0, np.pi]
        reflection_coeffs = 10 ** (-s11_margin / 20) * (np.cos(angles) + 1j * np.sin(angles))
        impedances = z0 * (1 + reflection_coeffs) / (1 - reflection_coeffs)
        return (abs(impedances[0]), abs(impedances[1]))

    def render_impedance(self) -> None:
        """Render all ports impedance plots to files."""
        logger.info("Rendering impedance plots")
        plt.style.use(PLOT_STYLE)
        for port, impedance in enumerate(self.impedances):
            if self.is_valid(impedance):
                fig, axs = plt.subplots(2)
                axs[0].plot(self.frequencies / 1e9, np.abs(impedance))
                axs[1].plot(
                    self.frequencies / 1e9,
                    np.angle(impedance, deg=True),
                    linestyle="dashed",
                    color="orange",
                )

                axs[0].set_ylabel("Magnitude, $|Z_{" + str(port) + r"}| [\Omega]$")
                axs[1].set_ylabel("Angle, $arg(Z_{" + str(port) + r"}) [^\circ]$")
                axs[1].set_xlabel("Frequency [GHz]")
                axs[0].grid(True)
                axs[1].grid(True)

                interfaces = self.interfaces[port]
                if np.ndim(interfaces) > 0:
                    for interface in interfaces:
                        if cfg.arguments.boundaries and interface.se_impedance_nominal is not None:
                            self.draw_boudaries(interface, axs)

                bottom, top = axs[0].get_ylim()
                axs[0].set_ylim([min(bottom, 0), max(top, 100)])
                bottom, top = axs[1].get_ylim()
                axs[1].set_ylim([min(bottom, -90), max(top, 90)])

                fig.savefig(
                    cfg.arguments.output / f"Z_{port + 1}.png",
                    bbox_inches="tight",
                    transparent=cfg.arguments.transparent,
                )

    def get_impedance_boundaries(self, interface: Interface, diff: bool = False) -> tuple[float, float]:
        """Get impedance boundaries."""
        if not isinstance(interface, Interface):
            return float("nan"), float("nan")
        if diff:
            impedance_nominal = interface.diff_impedance_nominal
            if impedance_nominal is None:
                return float("nan"), float("nan")
            impedance_tolerance = interface.diff_impedance_tolerance
        else:
            impedance_nominal = interface.se_impedance_nominal
            if impedance_nominal is None:
                return float("nan"), float("nan")
            impedance_tolerance = interface.se_impedance_tolerance
        z_tolerance = impedance_nominal * impedance_tolerance
        min_z = np.real(impedance_nominal - z_tolerance)
        max_z = np.real(impedance_nominal + z_tolerance)
        return min_z, max_z

    def draw_boudaries(self, interface: Interface, axs: List[Axes], diff: bool = False) -> None:
        """Render boundaries on a plot."""
        min_z, max_z = self.get_impedance_boundaries(interface, diff)
        if np.isnan(min_z):
            return

        axs[0].axhline(min_z, linestyle="solid", color="orange", alpha=0.5)
        axs[0].axhline(max_z, linestyle="solid", color="orange", alpha=0.5)

        min_freq = float(interface.min_frequency) / 1e9
        max_freq = float(interface.max_frequency) / 1e9
        axs[0].axvline(min_freq, linestyle="solid", color="orange", alpha=0.5)
        axs[0].axvline(max_freq, linestyle="solid", color="orange", alpha=0.5)
        square = plt.Rectangle(
            (min_freq, min_z), max_freq - min_freq, np.real(max_z - min_z), color="orange", alpha=0.3
        )
        axs[0].add_patch(square)

    def verify_boundaries(self, idx: int, diff: bool = False) -> None:
        """Verify if results are inside boundaries for defined interface."""
        interfaces = self.interfaces[idx]
        if np.ndim(interfaces) == 0 and np.isnan(interfaces):
            return
        for interface in interfaces:
            min_z, max_z = self.get_impedance_boundaries(interface, diff)
            if np.isnan(min_z):
                return
            error_message = "Interface {interface.name}: Impedance (local extremum {extr_z:.2f}Ω) is \
out of range ({min_z:.2f}Ω-{max_z:.2f}Ω) at {range_bottom:.0f}-{range_top:.0f} MHz for "
            if diff:
                impedance = self.diff_impedances[idx]
                logger.info(f"Verifying diff boundaries for pair {idx}")
                error_message += "pair {idx}"
            else:
                impedance = self.impedances[idx]
                logger.info(f"Verifying se boundaries for port {idx}")
                error_message += "port {idx}"
            min_freq = float(interface.min_frequency)
            max_freq = float(interface.max_frequency)
            abs_impedance = np.abs(impedance)
            extr_z = interface.se_impedance_nominal
            range_bottom = None
            range_top = None
            in_range_segment = False
            for i, item in enumerate(abs_impedance):
                freq = self.frequencies[i]
                if not (min_freq <= freq <= max_freq):
                    continue
                if not min_z <= item <= max_z:
                    if (item < min_z and item < extr_z) or (item > max_z and item > extr_z):
                        extr_z = item
                    freq_mhz = freq / 1e6
                    if not in_range_segment:
                        range_bottom = freq_mhz
                        range_top = freq_mhz
                        in_range_segment = True
                    else:
                        range_top = freq_mhz
                elif in_range_segment:
                    in_range_segment = False
                    logger.error(error_message.format(**locals()))
                    extr_z = interface.se_impedance_nominal
            if in_range_segment:
                logger.error(error_message.format(**locals()))

    def render_smith(self) -> None:
        """Render port reflection smithcharts to files."""
        logger.info("Rendering smith charts")
        plt.style.use(PLOT_STYLE)
        net = skrf.Network(frequency=self.frequencies / 1e9, s=self.s_params.transpose(2, 0, 1))
        for port in range(self.count):
            if self.is_valid(self.s_params[port][port]):
                fig, axes = plt.subplots()
                s11_margin = cfg.all_ports[port].db_margin
                vswr_margin = (10 ** (s11_margin / 20) + 1) / (10 ** (s11_margin / 20) - 1)
                net.plot_s_smith(
                    m=port,
                    n=port,
                    ax=axes,
                    draw_labels=False,
                    show_legend=True,
                    draw_vswr=[vswr_margin],
                )
                handles, labels = axes.get_legend_handles_labels()
                axes.legend(handles, [f"S{port + 1}{port + 1}"], bbox_to_anchor=(1.0, 0.5), loc="center left")
                fig.savefig(
                    cfg.arguments.output / f"S_{port + 1}{port + 1}_smith.png",
                    bbox_inches="tight",
                    transparent=cfg.arguments.transparent,
                )

    def render_trace_delays(self) -> None:
        """Render all trace delay plots to files."""
        logger.info("Rendering trace delay plots")
        plt.style.use(PLOT_STYLE)
        tut = cfg.tut
        if isinstance(tut, SingleEndedConfig):
            trace = tut
            if trace.correct and self.is_valid(self.delays[trace.stop][trace.start]):
                fig, axes = plt.subplots()
                axes.plot(
                    self.frequencies / 1e9,
                    self.delays[trace.stop][trace.start] * 1e9,
                    label=f"{trace.name} delay",
                )
                axes.legend(loc="center left", bbox_to_anchor=(0.5, 1))
                axes.set_xlabel("Frequency [GHz]")
                axes.set_ylabel("Trace delay [ns]")
                axes.grid(True)
                fig.savefig(
                    cfg.arguments.output / "delay.png",
                    bbox_inches="tight",
                    transparent=cfg.arguments.transparent,
                )

        if isinstance(tut, DifferentialPairConfig):
            pair = tut
            if (
                pair.correct
                and self.is_valid(self.delays[pair.stop_n][pair.start_n])
                and self.is_valid(self.delays[pair.stop_p][pair.start_p])
            ):
                fig, axes = plt.subplots()
                axes.plot(
                    self.frequencies / 1e9,
                    self.delays[pair.stop_n][pair.start_n] * 1e9,
                    label="N trace delay",
                )
                axes.plot(
                    self.frequencies / 1e9,
                    self.delays[pair.stop_p][pair.start_p] * 1e9,
                    label="P trace delay",
                )
                axes.legend(loc="center left", bbox_to_anchor=(1, 0.5))
                axes.set_xlabel("Frequency [GHz]")
                axes.set_ylabel("Trace delay [ns]")
                axes.grid(True)
                fig.savefig(
                    cfg.arguments.output / "delay.png",
                    bbox_inches="tight",
                    transparent=cfg.arguments.transparent,
                )

    def save_to_file(self) -> None:
        """Save all parameters to files."""
        for i, _ in enumerate(self.s_params):
            if self.is_valid(self.s_params[i][i]):
                self.save_port_to_file(i, cfg.arguments.output)

    def save_port_to_file(self, port_number: int, path: Path) -> None:
        """Save all parameters from single excitation."""
        frequencies = np.transpose([self.frequencies]) / 1e6
        s_params = np.transpose(self.s_params[:, port_number, :], (1, 0))
        delays = np.transpose(self.delays[:, port_number, :], (1, 0))
        impedances = np.transpose([self.impedances[port_number]])

        header: str = "Frequency [MHz],"
        header += "".join([f"|S{i}-{port_number}| [-]," for i, _ in enumerate(self.s_params[port_number])])
        header += "".join([f"Arg(S{i}-{port_number}) [rad]," for i, _ in enumerate(self.s_params[port_number])])
        header += "".join([f"Delay {port_number}>{i} [s]," for i, _ in enumerate(self.delays[port_number])])
        header += f"|Z{port_number}| [Ohm],"
        header += f"Arg(Z{port_number}) [rad]"
        file_path = f"Port_{port_number}_data.csv"

        output = np.hstack(
            [
                frequencies,
                np.abs(s_params),
                np.angle(s_params),
                delays,
                np.abs(impedances),
                np.angle(impedances),
            ]
        )
        logger.debug("Saving port no. %d parameters to file: %s", port_number, file_path)
        np.savetxt(path / file_path, output, fmt="%e", delimiter=", ", header=header, comments="")

    def sparam_to_file(self) -> None:
        """Save all parameters to files."""
        for i, _ in enumerate(self.s_params):
            if self.is_valid(self.s_params[i][i]):
                file_path = SIMULATION_DIR / sparam_path_pat.format(i)
                indexes = cfg.tut_port_indexes()

                self.sparam_port_to_file(i, file_path, indexes)
                if len(indexes) != len(cfg.all_ports):
                    self.sparam_port_to_file(i, file_path.with_stem(file_path.stem + "_all"))

    def sparam_port_to_file(self, port_number: int, path: Path, indexes: list[int] | None = None) -> None:
        """Save all parameters from single excitation."""
        if not indexes:
            indexes = list(range(len(cfg.all_ports)))
        frequencies = np.transpose([self.frequencies]) / 1e6
        s_params = np.transpose(self.s_params[indexes, port_number, :], (1, 0))

        header: str = "Frequency [MHz], "
        header += "".join([f"re(S{i}-{port_number}), " for i in indexes])
        header += "".join([f"im(S{i}-{port_number}), " for i in indexes])

        output = np.hstack([frequencies, np.real(s_params), np.imag(s_params)])
        logger.debug("Saving port no. %d parameters to file: %s", port_number, path)
        np.savetxt(path, output, fmt="%g", delimiter=", ", header=header, comments="")

    def load_sparams(self) -> None:
        """Load s-param from CSV file."""
        nprect = np.vectorize(rect)
        for idx, port in enumerate(cfg.all_ports):
            if not port.excite:
                continue
            fpath = cfg.arguments.input / sparam_path_pat.format(idx)
            if not fpath.exists():
                afpath = fpath.absolute()
                logger.error(
                    f"Input file with s-parameters ({afpath}) could not be found. Did you run simulation step?"
                )
                sys.exit(1)
            with open(fpath, "r", encoding="utf-8") as csvfile:
                reader = csv.reader(csvfile, delimiter=",", quotechar='"')
                header = next(reader, [])
                freq_mul = 1.0
                freq_col = 0
                s_map: Dict[str, Dict[Tuple[int, int], int]] = {"mag": {}, "arg": {}, "re": {}, "im": {}}
                ph_degrees = {}
                for col_num, cell in enumerate(header):
                    lcell = cell.lower().strip()
                    if "freq" in lcell:
                        if "kHz" in cell:
                            freq_mul = 1e3
                        elif "MHz" in cell:
                            freq_mul = 1e6
                        elif "GHz" in cell:
                            freq_mul = 1e9
                        freq_col = col_num
                    else:
                        maybe_sxx = re.search(r"s([0-9]+)[,-]?([0-9]+)", lcell)
                        if maybe_sxx is None:
                            continue
                        _sxx = maybe_sxx.group(1, 2)
                        sxx = int(_sxx[0]), int(_sxx[1])
                        if "mag" in lcell or "abs" in lcell or lcell.startswith("|"):
                            s_map["mag"][sxx] = col_num
                        elif "ang" in lcell or "arg" in lcell or "ph" in lcell:
                            s_map["arg"][sxx] = col_num
                            ph_degrees[sxx] = "deg" in lcell or "°" in lcell
                        elif "re" in lcell:
                            s_map["re"][sxx] = col_num
                        elif "im" in lcell:
                            s_map["im"][sxx] = col_num

                data = np.loadtxt(csvfile, delimiter=",").T
                self.frequencies = data[freq_col, :] * freq_mul
                for sxx, col in s_map["mag"].items():
                    arg = s_map["arg"].get(sxx, None)
                    if arg is None:
                        logger.error(
                            f"S-param CSV error: no phase data matching `mag(S{sxx[0]}-{sxx[1]})` from column {col}!"
                        )
                        raise Exception("S-param CSV parse error")
                    phase = np.deg2rad(data[arg, :]) if ph_degrees[sxx] else data[arg, :]

                    self.s_params[sxx[0], sxx[1], :] = nprect(data[col, :], phase)

                for sxx, col in s_map["re"].items():
                    im = s_map["im"].get(sxx, None)
                    if im is None:
                        logger.error(
                            f"S-param CSV error: no imaginary data matching `re(S{sxx[0]}-{sxx[1]})` from column {col}!"
                        )
                        raise Exception("S-param CSV parse error")
                    self.s_params[sxx[0], sxx[1], :] = data[col, :] + data[im, :] * 1j

    def se_network(self, signal: SingleEndedConfig | DifferentialPairConfig) -> skrf.Network | None:
        """Single-ended network: 2-port (or 1-port) for SE trace, 4-port (or 2-port) for diff pair.

        Ports are grouped by end: (start_p, start_n, stop_p, stop_n).
        """
        raw: tuple[int, ...] = (
            (signal.start_p, signal.start_n, signal.stop_p, signal.stop_n)
            if isinstance(signal, DifferentialPairConfig)
            else (signal.start, signal.stop)
        )
        ends = tuple((p,) for p in dict.fromkeys(raw))
        logger.info("Creating and filling SE matrix")
        return self.network_common("data_se", "single ended", ends, signal, is_mixed_mode=False)

    def sdd_network(self, signal: DifferentialPairConfig) -> skrf.Network | None:
        """S2P of a differential pair (SDD, referenced to 2*Z0), or S1P without a distinct stop end."""
        ends = tuple(dict.fromkeys(((signal.start_p, signal.start_n), (signal.stop_p, signal.stop_n))))
        logger.info("Creating and filling SDD matrix")
        return self.network_common("data_sdd", "differential pair (mixed-mode SDD)", ends, signal, is_mixed_mode=True)

    def network_common(
        self,
        name: str,
        kind: str,
        ends: tuple[tuple[int, ...], ...],
        signal: SingleEndedConfig | DifferentialPairConfig,
        is_mixed_mode: bool,
    ) -> skrf.Network | None:
        """Build a 1-, 2-, or 4-port skrf.Network from grouped port ends."""
        ports = tuple(p for end in ends for p in end)

        if len({self.reference_zs[p] for p in ports}) != 1:
            logger.warning(f"{signal.name}: port impedances differ, skipping touchstone")
            return None

        # Diff-pair exports (SE 4-port, SDD 2-port) use end-to-end symmetry; SE trace 2-port uses lossless reflection
        matrix = self._build_matrix(
            signal.name,
            ends,
            use_end_symmetry=isinstance(signal, DifferentialPairConfig),
            is_mixed_mode=is_mixed_mode,
        )
        if matrix is None:
            return None

        z0 = float(np.real(self.reference_zs[ports[0]])) * (2 if is_mixed_mode else 1)
        return skrf.Network(
            frequency=skrf.Frequency.from_f(self.frequencies, unit="Hz"),
            s=matrix,
            z0=z0,
            name=name,
            comments=f"gerber2ems {kind} {signal.name}, ports {tuple(p + 1 for p in ports)}",
        )

    def save_touchstones(self) -> None:
        """Save all touchstone files."""
        if cfg.tut is None:
            logger.info("No trace under test configured, skipping touchstone export")
            return
        networks = [self.se_network(cfg.tut)]
        if isinstance(cfg.tut, DifferentialPairConfig):
            networks.append(self.sdd_network(cfg.tut))
        ntw: skrf.Network
        for ntw in filter(None, networks):
            ntw.write_touchstone(dir=str(RESULTS_DIR))
            logger.info(f"Saved touchstone {ntw.name}.s{ntw.nports}p")

    def _build_matrix(
        self,
        name: str,
        ends: tuple[tuple[int, ...], ...],
        use_end_symmetry: bool,
        is_mixed_mode: bool = False,
    ) -> np.ndarray | None:
        """Build an (n_freq, N, N) S-matrix over `ends`, filling unexcited ends by reciprocity and symmetry."""
        n = len(ends)
        matrix = np.empty((len(self.frequencies), n, n), dtype=np.complex128)

        def lookup(r: int, c: int) -> tuple[np.ndarray, str]:
            for i, j in ((r, c), (c, r)):
                raw = (
                    self.calculate_diff_sparams(*ends[i], *ends[j])
                    if is_mixed_mode
                    else self.s_params[ends[i]][ends[j]]
                )
                val = np.asarray(raw, dtype=np.complex128)
                if self.is_valid(val) or (i, j) == (c, r):
                    return val, f"SDD{i + 1}{j + 1}" if is_mixed_mode else f"S{ends[i][0] + 1}{ends[j][0] + 1}"
            raise AssertionError("unreachable")

        for r in range(n):
            for c in range(n):
                val, src = lookup(r, c)
                target = f"SDD{r + 1}{c + 1}" if is_mixed_mode else f"S{ends[r][0] + 1}{ends[c][0] + 1}"
                if self.is_valid(val) and src != target:
                    logger.debug(f"{name}: {target} estimated from {src} by reciprocity")

                # End-to-end symmetry: ends are grouped (start..., stop...)
                # XOR n // 2 swaps start and stop (n=4: 0<->2, 1<->3; n=2: 0<->1)
                if not self.is_valid(val) and use_end_symmetry and n in (2, 4):
                    mr, mc = r ^ (n // 2), c ^ (n // 2)
                    val, src = lookup(mr, mc)
                    if self.is_valid(val):
                        logger.debug(f"{name}: {target} estimated from {src} by end-to-end symmetry")

                # Lossless reciprocity: estimate unexcited reflection S22 = -conj(S11) * exp(2j * angle(S21))
                if not self.is_valid(val) and not use_end_symmetry and n == 2 and r == c:
                    other = 1 - r
                    s_other, src_other = lookup(other, other)
                    s_trans, src_trans = lookup(r, other)
                    if self.is_valid(s_other) and self.is_valid(s_trans):
                        val = -np.conj(s_other) * np.exp(2j * np.angle(s_trans))
                        logger.debug(
                            f"{name}: {target} estimated from {src_other} and {src_trans} via lossless reciprocity"
                        )

                if not self.is_valid(val):
                    logger.warning(
                        f"{name}: {target} can not be obtained by none of following \
assumptions (reciprocity, end2end symmetry, lossless reciprocity), skipping touchstone"
                    )
                    return None

                matrix[:, r, c] = val

        return matrix

    @staticmethod
    def is_valid(array: np.ndarray) -> bool:
        """Check if array doesn't have any NaN's."""
        return not np.any(np.isnan(array))
