"""Calculate & Plot channel pulse response based on channel S-parameters."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Self

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
from skrf import Network

from gerber2ems.config import Channel, ComplexD1, Config, FloatD1
from gerber2ems.constants import PLOT_STYLE

cfg = Config()
logger = logging.getLogger(__name__)

_TIME_RESOLUTION_MUL = 256
_FREQ_RESOLUTION_MUL = 4
_FREQ_EXTRAPOLATE_MUL = 4


def _make_pulse(
    time: FloatD1, t_high: float, t_start: float, t_rise: float, t_fall: float, v_high: float, v_low: float
) -> FloatD1:
    """Generate a trapezoidal single pulse."""
    if t_rise <= 0 or t_fall <= 0 or t_high <= 0:
        raise ValueError("Pulse times must be positive.")
    rise = np.clip((time - t_start) / t_rise, 0.0, 1.0)
    fall_start = t_start + t_high
    fall = np.clip((time - fall_start) / t_fall, 0.0, 1.0)

    return (v_high - v_low) * np.minimum(rise, 1.0 - fall) + v_low


def _calculate_transfer_function(network: Network, channel: Channel) -> ComplexD1:
    """Calculate loaded source-to-receiver voltage transfer."""
    omega = 2.0 * np.pi * network.f

    z_load = channel.receiver.simple_model_receive().impedance(omega)
    z_source = channel.source.simple_model_source().impedance(omega)
    z0 = network.z0[0][0]
    gamma_source = (z_source - z0) / (z_source + z0)
    gamma_load = (z_load - z0) / (z_load + z0)
    s11, s21, s12, s22 = network.s[:, 0, 0], network.s[:, 1, 0], network.s[:, 0, 1], network.s[:, 1, 1]
    denominator = (1.0 - s11 * gamma_source) * (1.0 - s22 * gamma_load) - s12 * s21 * gamma_source * gamma_load
    return z0 / (z0 + z_source) * s21 * (1.0 + gamma_load) / denominator


def _extrapolate_s_parameters(network: Network, target_frequency: FloatD1) -> Network:
    """Extrapolate complex S-parameters onto FFT frequency bins."""
    result = np.zeros((len(target_frequency), 2, 2), dtype=np.complex128)
    fm = len(target_frequency) // _TIME_RESOLUTION_MUL * _FREQ_EXTRAPOLATE_MUL
    for row in range(2):
        for col in range(2):
            interp = make_interp_spline(network.f, network.s[:, row, col], k=2)
            result[:fm, row, col] = interp(target_frequency[:fm])
            result[fm:, row, col] = result[fm - 1, row, col]

    ntwk = network.copy()
    ntwk.f, ntwk.s = target_frequency, result
    return ntwk


@dataclass
class ChannelResponse:
    """Calculated channel response."""

    channel: Channel
    channel_network: Network
    time: FloatD1
    source_voltage: FloatD1
    receiver_voltage: FloatD1 | None = None

    @classmethod
    def init_pulse(cls, channel: Channel, channel_network: Network) -> Self:
        """Initialize class with pulse signal for calculation of pulse response."""
        f_max = max(channel_network.f)  # [Hz]
        dt = 1.0 / (2.0 * f_max) / _TIME_RESOLUTION_MUL
        duration = 1 / channel.bitrate
        n = 1 << int(np.ceil(np.log2(duration / dt)))
        time = np.arange(_FREQ_RESOLUTION_MUL * n) * dt
        src = channel.source.simple_model_source()
        wave = _make_pulse(time, duration / 2, duration / 8, duration / 32, duration / 32, src.v_high, src.v_low)
        return cls(channel, channel_network, time, wave)

    def calculate_response(self) -> None:
        """Calculate response of loaded two-port channel for defined source signal."""
        frequency = np.fft.rfftfreq(len(self.time), (self.time[1] - self.time[0]))
        network = _extrapolate_s_parameters(self.channel_network, frequency)
        transfer = _calculate_transfer_function(network, self.channel)
        transfer[_FREQ_EXTRAPOLATE_MUL * len(frequency) // _TIME_RESOLUTION_MUL :] = 1e-6
        source_spectrum = np.fft.rfft(self.source_voltage)
        receiver_spectrum = source_spectrum * transfer
        self.receiver_voltage = np.fft.irfft(receiver_spectrum)

    def plot(self, title: str, filename: str) -> None:
        """Plot source and receiver voltage waveforms."""
        plt.style.use(PLOT_STYLE)
        fig = plt.figure()

        assert self.receiver_voltage is not None
        slic = 2 * len(self.time) // _FREQ_RESOLUTION_MUL
        time_ns = self.time[:slic] * 1e9
        plt.plot(time_ns, self.source_voltage[:slic], label="Source", linestyle="--")
        plt.plot(time_ns, self.receiver_voltage[:slic], label="Receiver", color="C2")

        plt.xlabel("Time [ns]")
        plt.ylabel("Voltage [V]")
        plt.title(title)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        ofile = cfg.arguments.output / f"{filename}.png"
        fig.savefig(ofile, bbox_inches="tight", transparent=cfg.arguments.transparent)


def plot_pulse_channel_response(channel: Channel, network: Network) -> None:
    """Calculate & Plot channel pulse response."""
    response = ChannelResponse.init_pulse(channel, network)
    response.calculate_response()
    response.plot("Pulse response of a channel", "pulse_channel_response")


def plot_channel_response(networks: list[Network]) -> None:
    """Plot channel responses for tut."""
    if not networks:
        logger.debug("Complete S-param network could not be obtained - skipping channel response processing")
        return
    logger.info("Calculate channel response")
    ntwk = networks[-1].copy()
    if ntwk.nports >= 2:
        ntwk.s[:, 1, 1] = ntwk.s[:, 0, 0]  # S22 = S11
        ntwk.s[:, 0, 1] = ntwk.s[:, 1, 0]  # S12 = S21
        plot_pulse_channel_response(cfg.tut.channel, ntwk)
    else:
        logger.info(f"Skipping channel response: {ntwk.name} is {ntwk.nports}-port")
