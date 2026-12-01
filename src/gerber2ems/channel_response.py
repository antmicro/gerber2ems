"""Calculate & Plot channel step response based on channel S-parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import matplotlib.pyplot as plt
import numpy as np
from skrf import Network

from gerber2ems.config import Channel, ComplexD1, Config, FloatD1
from gerber2ems.constants import PLOT_STYLE

cfg = Config()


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

    z_load = channel.receiver.simple_model_receive().impedance_receive(omega)
    z_source = channel.source.simple_model_source().impedance_source(omega)
    gamma_source = (z_source - network.z0) / (z_source + network.z0)
    gamma_load = (z_load - network.z0) / (z_load + network.z0)

    s11, s21, s12, s22 = network.s[:, 0, 0], network.s[:, 1, 0], network.s[:, 0, 1], network.s[:, 1, 1]
    denominator = (1.0 - s11 * gamma_source) * (1.0 - s22 * gamma_load) - s12 * s21 * gamma_source * gamma_load

    return network.z0 / (z_source + network.z0) * s21 * (1.0 + gamma_load) / denominator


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
        """Initialize class with pulse signal for calculation of step response."""
        f_max = max(channel_network.f)  # [Hz]
        dt = 1.0 / (2.0 * f_max)
        duration = 1 / channel.bitrate
        n = 1 << int(np.ceil(np.log2(duration / dt)))
        time = np.arange(n) * dt
        src = channel.source.simple_model_source()
        wave = _make_pulse(time, duration / 2, duration / 8, duration / 256, duration / 256, src.v_high, src.v_low)
        return cls(channel, channel_network, time, wave)

    def calculate_response(self) -> None:
        """Calculate response of loaded two-port channel for defined source signal."""
        network = self.channel_network.extrapolate_to_dc(points=len(self.time), kind="quadratic")
        transfer = _calculate_transfer_function(network, self.channel)

        source_spectrum = np.fft.rfft(self.source_voltage)
        receiver_spectrum = source_spectrum * transfer
        self.receiver_voltage = np.fft.irfft(receiver_spectrum)

    def plot(self, title: str, filename: str) -> None:
        """Plot source and receiver voltage waveforms."""
        plt.style.use(PLOT_STYLE)
        fig = plt.figure()

        time_ns = self.time * 1e9
        plt.plot(time_ns, self.source_voltage, label="Source", linestyle="--")
        plt.plot(time_ns, self.receiver_voltage, label="Receiver")

        plt.xlabel("Time [ns]")
        plt.ylabel("Voltage [V]")
        plt.title(title)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        ofile = cfg.arguments.output / f"{filename}.png"
        fig.savefig(ofile, bbox_inches="tight", transparent=cfg.arguments.transparent)


def plot_channel_response(channel: Channel, network: Network) -> None:
    """Calculate & Plot channel step response."""
    response = ChannelResponse.init_pulse(channel, network)
    response.calculate_response()
    response.plot("Pulse response of a channel", "pulse_channel_response")
