"""LoRa SX1262 Time-on-Air calculation aligned with RadioLib PhysicalLayer."""

from __future__ import annotations

import math


BANDWIDTHS = (7.8, 10.4, 15.6, 20.8, 31.25, 41.7, 62.5, 125.0, 250.0, 500.0)  # kHz, of the SX1262


def calculate_lora_airtime_ms(
    payload_bytes: int,
    sf: int = 9,
    bw_khz: float = 125.0,
    cr: int = 7,
    preamble_len: int = 8,
    crc_enabled: bool = True,
    implicit_header: bool = False,
    ldro: bool | None = None,
) -> float:
    """Calculate LoRa Time-on-Air in milliseconds using the Semtech SX1262 / RadioLib formula.

    Matches RadioLib PhysicalLayer::getNumSymbols & calculateTimeOnAir:
      cr may be passed as coding rate denominator 5..8 (4/5..4/8, e.g. LORA_CR=7)
      or RadioLib internal 1..4.
    """
    if payload_bytes < 0:
        raise ValueError("payload_bytes must be >= 0")
    if not (5 <= sf <= 12):
        raise ValueError(f"Invalid spreading factor SF{sf} (expected 5..12)")
    if bw_khz not in BANDWIDTHS:
        raise ValueError(f"Invalid bandwidth {bw_khz:g} kHz (expected one of {', '.join(f'{b:g}' for b in BANDWIDTHS)})")

    cr_denom = cr + 4 if cr <= 4 else cr
    if not (5 <= cr_denom <= 8):
        raise ValueError(f"Invalid coding rate {cr} (expected 1..4 or 5..8)")

    bw_hz = bw_khz * 1000.0
    symbol_us = ((1 << sf) * 1_000_000.0) / bw_hz

    # Low Data Rate Optimization is mandatory when symbol time >= 16.38 ms
    if ldro is None:
        ldro_active = (symbol_us >= 16380.0)
    else:
        ldro_active = ldro

    sf_coeff1_x4 = 25 if sf in (5, 6) else 17
    sf_coeff2 = 0 if sf in (5, 6) else 8
    sf_divisor = 4 * (sf - 2) if ldro_active else 4 * sf
    bits_per_crc = 16 if crc_enabled else 0
    n_symbol_header = 0 if implicit_header else 20

    bit_count = 8 * payload_bytes + bits_per_crc - 4 * sf + sf_coeff2 + n_symbol_header
    if bit_count < 0:
        bit_count = 0

    n_pre_coded = math.ceil(bit_count / sf_divisor) if bit_count > 0 else 0
    n_symbol_x4 = (preamble_len + 8) * 4 + sf_coeff1_x4 + n_pre_coded * cr_denom * 4
    total_us = (symbol_us * n_symbol_x4) / 4.0
    return total_us / 1000.0
