"""Hardware catalogue and derived parameters of the NAD model.

Every value is taken from the datasheet of the reference component (see
`SOURCES`) or is an explicitly labelled modelling assumption.  The conversions
from currents and data rates to per-Kbit charges and airtime capacities are
Eqs. (S102)-(S104) of the Supplementary Material:

    e_tx = I_tx / (3600 R),     e_rx = I_rx / (3600 R)        [mAh/Kbit]
    e_a  = (I_rx T_listen + I_sleep (tau* - T_listen)) / 3600 [mAh/period]
    kappa = beta R tau*                                       [Kbit/period]

with currents in mA, rates R in kb/s and times in s.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict

# ---------------------------------------------------------------------------
# Datasheet sources (cited in Supplementary Sec. S-V, Table S-VII)
# ---------------------------------------------------------------------------
SOURCES = {
    "T1": "Silicon Labs EFR32MG21 data sheet: RX 9.4 mA (250 kbps O-QPSK), TX 33.8 mA @ +10 dBm, EM2 5.0 uA",
    "T2": "Nordic nRF52840 PS: RX 6.53 mA (802.15.4, DC/DC), TX 16.4 mA @ +8 dBm, System ON 3.16 uA",
    "T3": "Silicon Labs MGM210P data sheet: RX 9.4 mA (250 kbps), TX 181.3 mA @ +20 dBm (MGM210Px32), EM2 5.1 uA; ~US$14 (Farnell)",
    "router": "Digi XBee 3 Zigbee 3.0 data sheet: TX 40 mA @ +8 dBm, RX 17 mA, power-down 2 uA, outdoor LoS range up to 1200 m",
    "gateway": "Digi XBee gateway with XBee 3 PRO radio (LoS up to 3200 m); mains/solar powered",
    "actuator": "Rain Bird CP075 valve + XBee 3 radio (radio energy only; valve supplied separately)",
    "box": "Hammond 1554F2GYCL, 120 x 90 x 61 mm, IP68",
    "S1": "DFRobot SEN0308 waterproof capacitive soil moisture sensor: 5 mA operating current, US$14.90",
    "S2": "Sensirion SHT31 (Adafruit SHT31-D breakout): 0.8 mA while measuring, 15 ms (high repeatability)",
    "S3": "ams TSL2561 (breakout): 0.24 mA active, 402 ms integration",
    "B1": "Tadiran TL-5903, 3.6 V, 2400 mAh Li-SOCl2 AA",
    "B2": "Panasonic NCR18650B, 3.6 V, 3400 mAh",
    "M1": "Adesto AT45DB641E, 64 Mbit = 65,536 Kbit",
    "M2": "Microchip 25AA1024, 1 Mbit = 1,024 Kbit",
}


@dataclass(frozen=True)
class Transceiver:
    name: str
    cost: float          # $
    range_km: float      # rho^c_t
    rate_kbps: float     # R_t
    i_tx_mA: float
    i_rx_mA: float
    i_sleep_mA: float


@dataclass(frozen=True)
class SensorType:
    name: str
    cost: float          # c_s ($)
    range_km: float      # rho_s (representativeness radius of one reading)
    volume: float        # V_s (cm^3)
    tau_s: float         # sampling interval (s)
    h: float             # payload per period (Kbit)
    mu: float            # command size (Kbit)
    i_mA: float          # current while measuring
    t_meas_s: float      # measurement (incl. warm-up) time per reading


@dataclass(frozen=True)
class StandardDevice:
    name: str
    cost: float
    h: float             # payload per period (Kbit)
    mu: float            # command size (Kbit)
    range_km: float
    rate_kbps: float = 250.0
    i_tx_mA: float = 0.0
    i_rx_mA: float = 0.0
    i_sleep_mA: float = 0.0
    E_std: float = math.inf   # battery capacity (mAh); inf = permanent supply


@dataclass
class Params:
    """All parameters of an NAD instance that do not depend on geometry."""
    sensors: Dict[str, SensorType]
    transceivers: Dict[str, Transceiver]
    batteries: Dict[str, tuple]      # name -> (cost, mAh)
    memories: Dict[str, tuple]       # name -> (cost, Kbit)
    actuator: StandardDevice
    router: StandardDevice
    gateway: StandardDevice
    # protective box
    c_p: float = 25.0
    V_bar: float = 5.0               # free mounting volume for sensor boards (cm^3) -- assumption
    P: int = 3
    D: int = 3
    C: int = 2
    mu_n: float = 0.28               # command to a sensor node (Kbit)
    # radio / MAC
    beta: float = 0.01               # max duty cycle
    T_listen: float = 6.0            # synchronized listening time per period (s) -- assumption
    P_pay: float = 0.64              # 80-byte Zigbee APS payload per frame (Kbit)
    omega: float = 0.512             # 64 bytes of PHY/MAC/NWK/APS overhead + ACK per frame (Kbit)
    # planning
    L: int = 34560                   # periods (two years of 30-min periods, 360-day years)
    payload_scale: float = 1.0       # x1, x10, x100 for the high-rate scenario

    # ---------------- derived quantities ----------------
    @property
    def tau_star(self) -> float:
        return max(s.tau_s for s in self.sensors.values())

    def kappa(self, rate_kbps: float) -> float:
        return self.beta * rate_kbps * self.tau_star

    @staticmethod
    def e_per_kbit(i_mA: float, rate_kbps: float) -> float:
        return i_mA / (3600.0 * rate_kbps)

    def e_active(self, i_rx_mA: float, i_sleep_mA: float) -> float:
        return (i_rx_mA * self.T_listen + i_sleep_mA * (self.tau_star - self.T_listen)) / 3600.0

    # transceivers of sensor nodes
    def trx(self, t: str) -> dict:
        x = self.transceivers[t]
        return dict(cost=x.cost, range=x.range_km, kappa=self.kappa(x.rate_kbps),
                    e_tx=self.e_per_kbit(x.i_tx_mA, x.rate_kbps),
                    e_rx=self.e_per_kbit(x.i_rx_mA, x.rate_kbps),
                    e_a=self.e_active(x.i_rx_mA, x.i_sleep_mA))

    def std(self, k: str) -> dict:
        d = {"a": self.actuator, "r": self.router, "g": self.gateway}[k]
        return dict(cost=d.cost, h=d.h * self.payload_scale, mu=d.mu, range=d.range_km,
                    kappa=self.kappa(d.rate_kbps),
                    e_tx=self.e_per_kbit(d.i_tx_mA, d.rate_kbps) if d.rate_kbps else 0.0,
                    e_rx=self.e_per_kbit(d.i_rx_mA, d.rate_kbps) if d.rate_kbps else 0.0,
                    e_a=self.e_active(d.i_rx_mA, d.i_sleep_mA), E_std=d.E_std,
                    h_tilde=self.packetize(d.h * self.payload_scale) if d.h > 0 else 0.0)

    def sensor(self, s: str) -> dict:
        x = self.sensors[s]
        return dict(cost=x.cost, range=x.range_km, volume=x.volume, h=x.h * self.payload_scale,
                    mu=x.mu, e=x.i_mA * x.t_meas_s / 3600.0)

    def frames(self, h: float) -> int:
        return int(math.ceil(h / self.P_pay - 1e-12)) if h > 0 else 0

    def packetize(self, h: float) -> float:
        return h + self.omega * self.frames(h)

    @property
    def H(self) -> float:
        return self.P * max(self.sensor(s)["h"] for s in self.sensors)

    def table(self) -> dict:
        """Derived per-transceiver parameters (Table S-VIII)."""
        return {t: self.trx(t) for t in self.transceivers}


def default_params(**overrides) -> Params:
    sensors = {
        "S1": SensorType("S1", 14.90, 0.5, 0.10, 1800, 0.36, 0.30, 5.0, 0.200),
        "S2": SensorType("S2", 12.00, 0.5, 0.59, 1800, 0.32, 0.28, 0.8, 0.015),
        "S3": SensorType("S3", 6.00, 0.5, 0.94, 1800, 0.32, 0.28, 0.24, 0.402),
    }
    transceivers = {
        "T1": Transceiver("T1", 4.50, 1.0, 250, 33.8, 9.4, 5.0e-3),
        "T2": Transceiver("T2", 2.50, 0.8, 250, 16.4, 6.53, 3.16e-3),
        "T3": Transceiver("T3", 14.10, 2.0, 250, 181.3, 9.4, 5.1e-3),
    }
    batteries = {"B1": (6.0, 2400.0), "B2": (8.0, 3400.0)}
    memories = {"M1": (2.5, 65536.0), "M2": (1.5, 1024.0)}
    actuator = StandardDevice("a", 45.0, 0.24, 0.28, 0.8, 250, 40.0, 17.0, 2.0e-3, 4800.0)
    router = StandardDevice("r", 30.0, 0.24, 0.28, 1.2, 250, 40.0, 17.0, 2.0e-3, 4800.0)
    gateway = StandardDevice("g", 150.0, 0.0, 0.28, 2.0, 250, 0.0, 0.0, 0.0, math.inf)
    p = Params(sensors, transceivers, batteries, memories, actuator, router, gateway)
    for k, v in overrides.items():
        setattr(p, k, v)
    return p
