"""Lightweight GPU/RAM/AC laptop health watchdog (pure Python stdlib, zero external deps).

Library API:
  sample_health() -> dict
  evaluate_health(sample, max_temp=82.0, min_free_ram_gb=1.5, require_ac=False) -> (ok, reasons)
  wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.5, require_ac=False, ...)

CLI:
  python gpu_watchdog.py --once [--json] [--max-temp 82] [--pause-file .gpu_pause]
  python gpu_watchdog.py --interval 15 --max-temp 82 --log watchdog.jsonl --pause-file .gpu_pause
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def _query_nvidia_smi() -> dict | None:
    if shutil.which("nvidia-smi") is None:
        return None
    fields = (
        "name,temperature.gpu,utilization.gpu,memory.used,memory.total,"
        "power.draw,clocks.gr,clocks_event_reasons.hw_thermal_slowdown,"
        "clocks_event_reasons.sw_thermal_slowdown"
    )
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
    if not line:
        return None
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 9:
        return None

    def _f(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "name": parts[0],
        "temp_c": _f(parts[1]),
        "util_pct": _f(parts[2]),
        "vram_used_mib": _f(parts[3]),
        "vram_total_mib": _f(parts[4]),
        "power_w": _f(parts[5]),
        "clock_mhz": _f(parts[6]),
        "hw_thermal_throttle": parts[7].lower() == "active",
        "sw_thermal_throttle": parts[8].lower() == "active",
    }


def _query_ram_gb() -> tuple[float | None, float | None]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return (
                round(stat.ullAvailPhys / (1024 ** 3), 2),
                round(stat.ullTotalPhys / (1024 ** 3), 2),
            )
        return None, None

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: dict[str, int] = {}
        for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in ln:
                continue
            k, rest = ln.split(":", 1)
            toks = rest.strip().split()
            if toks and toks[0].isdigit():
                vals[k] = int(toks[0])
        avail_kb = vals.get("MemAvailable", vals.get("MemFree"))
        total_kb = vals.get("MemTotal")
        if avail_kb is not None and total_kb is not None:
            return round(avail_kb / (1024 ** 2), 2), round(total_kb / (1024 ** 2), 2)
    return None, None


def _query_power() -> dict:
    if os.name == "nt":
        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", ctypes.c_ubyte),
                ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong),
                ("BatteryFullLifeTime", ctypes.c_ulong),
            ]

        sps = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
            ac_online: bool | None = None if sps.ACLineStatus == 255 else (sps.ACLineStatus == 1)
            pct: int | None = None if sps.BatteryLifePercent == 255 else int(sps.BatteryLifePercent)
            return {"ac_online": ac_online, "battery_pct": pct}
    return {"ac_online": None, "battery_pct": None}


def sample_health() -> dict:
    ram_free, ram_total = _query_ram_gb()
    pwr = _query_power()
    return {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": _query_nvidia_smi(),
        "ram_free_gb": ram_free,
        "ram_total_gb": ram_total,
        "ac_online": pwr["ac_online"],
        "battery_pct": pwr["battery_pct"],
    }


def evaluate_health(
    sample: dict,
    max_temp: float = 82.0,
    min_free_ram_gb: float = 1.5,
    require_ac: bool = False,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    gpu = sample.get("gpu")
    if gpu is not None:
        temp = gpu.get("temp_c")
        if temp is not None and temp >= max_temp:
            reasons.append(f"gpu_temp {temp:.1f}C >= {max_temp:.1f}C")
        if gpu.get("hw_thermal_throttle"):
            reasons.append("gpu_hw_thermal_throttle_active")
        if gpu.get("sw_thermal_throttle"):
            reasons.append("gpu_sw_thermal_throttle_active")
    ram_free = sample.get("ram_free_gb")
    if ram_free is not None and ram_free < min_free_ram_gb:
        reasons.append(f"ram_free {ram_free:.2f}GB < {min_free_ram_gb:.2f}GB")
    if require_ac and sample.get("ac_online") is False:
        reasons.append(f"on_battery ({sample.get('battery_pct')}%)")
    return (len(reasons) == 0), reasons


def _format_sample(sample: dict, ok: bool, reasons: list[str]) -> str:
    status = "OK" if ok else f"ALERT({'; '.join(reasons)})"
    gpu = sample.get("gpu")
    if gpu is None:
        gpu_str = "GPU=none"
    else:
        t = gpu["temp_c"]
        u = gpu["util_pct"]
        mu = gpu["vram_used_mib"]
        mt = gpu["vram_total_mib"]
        pw = gpu["power_w"]
        ck = gpu["clock_mhz"]
        gpu_str = (
            f"GPU={t:.1f}C {u:.0f}% {mu:.0f}/{mt:.0f}MiB "
            f"{pw:.1f}W {ck:.0f}MHz th={int(gpu['hw_thermal_throttle'] or gpu['sw_thermal_throttle'])}"
        )
    rf, rt = sample.get("ram_free_gb"), sample.get("ram_total_gb")
    ram_str = f"RAM={rf:.2f}/{rt:.2f}GB" if (rf is not None and rt is not None) else "RAM=n/a"
    ac = sample.get("ac_online")
    bp = sample.get("battery_pct")
    ac_str = "AC=n/a" if ac is None else (f"AC={'ON' if ac else 'BAT'}({bp}%)" if bp is not None else f"AC={'ON' if ac else 'BAT'}")
    return f"[{sample['ts_utc']}] {status} | {gpu_str} | {ram_str} | {ac_str}"


def wait_until_healthy(
    max_temp: float = 82.0,
    cool_temp: float = 75.0,
    min_free_ram_gb: float = 1.5,
    require_ac: bool = False,
    poll_sec: float = 10.0,
    max_wait_sec: float = 300.0,
) -> dict:
    """Block until GPU temperature, RAM, and optional AC status return to safe bounds."""
    deadline = time.time() + max_wait_sec
    in_cooldown = False
    while True:
        sample = sample_health()
        thresh = cool_temp if in_cooldown else max_temp
        ok, reasons = evaluate_health(sample, max_temp=thresh, min_free_ram_gb=min_free_ram_gb, require_ac=require_ac)
        if ok:
            return sample
        in_cooldown = True
        print(f"[watchdog] waiting: {_format_sample(sample, ok, reasons)}", flush=True)
        if time.time() >= deadline:
            raise RuntimeError(f"Watchdog timeout after {max_wait_sec:.0f}s: {reasons}")
        time.sleep(poll_sec)


def _sync_pause_file(pause_path: Path | None, paused: bool, reason_text: str) -> None:
    if pause_path is None:
        return
    if paused:
        pause_path.write_text(reason_text + "\n", encoding="utf-8")
    elif pause_path.exists():
        pause_path.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="Monitor GPU temperature, throttling, RAM, and AC power.")
    ap.add_argument("--once", action="store_true", help="Sample once and exit (0=healthy, 2=alert).")
    ap.add_argument("--json", action="store_true", help="Emit JSON lines instead of human text.")
    ap.add_argument("--interval", type=float, default=15.0, help="Polling interval in seconds.")
    ap.add_argument("--max-temp", type=float, default=82.0, help="Alert GPU temperature threshold (C).")
    ap.add_argument("--min-free-ram-gb", type=float, default=1.5, help="Alert minimum free RAM (GB).")
    ap.add_argument("--require-ac", action="store_true", help="Alert when running on battery.")
    ap.add_argument("--log", type=str, default="", help="Optional JSONL telemetry output path.")
    ap.add_argument("--pause-file", type=str, default="", help="Flag file created on alert and removed on recovery.")
    ap.add_argument("--max-samples", type=int, default=0, help="Stop after N samples (0=run until Ctrl+C).")
    args = ap.parse_args()

    pause_path = Path(args.pause_file) if args.pause_file else None
    log_path = Path(args.log) if args.log else None
    cool_temp = args.max_temp - 5.0
    in_alert = pause_path.exists() if pause_path is not None else False
    samples = 0

    try:
        while True:
            sample = sample_health()
            temp_limit = cool_temp if in_alert and not args.once else args.max_temp
            ok, reasons = evaluate_health(
                sample,
                max_temp=temp_limit,
                min_free_ram_gb=args.min_free_ram_gb,
                require_ac=args.require_ac,
            )
            in_alert = not ok
            rec = {**sample, "ok": ok, "reasons": reasons}
            msg = json.dumps(rec) if args.json else _format_sample(sample, ok, reasons)
            print(msg, flush=True)
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            _sync_pause_file(pause_path, not ok, msg)

            samples += 1
            if args.once:
                return 0 if ok else 2
            if args.max_samples > 0 and samples >= args.max_samples:
                return 0
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
