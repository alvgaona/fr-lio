"""Livox scan-pattern CSV -> little-endian Float32 pairs (azimuth deg, zenith deg).

Source (MIT): https://github.com/Livox-SDK/livox_laser_simulation/blob/main/scan_mode/mid360.csv
Usage: python convert_pattern.py mid360.csv ../mid360.bin
"""
import array
import csv
import sys

src, dst = sys.argv[1], sys.argv[2]
out = array.array("f")
with open(src, newline="") as f:
    rows = csv.reader(f)
    assert next(rows) == ["Time/s", "Azimuth/deg", "Zenith/deg"]
    for i, (idx, az, ze) in enumerate(rows, 1):
        assert int(idx) == i  # first column is a sample index, not seconds
        out.append(float(az))
        out.append(float(ze))

n = len(out) // 2
elev = [90 - z for z in out[1::2]]
assert n == 800_000, n  # 4 s at 200,000 points/s
assert all(0 <= a <= 360 for a in out[0::2])
# spec sheet: vertical FOV -7 deg .. 52 deg
assert -7.5 < min(elev) < -6.5 and 51.5 < max(elev) < 52.5, (min(elev), max(elev))
if sys.byteorder != "little":
    out.byteswap()
with open(dst, "wb") as f:
    out.tofile(f)
print(f"{n} points, elevation {min(elev):.2f}..{max(elev):.2f} deg -> {dst}")
