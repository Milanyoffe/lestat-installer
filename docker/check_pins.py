"""Fail the image build if a package that ComfyUI pins exactly (name==version) is not installed at
that version. torch and friends are left to the image's own constraints file.

    python3.12 check_pins.py /opt/comfyui-baked/requirements.txt
"""
import importlib.metadata as md
import re
import sys

PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)$")
SKIP = {"torch", "torchvision", "torchaudio"}

bad = []
for line in open(sys.argv[1], encoding="utf-8"):
    m = PIN.match(line.strip())
    if not m or m.group(1).lower() in SKIP:
        continue
    try:
        have = md.version(m.group(1))
    except md.PackageNotFoundError:
        have = None
    print(f"  {m.group(1)}=={m.group(2)}: {'ok' if have == m.group(2) else f'have {have}'}")
    if have != m.group(2):
        bad.append(m.group(1))
if bad:
    sys.exit("pinned packages not installed: " + ", ".join(bad))
