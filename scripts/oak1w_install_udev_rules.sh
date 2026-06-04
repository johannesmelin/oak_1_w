#!/usr/bin/env bash
set -euo pipefail

rule_file="/etc/udev/rules.d/80-oak-1-w-depthai.rules"

sudo tee "$rule_file" >/dev/null <<'RULE'
SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666", GROUP="plugdev"
RULE

sudo udevadm control --reload-rules
sudo udevadm trigger

echo "Installed $rule_file"
echo "Unplug and reconnect the OAK-1 W, then run scripts/oak1w_connect_check.py again."
