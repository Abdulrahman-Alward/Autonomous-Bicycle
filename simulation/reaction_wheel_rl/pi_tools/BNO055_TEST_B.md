# BNO055 Test B: the Pi 4's i2c3 controller on the same pins

**What this is.** In Test A (default controller, `/dev/i2c-1`, 100 kHz) the startup check failed. Bit 7 came back
set in most reads of PAGE_ID and OPR_MODE (for example `0x80` instead of `0x00`, `0x88` instead of `0x08`). Test B
repeats the same check with a different I2C controller inside the Pi 4 (`i2c3`), on the **same pins (GPIO2/GPIO3,
physical pins 3 and 5)**, at the same 100 kHz. Keep the same sensor, wiring and breadboard; nothing is rewired.

The sensor stays on the bench. No bicycle, no motor and no controller code are involved. The logger only reads the
sensor.

**Why i2c3.** The BNO055 uses I2C clock stretching (Bosch datasheet). Raspberry Pi engineers say in the Linux issue
raspberrypi/linux#4884 that the BCM2711's newer I2C controllers (i2c3 to i2c6) have fixes that the older ones do
not. This test checks whether that changes anything on your setup.

## What the official Raspberry Pi files say

- Overlay README (raspberrypi/firmware, `boot/overlays/README`), entry `i2c3`: "Enable the i2c3 bus. BCM2711 only."
  Use `dtoverlay=i2c3,<param>`. `pins_2_3` means "Use GPIOs 2 and 3", and the `baudrate` default is "100000".
- Overlay source (raspberrypi/linux `rpi-6.18.y`, `i2c3-overlay.dts`): it turns on `i2c3` with
  `clock-frequency = <100000>`, and `pins_2_3` selects `brcm,pins = <2 3>`.
- Device tree (`bcm2711.dtsi`): i2c3 is the controller `i2c@7e205600`, and uses GPIO2/3 in alt5. Your current bus
  `/dev/i2c-1` is `i2c@7e804000` (as in your Test A report).
- No official file says which `/dev/i2c-N` number i2c3 gets, so **step 4 finds it**. Don't assume it is 3.
- GPIO2/3 can only be used by one controller at a time, so this test turns `i2c_arm` (i2c1) off while i2c3 is on.
- The config file on your OS is `/boot/firmware/config.txt` (Raspberry Pi docs; your Test A report shows the same).

## 0. Prerequisites (once)

```
cd ~/bno055-test                       # the folder with the logger
source ~/env/bin/activate              # your Python environment (use your own folder name)
pip install adafruit-extended-bus      # needed for any bus other than 1 (not installed in Test A)
ls -l /boot/firmware/overlays/i2c3.dtbo
```

- Use the **new** `bno055_diag_logger.py` sent with this file (it replaces the Test A copy).
- If `i2c3.dtbo` does not exist, **stop** and send me the output: the overlay isn't available on your system.
- Don't run `raspi-config` during this test, because it can change the I2C lines.

## 1. Back up and record the current settings

```
CFG=/boot/firmware/config.txt
sudo cp "$CFG" "$CFG.before_testB"
grep -n -i -e i2c -e '^\[' "$CFG" | tee testB_config_before.txt
i2cdetect -l | tee testB_adapters_before.txt
```

## 2. Change the config (reversible)

```
sudo nano "$CFG"
```

In the `[all]` part, where your I2C lines are now, make it look like this:

```
#dtparam=i2c_arm=on
#dtparam=i2c_arm_baudrate=100000
dtoverlay=i2c3,pins_2_3,baudrate=100000
```

That means:
- put `#` in front of the two existing `dtparam=i2c_arm...` lines (don't delete them);
- add the `dtoverlay=i2c3...` line once;
- don't add any other I2C line.

Save with Ctrl+O and exit with Ctrl+X.

## 3. Reboot

```
sudo reboot
```

## 4. Find the active bus (don't assume the number)

```
cd ~/bno055-test && source ~/env/bin/activate
CFG=/boot/firmware/config.txt
grep -n -i -e i2c -e '^\[' "$CFG" | tee testB_config_used.txt
i2cdetect -l | tee testB_adapters_used.txt
for d in /sys/bus/i2c/devices/i2c-*; do echo "$d  $(cat $d/name)  $(readlink -f $d/of_node)"; done | tee testB_buses.txt
N=$(for d in /sys/bus/i2c/devices/i2c-*; do echo "${d##*-} $(readlink -f $d/of_node)"; done | grep "i2c@7e205600$" | cut -d" " -f1)
echo "i2c3 is bus: $N" | tee -a testB_buses.txt
```

- `N` must be one number, the bus whose `of_node` ends in `i2c@7e205600`.
- If `N` is empty, i2c3 did not start: **stop**, do the rollback (step 9) and send me the outputs.
- The old `i2c@7e804000` (i2c-1) line should be gone. If it is still listed, `i2c_arm` is still on: check the
  config and reboot again.
- Optional, if the command exists: `pinctrl get 2-3 | tee testB_pins.txt` shows which function GPIO2/3 use.

## 5. Check that the sensor answers on bus N

```
i2cget -y $N 0x28 0x00        # chip ID: expect 0xa0 (run it 3 times)
i2cget -y $N 0x28 0x00
i2cget -y $N 0x28 0x00
for k in 1 2 3 4 5; do i2cget -y $N 0x28 0x07; done | tee testB_page_reads.txt   # PAGE_ID: expect 0x00
```

The chip ID `0xa0` already has bit 7 set, so it can't show the bit-7 problem. PAGE_ID can: in Test A it mostly read
`0x80`. Write down what you get either way. If the chip ID never answers, stop and roll back.

## 6. Startup check only

```
python3 -u bno055_diag_logger.py --bus $N --label B --startup-only 2>&1 | tee testB_startup_terminal.txt
```

It saves `bno055_diag_B_startup_<date>_<time>.json`.

- `verified: ...` or `verified after a retry (see warnings)`: go to step 7.
- `NOT verified: ...`: nothing is recorded. Run it 2 more times (also with `tee -a` into the same file), then go to
  step 9 and send me everything. That is still a useful result.

The logger never changes or hides a wrong reading. It may set page 0 and IMUPLUS mode once, and only if they read
wrong in every read; it prints it when it does.

## 7. Smoke test (20 s, board still), only if step 6 was verified

```
python3 -u bno055_diag_logger.py --bus $N --label B --smoke 2>&1 | tee testB_smoke_terminal.txt
```

It saves `bno055_diag_B_smoke_<date>_<time>.csv` and `.csv.meta.json`. Continue only if both files were saved.

## 8. Full recording, only if the smoke test worked

```
python3 -u bno055_diag_logger.py --bus $N --label B 2>&1 | tee testB_full_terminal.txt
```

- **stationary (10 min):** press Enter, then don't touch the board or the table.
- **slow_tilt (2 min):** press Enter, then tilt slowly left and right (a few seconds per tilt, within about 15
  degrees) and return to flat.

Ctrl+C stops early and still saves the data and metadata.

## 9. Rollback (always, at the end)

```
CFG=/boot/firmware/config.txt
sudo cp "$CFG.before_testB" "$CFG"
sudo reboot
```

After the reboot, check that you're back to the Test A setup:

```
i2cdetect -l                        # i2c-1 (i2c@7e804000) is back
i2cget -y 1 0x28 0x00               # expect 0xa0
```

If the Pi doesn't boot normally, put the SD card in a computer, open the boot partition, and copy
`config.txt.before_testB` over `config.txt`.

## 10. What to send me

1. Every `bno055_diag_B_startup_*.json`, and `bno055_diag_B_smoke_*` / `bno055_diag_B_*` `.csv` + `.csv.meta.json`
   if they exist
2. The terminal logs: `testB_startup_terminal.txt`, `testB_smoke_terminal.txt`, `testB_full_terminal.txt` (the ones
   you have)
3. `testB_config_before.txt`, `testB_config_used.txt`, `testB_adapters_before.txt`, `testB_adapters_used.txt`,
   `testB_buses.txt`, `testB_page_reads.txt` (and `testB_pins.txt` if you made it)
4. The three chip-ID `i2cget` outputs
5. The output of `ls -l /boot/firmware/overlays/i2c3.dtbo` and `pip show adafruit-extended-bus`
6. Anything that went wrong, with the exact message
