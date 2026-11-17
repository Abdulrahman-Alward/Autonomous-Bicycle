# BNO055 I2C A/B bench test (Raspberry Pi 4)

**Purpose.** Find out whether the corrupted readings and the slow logging come from the Pi's default I2C controller.
The same logger, wiring and sensor are used with two I2C setups:

- **Test A:** the default controller (`i2c_arm`, `/dev/i2c-1`) at 100 kHz.
- **Test B:** the Pi 4's `i2c3` controller on the same pins (GPIO2/GPIO3) at 100 kHz.

This is a bench test only. There is no bicycle, no motor and no controller code involved. The logger
(`bno055_diag_logger.py`) only reads the sensor.

**Why these two.** The BNO055 datasheet says its I2C interface uses clock stretching. Adafruit describes clock
stretching problems on the Pi's hardware I2C, and lowering the bus to 10 kHz did not remove the errors in the repeat
recording. In the Raspberry Pi Linux issue #4884, Raspberry Pi engineers say that the BCM2711's newer I2C
controllers (i2c3-6) include fixes that the older ones do not. That is a statement in an issue thread, not a
datasheet, so this test checks it on our setup.

## What the official overlay README says (raspberrypi/firmware, boot/overlays/README)

- `i2c3`: "Enable the i2c3 bus. BCM2711 only." Load with `dtoverlay=i2c3,<param>`. Parameter `pins_2_3`: "Use
  GPIOs 2 and 3"; `pins_4_5` is the default; `baudrate` default "100000".
- `i2c_arm`: "Set to "on" to enable the ARM's i2c interface (default "off")"; `i2c_arm_baudrate` default "100000".
- The README does not say which `/dev/i2c-N` number the i2c3 controller gets. Find it on the Pi (step B3). Don't
  assume it.
- The README does not say whether `i2c_arm` and `i2c3,pins_2_3` can both be on. Test B turns `i2c_arm` off as a
  precaution, so only one controller uses GPIO2/GPIO3.

On current Raspberry Pi OS the file is `/boot/firmware/config.txt` (older releases: `/boot/config.txt`). Changes
take effect after a reboot.

## 0. Before the tests (once)

```
sudo apt install -y i2c-tools                     # i2cdetect / i2cget (often already installed)
pip3 install adafruit-extended-bus                 # in the same Python environment as Blinka
sudo cp /boot/firmware/config.txt /boot/firmware/config.txt.before_ab     # backup for the rollback
grep -n -i i2c /boot/firmware/config.txt           # save this output
```

Copy `bno055_diag_logger.py` to the Pi (for example into `~/bno055-test`). Keep the wiring and the board's position
the same for both tests. Don't run `raspi-config` between the tests, because it can change the I2C lines.

## Test A: default controller at 100 kHz

A1. In `/boot/firmware/config.txt`:
```
dtparam=i2c_arm=on
dtparam=i2c_arm_baudrate=100000        # replaces the 10000 line from the repeat test (100000 is also the default)
```
Make sure there is no `dtoverlay=i2c3` line. Then `sudo reboot`.

A2. Check the bus and the sensor:
```
i2cdetect -l                           # save the list of adapters
i2cget -y 1 0x28 0x00                  # BNO055 chip ID: expect 0xa0 (try 2-3 times)
```

A3. Smoke test (20 s, board still):
```
python3 bno055_diag_logger.py --bus 1 --label A --smoke
```
It should report about 100 Hz and 0 I2C errors. If the startup check fails, stop and send the output.

A4. Full test (10 min still, then 2 min slow tilting):
```
python3 bno055_diag_logger.py --bus 1 --label A
```
During "stationary", don't touch the board or the table. During "slow_tilt", tilt left and right slowly, a few
seconds per tilt, within about 15 degrees.

## Test B: i2c3 controller on GPIO2/GPIO3 at 100 kHz

B1. In `/boot/firmware/config.txt`:
```
dtparam=i2c_arm=off                    # precaution: only one controller on GPIO2/GPIO3
#dtparam=i2c_arm_baudrate=100000       # not used while i2c_arm is off
dtoverlay=i2c3,pins_2_3,baudrate=100000
```
Then `sudo reboot`.

B2. List the adapters and compare with Test A:
```
i2cdetect -l
for d in /sys/bus/i2c/devices/i2c-*; do echo "$d  $(cat $d/name)  $(readlink -f $d/of_node)"; done
```

B3. The new adapter is the i2c3 bus. Use its number N, and **check** it:
```
i2cget -y N 0x28 0x00                  # expect 0xa0
```
If no new adapter appears, or the chip ID is wrong, stop, roll back (below) and send the outputs. Your OS may not
support the overlay this way.

B4. Smoke test, then the full test, exactly as in A:
```
python3 bno055_diag_logger.py --bus N --label B --smoke
python3 bno055_diag_logger.py --bus N --label B
```

## Rollback (after Test B, or if anything goes wrong)

```
sudo cp /boot/firmware/config.txt.before_ab /boot/firmware/config.txt
sudo reboot
i2cdetect -l                            # the original adapter list should be back
```

If the Pi does not boot normally, put the SD card in a computer, open the boot partition, and remove the lines you
added in `config.txt` (or copy `config.txt.before_ab` over it).

## What to send back

- The CSV and `.csv.meta.json` from each smoke test and full test (A and B).
- The terminal summaries printed by the logger.
- The outputs of `grep -n -i i2c /boot/firmware/config.txt`, `i2cdetect -l` and the `/sys/bus/i2c/devices` loop for
  both setups.
- A close photo of the wiring (both ends), and what the extra orange wire is connected to.

## Proposed targets (each full test, per phase)

These are targets for this bench comparison, not a guarantee of reliability. None of them approves the sensor for
control.

| Measure | Target |
|---|---|
| Sample rate | at least 99 Hz |
| Interval between samples | p99 at most 12 ms, maximum at most 20 ms (the controller's stale limit) |
| Late starts (more than 2 ms after the schedule) | at most 1% of samples; no skipped slots |
| Read time (12-byte read) | p99 at most 8 ms |
| I2C errors (`acq_ok = 0`) | 0 |
| Suspect readings (logger flags, then the offline check `hwprep.py imu-bench`) | 0 |
| Identical consecutive reads while moving | reported. A few are expected, because the logger is not synchronised with the sensor's 100 Hz output; long runs of identical data mean the data is not updating |

Zero suspect readings in about 72,000 samples (12 minutes at 100 Hz) does not prove there are none. It means that
the rate is probably below about 0.004% per sample (3 / 72,000).

## How to read the results

| Result | What it suggests |
|---|---|
| A has bit-7/bit-15 errors, B has none | supports the clock-stretching / default-controller explanation; use i2c3 |
| Both clean at 100 kHz | the earlier errors were tied to the 10 kHz setup or the old logger; the controller explanation is weakened |
| Both have errors at a similar rate | weakens the controller explanation; next try software I2C or UART, and check the wiring |
| B worse than A | check the B setup (bus number, overlay, wiring) before drawing conclusions |
| Long reads (about 20-45 ms) in A but not in B | points to how the controller handles clock stretching |

The logger's own flags are only indicators. I will run the full offline check (`hwprep.py imu-bench`) and the
causal replay (`hwprep.py bno055-replay`) on the files.
