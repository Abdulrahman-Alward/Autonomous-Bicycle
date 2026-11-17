# BNO055 Test A: default I2C controller at 100 kHz

**What this is.** One bench test of the BNO055 on the Raspberry Pi 4, using the Pi's default I2C controller
(`/dev/i2c-1`) at 100 kHz, with the new logger `bno055_diag_logger.py`. It takes about 20 minutes. The sensor stays
on the breadboard. No bicycle, no motor and no controller code are involved; the logger only reads the sensor.

The logger reads the 12 data bytes in one transaction at a fixed 100 Hz schedule, reads the calibration status
about once per second, and saves the start and end time of every read with all 12 raw bytes.

## Before you start

- Use the same Python environment you used for `record_bno055_bench.py`. It already has `adafruit-blinka`,
  `adafruit-circuitpython-bno055` and `adafruit-circuitpython-busdevice`. No new Python package is needed for this
  test. If you use a virtual environment, activate it first (for example `source ~/env/bin/activate`; use your own
  folder name).
- The I2C tools are needed for the checks below: `sudo apt install -y i2c-tools` (often already installed).
- Copy `bno055_diag_logger.py` into the same folder as your logger, for example `~/bno055-test`.
- Don't run your old logger or anything else that uses the sensor at the same time.
- Keep the wiring and the board as they are now.

## 1. Find your config file

```
ls -l /boot/firmware/config.txt /boot/config.txt
```

On current Raspberry Pi OS (Bookworm) the real file is `/boot/firmware/config.txt`. There `/boot/config.txt` is only
a short note pointing to it, or it does not exist. On older releases the real file is `/boot/config.txt`. Set the
one you use:

```
CFG=/boot/firmware/config.txt          # or: CFG=/boot/config.txt on an older release
```

## 2. Back up and look at the current I2C settings

```
sudo cp "$CFG" "$CFG.before_testA"
grep -n -i -e i2c -e '^\[' "$CFG" | tee testA_config_before.txt
ls /dev/i2c-*
i2cdetect -l | tee testA_adapters_before.txt
```

Optional: the bus speed the system is actually using. If the file does not exist, skip this:
```
od -An -tu4 --endian=big /sys/bus/i2c/devices/i2c-1/of_node/clock-frequency
```

## 3. Set the default controller to 100 kHz (only if needed)

Test A needs these settings in the config file:
```
dtparam=i2c_arm=on
dtparam=i2c_arm_baudrate=100000
```

- If you still have `dtparam=i2c_arm_baudrate=10000` from the repeat test, change it to `100000`. 100 kHz is also the
  default when there is no baudrate line.
- Keep only one `i2c_arm_baudrate` line. Edit the existing line rather than adding a second one.
- A line under a section such as `[cm4]` or `[pi5]` does not apply to a Pi 4. Your I2C lines should be above the
  first `[...]` line or under `[all]`.
- Test A must not use any `dtoverlay=i2c3...` or `dtoverlay=i2c-gpio...` line. If you have one, comment it out with
  `#` for this test.

```
sudo nano "$CFG"        # make the changes, save with Ctrl+O, exit with Ctrl+X
sudo reboot
```

If nothing needed changing, you don't need to reboot.

## 4. Check the bus and the sensor

```
CFG=/boot/firmware/config.txt          # set it again after the reboot (or /boot/config.txt)
grep -n -i -e i2c -e '^\[' "$CFG" | tee testA_config_used.txt
i2cdetect -l | tee testA_adapters_used.txt
i2cget -y 1 0x28 0x00                  # BNO055 chip ID: expect 0xa0
i2cget -y 1 0x28 0x00
i2cget -y 1 0x28 0x00
```

All three reads should print `0xa0`. (If you get "Permission denied", run the I2C commands with `sudo`.) If any of them fails or prints something else, note it, but you can still run
the smoke test. If none of them works, stop and send me the outputs.

## 5. Startup check only (a few seconds)

The first run on your Pi stopped at the startup check (`page_id 0x80`, `opr_mode 0x00`). The logger now reads the
startup registers 5 times per attempt with timestamps, so we can see whether that was a one-off bad read or a
setting that really did not take effect.

```
python3 -u bno055_diag_logger.py --bus 1 --label A --startup-only 2>&1 | tee testA_startup_terminal.txt
```

It saves `bno055_diag_A_startup_<date>_<time>.json` and prints one of these:

- `verified: every startup read was as expected`: go on to step 6.
- `verified after a retry (see warnings)`: some reads were wrong, or the IMUPLUS mode had to be set again once. The
  warnings say which. Go on to step 6, but send me this output too.
- `NOT verified: ...`: nothing will be recorded. Run it two more times, then stop and send me the outputs and the
  `.json` files.

If the Adafruit driver fails while opening the sensor (for example "bad chip id"), the logger tries again up to 3
times and prints a WARNING for each failed try. The logger never changes or hides a wrong reading. The only thing it may do is set page 0 and IMUPLUS mode once,
and only if they read wrong in every read; it says so when it does.

## 6. Smoke test (20 seconds, board still)

```
cd ~/bno055-test
python3 -u bno055_diag_logger.py --bus 1 --label A --smoke 2>&1 | tee testA_smoke_terminal.txt
```

Press Enter when asked, and don't touch the board for 20 seconds.

- It runs the same startup check first (see step 5). If it is not verified, nothing is recorded; it saves the
  startup `.json` report instead. Stop and send me the output.
- At the end it prints a short summary: sample rate, intervals, read time, I2C errors and suspect readings, each with
  "ok" or "NOT met". Targets that are not met are fine at this stage. Just send the result.
- It saves `bno055_diag_A_smoke_<date>_<time>.csv` and the same name with `.csv.meta.json`.

Continue to step 7 if the startup check passed and both files were saved.

## 7. Full recording (10 minutes still, then 2 minutes slow tilting)

```
python3 -u bno055_diag_logger.py --bus 1 --label A 2>&1 | tee testA_full_terminal.txt
```

- **stationary (10 min):** press Enter, then leave the board flat and completely still. Don't touch the table.
- **slow_tilt (2 min):** press Enter, then tilt left and right slowly (a few seconds per tilt, within about 15
  degrees) and return to flat.

It saves `bno055_diag_A_<date>_<time>.csv` and `.csv.meta.json`. If you have to stop early, press Ctrl+C; the data so
far and the metadata are still saved.

## 8. Restore the original settings (optional)

You can keep 100 kHz; the other tools don't need 10 kHz. To go back to exactly what you had before:

```
sudo cp "$CFG.before_testA" "$CFG"
sudo reboot
```

If the Pi ever doesn't boot normally after a config change, put the SD card in a computer, open the boot partition
and copy `config.txt.before_testA` over `config.txt`.

## 9. What to send me

From the `~/bno055-test` folder:

1. Every `bno055_diag_A_startup_*.json` and `testA_startup_terminal.txt`
2. `bno055_diag_A_smoke_*.csv` and `bno055_diag_A_smoke_*.csv.meta.json`
3. `bno055_diag_A_*.csv` and `bno055_diag_A_*.csv.meta.json` (the full recording)
4. `testA_smoke_terminal.txt` and `testA_full_terminal.txt`
5. `testA_config_before.txt`, `testA_config_used.txt`, `testA_adapters_before.txt`, `testA_adapters_used.txt`
6. The output of the three `i2cget` commands (and the `od` command, if it worked)
7. A close photo of the wiring at both ends, and what the extra orange wire is connected to

## Proposed targets (for comparing results later)

These are proposals for this bench test only. They don't prove the sensor is reliable and don't approve it for any
control use.

| Measure | Target |
|---|---|
| Sample rate | at least 99 Hz |
| Interval between samples | p99 at most 12 ms, maximum at most 20 ms |
| Late starts (more than 2 ms after the schedule) | at most 1%, no skipped slots |
| Read time | p99 at most 8 ms |
| I2C errors | 0 |
| Suspect readings | 0 (I'll confirm with the offline check) |
