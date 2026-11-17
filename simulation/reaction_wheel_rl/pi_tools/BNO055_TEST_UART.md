# BNO055 UART test: startup check and 20 s smoke test at 100 Hz

**Use your working UART setup exactly as it is.** This is the setup you used for `uart_stationary_60s.py` and
`uart_tilt_30s.py` on 16 Nov (`/dev/serial0`, 115200). Don't change any wire, `config.txt`, `cmdline.txt` or
`raspi-config` setting for this test. The script doesn't change any setting or system file on the Pi either; it
only writes its result files into the folder you run it in.

**What this is.** Your UART recordings had no bit-7 errors, so UART works. They ran at only 10 to 13 Hz, for two
reasons in the code (checked in your scripts and in the Adafruit driver, version 5.4.22):

1. `time.sleep(0.05)` after every sample: about 50 ms of the 52.5 ms (flat) and 57.7 ms (tilt) between samples.
2. The Adafruit UART driver: every `sensor.euler` or `sensor.gyro` sends two requests (it reads the operating mode
   first), and when a reply doesn't arrive complete it waits 0.1 s and asks again (up to 3 times) without telling
   you. That is why some gaps are exactly 100 ms or 200 ms longer: about 1 in 10 requests needed a repeat, in both
   files. Your CSV still says `ok` for those samples.

`bno055_uart_diag.py` doesn't use the Adafruit driver. It reads gyro and Euler angles together in **one** request
per sample, on a fixed 10 ms schedule (100 Hz), with no sleep added and no hidden repeat. Every failed reply is
written to the CSV with the bytes received. This test shows how often replies fail and whether 100 Hz is possible
on your setup. It doesn't decide anything about the bicycle.

The sensor stays on the bench. No bicycle, no motor and no controller code are involved. The script only reads the
sensor and sets its mode (page 0, then IMUPLUS). The mode isn't saved in the sensor: it is gone after power-off.

## 1. Files

Copy **both** files into the folder where `uart_tilt_30s.py` is:

- `bno055_uart_diag.py`
- `bno055_diag_logger.py` (the UART script uses it, so it must be in the same folder)

Then:

```
cd ~/bno055-test                        # the folder with uart_tilt_30s.py (use your own folder name)
source ~/env/bin/activate               # the same Python environment you used for uart_tilt_30s.py
groups | tee testU_groups.txt
```

- Don't run any other program that uses the sensor or `/dev/serial0` at the same time (close your own scripts).
- Run the commands below the same way you ran `uart_tilt_30s.py`. If you used `sudo` for it, use it here too, with
  the Python of your environment, for example `sudo ~/env/bin/python3 -u bno055_uart_diag.py ...`, and tell me.

## 2. Startup check only

```
python3 -u bno055_uart_diag.py --label U --startup-only 2>&1 | tee testU_startup_terminal.txt
```

It saves `bno055_uart_U_startup_<date>_<time>.json` and prints three blocks:

- `setup:` the page before setup, the chip ID (`0xa0`) and the writes (`PAGE_ID 0x00, OPR_MODE 0x00, OPR_MODE 0x08`);
- `startup check:` 5 reads of chip ID, PAGE_ID, OPR_MODE and UNIT_SEL, up to 3 attempts (as in Test A and Test B);
- `status check:` SYS_STATUS must be 5 (fusion running) and SYS_ERR 0.

What to do next:

- `startup check: verified: every startup read was as expected` (or `startup check: verified after a retry`) and
  `status check: ok`: go to step 3.
- `startup could not be verified; nothing recorded`: run it 2 more times with `tee -a testU_startup_terminal.txt`,
  then stop and send me everything (step 5). That is still a useful result.
- `could not open the sensor`: send me the output and the `.json` file. If it says `Permission denied`, see the
  `sudo` note in step 1.
- `this script needs the pyserial package`: you are not in the environment you used for your scripts. Activate it
  and try again.

## 3. Smoke test (20 s, board flat and still)

Only if step 2 was verified:

```
python3 -u bno055_uart_diag.py --label U --smoke 2>&1 | tee testU_smoke_terminal.txt
```

It runs the startup check again, then asks you to press Enter. Press Enter and don't touch the board or the table
for 20 s. It saves `bno055_uart_U_smoke_<date>_<time>.csv` and `.csv.meta.json` and prints a summary: the rate in
Hz, the time between samples, the read time, `UART read errors` and, if there were any, the error types.

If the startup check fails this time, it prints `startup could not be verified; nothing recorded` and saves a
`bno055_uart_U_startup_*.json` instead. Stop there and send me everything.

Ctrl+C stops early and still saves the data and metadata (the end of the terminal log may be missing then).

**Don't run the full recording (without `--smoke`) yet.** I will check the smoke result first.

## 4. After the test

Nothing on the Pi needs to be restored: no setting or system file was changed. Your own scripts still work as
before (the Adafruit driver sets the sensor up again when they start).

## 5. What to send me

1. `bno055_uart_U_startup_*.json` (every one you have)
2. `bno055_uart_U_smoke_*.csv` and `bno055_uart_U_smoke_*.csv.meta.json`, if they exist
3. `testU_startup_terminal.txt`, `testU_smoke_terminal.txt` and `testU_groups.txt`
4. A short note on your UART wiring, so I can document it: which Pi pin goes to which BNO055 pin, and what
   **PS1** is connected to. One clear photo of the board and one of the Pi header help.
5. What you changed on the Pi to make UART work (for example `raspi-config` serial settings, lines added to
   `config.txt`), and whether you ran your scripts with `sudo`
6. Anything that went wrong, with the exact message
