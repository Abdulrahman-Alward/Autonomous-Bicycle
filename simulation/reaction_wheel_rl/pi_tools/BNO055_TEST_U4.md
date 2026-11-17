# BNO055 Test U4: 10 min still and 2 min slow tilt over UART, with the recorded retry

**Keep everything exactly as in Test U3.** Same wiring, same `/dev/serial0`, same `config.txt`, `cmdline.txt` and
`raspi-config` settings. Don't change any of them. The script doesn't change any setting or system file on the
Pi; it only writes its result files into the folder you run it in. So there is nothing to roll back.

The sensor stays on the bench. No bicycle, no motor and no controller code are involved. This test doesn't approve
the sensor or the script for any use on the bicycle.

**What Test U3 showed.** Thank you, both runs worked.

- Without the retry (U3): 1943 of 2000 reads gave data. 57 got `0xEE 0x07` (busy), in groups of up to 5 samples
  about every 1.4 s, so the longest gap between two good samples was 60 ms.
- With the retry (U3R): 2000 of 2000 reads gave data. All 54 busy replies were answered on the second request,
  which took about 5.3 ms in total (8.4 ms at most), still inside the 10 ms slot. The longest gap was 18.5 ms.
- The Linux counters matched the bytes sent and received exactly, with 0 overruns: the Pi lost nothing.
- About once every 1.4 s two samples in a row were identical. Part of that is normal when the board is still; the
  rest is because the sensor's own output is slightly slower than 100 Hz (Bosch allows 1%). On a still board the two
  can't be told apart, so this test adds 2 minutes of slow movement.

**What changed in the script.** Opening the sensor failed 3 times in U3 and U3R (it recovered by itself), always
because of a busy reply while setting it up. Setup now asks again too, at most twice, and prints a `WARNING` line
when it does, as the startup check already does. Everything is still checked; a wrong value still stops the test.

## 1. Files

Replace `bno055_uart_diag.py` in your test folder with the **new** one sent with this file. Keep
`bno055_diag_logger.py` (it hasn't changed). Both must be in the same folder.

```
cd ~/bno055-test                        # the folder you used for Test U3
source ~/env/bin/activate               # the same Python environment as before
df -h .                                 # needs at least 50 MB free
```

- Close any other program that uses the sensor or `/dev/serial0`.
- Run the command the same way as before (with `sudo` only if you used it then).
- Put the board where it can stay still for 10 minutes: no fan, no typing on the same table, nobody leaning on it.
- Before the tilt part, make sure the wires have some slack so that tilting doesn't pull on them.

## 2. Run (about 13 minutes)

```
python3 -u bno055_uart_diag.py --label U4 --retry-overrun 2>&1 | tee testU4_full_terminal.txt
```

It runs the startup check, then two parts. Each part waits for you to press Enter:

1. **stationary (600 s):** press Enter, then don't touch the board or the table for 10 minutes.
2. **slow_tilt (120 s):** press Enter, then hold the board (or the breadboard it is on) and tilt it slowly left
   and right, a few seconds per tilt, no more than about 15 degrees each way. Keep moving for the whole 2 minutes,
   then put it back flat at the end. Tilt the whole board; don't hold it by the wires.

After each part it prints a summary, as in Test U3.

- `WARNING: ... 0xEE 0x07 ...` lines in the setup and startup part are expected. Keep them in the log.
- If it prints `startup could not be verified; nothing recorded` or `could not open the sensor`, stop. Don't change
  anything; send me the output and the `.json` file.
- If a wire comes loose or something looks wrong, press Ctrl+C. The data so far is saved (the end of the terminal
  log may be missing). **Don't reconnect any wire while the Pi is on.**

## 3. What to send me

The CSV is about 10 MB, so please put everything in one zip file:

```
python3 -m zipfile -c testU4_results.zip bno055_uart_U4_*.csv bno055_uart_U4_*.csv.meta.json testU4_full_terminal.txt
python3 -m zipfile -l testU4_results.zip
```

1. `testU4_results.zip`, containing `bno055_uart_U4_<date>_<time>.csv`, `.csv.meta.json` and
   `testU4_full_terminal.txt`
2. Any `bno055_uart_U4_startup_*.json` (only made if the startup failed)
3. A short note: did anything move or bump the table during the 10 minutes, and roughly how did you tilt (which
   direction, how far, how fast)?
4. If you haven't sent them yet: what you did between the silent start (07:33) and the working run (07:42) in
   Test U; the script for `testU_raw_uart_check.txt`; which Pi pin goes to which BNO055 pin and what **PS1** is
   connected to; what you changed on the Pi to make UART work; and whether you used `sudo`.
5. Anything that went wrong, with the exact message
