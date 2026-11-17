# BNO055 Test U3: the two 20 s UART checks again, with a fixed startup check

**Keep everything exactly as in Test U and U2.** Same wiring, same `/dev/serial0`, same `config.txt`, `cmdline.txt`
and `raspi-config` settings. Don't change any of them. The script doesn't change any setting or system file on the
Pi; it only writes its result files into the folder you run it in. So there is nothing to roll back.

**What Test U2 showed.** Thank you for stopping at the failed startup check, that was right.

- Every value the sensor sent back was correct (54 startup reads and 12 status reads).
- The check failed only because 6 of 72 reads were answered with `0xEE 0x07` (`BUS_OVER_RUN_ERROR`). That reply
  means "busy, no value"; it is the same reply as in Test U. The next request, about 1 ms later, was answered
  correctly every time.
- The Linux counters for the serial port matched exactly the bytes the script sent and received (311 and 222),
  with 0 overruns. So the Pi lost no characters.

**What changed in the script.** In the startup and status checks, a `0xEE 0x07` reply is now asked again, at most
twice, 1 ms apart. Each time it happens the script prints a `WARNING` line and saves it in the report. Every value
is still checked exactly as before: a wrong value, any other error, or a third `0xEE 0x07` in a row still fails the
check and nothing is recorded. The recording itself is unchanged: without `--retry-overrun` a `0xEE 0x07` stays an
error in the CSV.

The sensor stays on the bench. No bicycle, no motor and no controller code are involved.

## 1. Files

Replace `bno055_uart_diag.py` in your test folder with the **new** one sent with this file. Keep
`bno055_diag_logger.py` (it hasn't changed). Both must be in the same folder.

```
cd ~/bno055-test                        # the folder you used for Test U and U2
source ~/env/bin/activate               # the same Python environment as before
```

- Close any other program that uses the sensor or `/dev/serial0`.
- Run the commands the same way as before (with `sudo` only if you used it then).

## 2. Run A: smoke test (20 s, board flat and still)

```
python3 -u bno055_uart_diag.py --label U3 --smoke 2>&1 | tee testU3_smoke_terminal.txt
```

It runs the startup check, then asks you to press Enter. Press Enter and don't touch the board or the table for 20 s.

## 3. Run B: the same with one retry after 0xEE 0x07 (20 s, board flat and still)

Right after run A, without changing anything:

```
python3 -u bno055_uart_diag.py --label U3R --smoke --retry-overrun 2>&1 | tee testU3_retry_terminal.txt
```

Both runs print the same summary as Test U plus two lines:

- `UART: retried ... (recovered ...); longest run of failed samples ...; longest gap between good samples ... ms`
- `kernel UART counters during the phase: rx +..., tx +..., frame +..., overrun +..., ...`

`WARNING: the sensor answered 0xEE 0x07 ...` lines in the startup part are expected and fine. Just keep them in
the log.

If a run prints `startup could not be verified; nothing recorded` or `could not open the sensor`, stop. Don't change
anything; send me the output and the `.json` file, and write down exactly what you did just before. If this happens
in run A, don't do run B.

Ctrl+C stops early and still saves the data and metadata (the end of the terminal log may be missing then).

**Don't run the full recording (without `--smoke`).** I will check these results first.

## 4. What to send me

1. `bno055_uart_U3_smoke_*.csv` and `.csv.meta.json`, and `bno055_uart_U3R_smoke_*.csv` and `.csv.meta.json`
2. `testU3_smoke_terminal.txt` and `testU3_retry_terminal.txt`
3. Any `bno055_uart_U3*_startup_*.json` (only made if a startup failed)
4. Still open from Test U, if you haven't sent them yet:
   - The first startup check in Test U (07:33) and your raw check (07:35) got no reply at all, and the run at 07:42
     worked. What did you do in between (for example powered off, pressed a wire in, closed a program, rebooted)?
   - Which script or commands made `testU_raw_uart_check.txt`? Please send it.
   - Which Pi pin goes to which BNO055 pin, what **PS1** is connected to, what you changed on the Pi to make UART
     work, and whether you used `sudo`. One clear photo of the board and one of the Pi header help.
5. Anything that went wrong, with the exact message
