# BNO055 Test U2: two 20 s UART checks, nothing on the Pi changes

**Keep everything exactly as in Test U.** Same wiring, same `/dev/serial0`, same `config.txt`, `cmdline.txt` and
`raspi-config` settings. Don't change any of them for this test. The script doesn't change any setting or system
file on the Pi; it only writes its result files into the folder you run it in. So there is nothing to roll back.

**What Test U showed.** Thank you, it worked well:

- 2000 samples in 20 s, every one on its 10 ms schedule (100 Hz).
- 56 reads (2.8%) were answered by the sensor with `0xEE 0x07` (`BUS_OVER_RUN_ERROR`). They came in groups of 3 to 6
  samples in a row, about every 1.47 s. Before each group the read time rose slowly from about 2 ms to 5 ms.
- Every reply arrived complete (no missing or extra bytes).

This pattern looks like a timing clash between our 100 Hz requests and the sensor's own 100 Hz update, whose speed
can differ by up to 1% (Bosch datasheet). It doesn't look like characters lost on the Pi. Test U2 checks both points:

1. **Did the Pi's UART lose characters?** The new script reads the Linux counters for the serial port before and
   after the recording (received characters and overruns). Nothing to do for you; it is printed and saved.
2. **Does asking once more help?** In the second run, after a `0xEE 0x07` reply the script asks again once, 1 ms
   later. Every retry is written to the CSV (`attempts`, `first_error`), so nothing is hidden.

The sensor stays on the bench. No bicycle, no motor and no controller code are involved.

## 1. Files

Replace `bno055_uart_diag.py` in your test folder with the **new** one sent with this file. Keep
`bno055_diag_logger.py` from Test U (it hasn't changed). Both must be in the same folder.

```
cd ~/bno055-test                        # the folder you used for Test U
source ~/env/bin/activate               # the same Python environment as in Test U
```

- Close any other program that uses the sensor or `/dev/serial0`.
- Run the commands the same way as in Test U (with `sudo` only if you used it then).

## 2. Run A: smoke test as in Test U (20 s, board flat and still)

```
python3 -u bno055_uart_diag.py --label U2 --smoke 2>&1 | tee testU2_smoke_terminal.txt
```

It runs the startup check, then asks you to press Enter. Press Enter and don't touch the board or the table for 20 s.

## 3. Run B: the same with one retry after 0xEE 0x07 (20 s, board flat and still)

Right after run A, without changing anything:

```
python3 -u bno055_uart_diag.py --label U2R --smoke --retry-overrun 2>&1 | tee testU2_retry_terminal.txt
```

Both runs print the same summary as Test U plus two new lines:

- `UART: retried ... (recovered ...); longest run of failed samples ...; longest gap between good samples ... ms`
- `kernel UART counters during the phase: rx +..., tx +..., frame +..., overrun +..., ...`

If a run prints `startup could not be verified; nothing recorded` or `could not open the sensor`, stop. Don't change
anything, and send me the output and the `.json` file, and write down exactly what you did just before.

Ctrl+C stops early and still saves the data and metadata (the end of the terminal log may be missing then).

**Don't run the full recording (without `--smoke`).** I will check these results first.

## 4. What to send me

1. `bno055_uart_U2_smoke_*.csv` and `.csv.meta.json`, and `bno055_uart_U2R_smoke_*.csv` and `.csv.meta.json`
2. `testU2_smoke_terminal.txt` and `testU2_retry_terminal.txt`
3. Any `bno055_uart_U2*_startup_*.json` (only made if a startup failed)
4. Answers to these questions about Test U:
   - The first startup check (07:33) and your raw check (07:35) got no reply at all, and the run at 07:42 worked.
     What did you do in between (for example powered off, pressed a wire in, closed a program, rebooted)?
   - Which script or commands made `testU_raw_uart_check.txt`? Please send it.
5. Still open from Test U: which Pi pin goes to which BNO055 pin, what **PS1** is connected to, what you changed on
   the Pi to make UART work, and whether you used `sudo`. One clear photo of the board and one of the Pi header help.
6. Anything that went wrong, with the exact message
