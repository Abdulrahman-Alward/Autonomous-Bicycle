"""hwprep: hardware-integration preparation for the reaction-wheel prototype (Sprint 3: #64, #65, #66, #89-#92).

Software only. Nothing in this package drives a motor: commands are computed, gated and logged with the motor
DISABLED, and no class accepts a request to enable it. Every analysis runs on data files that follow the contracts
in hwprep.contracts. Results on synthetic fixtures (hwprep.synthetic) test the software, not the hardware.

Kept outside rwrl/ on purpose: the frozen #80 evaluation hashes every rwrl/ and rwp/ file, so this package never
changes that evidence.
"""

SYNTHETIC_LABEL = "SYNTHETIC TEST DATA - NOT A HARDWARE MEASUREMENT"
SOFTWARE_ONLY = "SOFTWARE CHECK ONLY - NOT HARDWARE VALIDATION"
SIM_ONLY_MODEL = "SIMULATION-ONLY MODEL - DISABLED FOR PHYSICAL MOTOR CONTROL"
UNVALIDATED_SAFETY = ("The provisional chatter diagnostic FAILED its #80 false-trip criterion (10.8 % false trips at a "
                      "1-step delay, mostly during push recovery). It is NOT a validated safety stop.")
