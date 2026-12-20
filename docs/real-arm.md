# Real arm servo server

`pam-arm servo` drives the real SO-101 (six STS3215 servos on one serial line, IDs 1–6, 1 Mbps). It is the one place in the repository that moves the arm.

## Start and stop

```
target/release/pam-arm servo COM12 [--log data/servo.log]      # Windows
target/release/pam-arm servo /dev/ttyACM0 [--log data/servo.log] # Linux (sets the port with stty)
```

It reads the six servos once (fails if any does not answer), then listens on 127.0.0.1:7755 and 127.0.0.1:7757 and polls the servos at 50 Hz. Stop it with Ctrl-C; the servos keep their last state (torque stays as the last motion left it). Run a copy of the binary (for example `target/release/pam-arm-servo.exe`) when you keep rebuilding: Windows locks a running executable.

The wrist camera server on 7756 is separate. It asks 7755 for the joint ticks at each photo's capture time.

## 7755 state (read)

One JSON line per request line:

| Request | Answer |
|---|---|
| any line (`{"cmd":"state"}`) | `{"pos":[6 ticks]}`, the last reading |
| `{"cmd":"state","t":<unix s>}` | `{"pos":[6 ticks]}` interpolated at time t from the last 4 s of readings (the pose when a photo was taken) |

## 7757 motion

Request line: `{"keys":[[t, [6 ticks]], ...], "torque_off_end": true|false}` with t in seconds from the start, increasing. Answer line when done: `{"ok":true,"pos":[...]}`, or `{"ok":false,"why":"...","pos":[...]}`.

- Before the first key every servo's speed limit is lifted, its goal set to where it is, and torque switched on.
- Between keys the goal moves along a minimum-jerk curve, sent to all six servos at once (sync write) every 20 ms.
- **Collision stop.** If any arm joint is more than 80 ticks (7°) behind its goal or loaded over 600 (of 1000) on three readings in a row, the goal is set to where the arm is and the rest of the keys are dropped (`ok: false`, the joint errors and loads in `why`). Torque stays on.
- **Gripper executor**, the same sequence as `pam-arm drive`: a key that closes the gripper more than 100 ticks below where it actually is at the key's start is a closing key. In it, once the gripper has closed more than 20 ticks and has stayed within 7 ticks over 5 readings while its goal is more than 13 ticks further closed, the jaws are on something: the goal goes 23 ticks past that angle, and after 0.3 s the gripper's torque limit drops to 70 % and its goal follows 61 ticks inside the current angle (holding). A key that opens more than 37 ticks past the held angle releases (torque limit 100 %).
- **Settling.** After the last key it waits until the arm joints stay within 3 ticks for 0.2 s (at most 1.5 s).
- `torque_off_end: true` switches all torque off after settling, and the gripper's torque limit back to 100 %. Send it with a motion that ends at the rest pose: the arm rests on its own there and should not hold against the motors.

Every key reached, contact, hold, release, collision stop and answer is appended to the log with its time.

## Ticks

Joint angle (model degrees) to ticks: `2047 + (deg − offset) × 4096 / 360` with the joint offsets of `arm/calib/so101.json`. Gripper: 1333 ticks = −10° (closed) to 2768 = 100°. The real gripper stops 24 ticks short of a free goal at every opening; closed on itself (taped pads) it stops at about 1354 ticks.
