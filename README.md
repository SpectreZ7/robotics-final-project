# Know Thyself

A LEGO EV3 arm that learns its own body by moving and watching, plans collision-free
motion with that self-model, and after unannounced damage refits, re-routes, or refuses.
NTU Robotics, Fall 2026 final project.

## Layout

```
brick/server.py          runs ON the EV3 (ev3dev, Python 3.5): tiny JSON motor server
knowthyself/             laptop package (all computation happens here)
  brick_client.py        talks to brick/server.py
  vision.py              ArUco detection, pixel -> cm homographies
  selfmodel.py           2-joint planar (SCARA-like) body model: forward model, structure
                         discovery, least-squares fit (incl. link-2 bend), bootstrap,
                         change detection, probe selection
config/workspace.json    marker IDs and measured corner positions (edit after measuring)
lab/motor_test.py        day-1 check: list motors, wiggle each, read encoders
lab/camera_test.py       day-1 check: webcam + ArUco detection
lab/calibrate_table.py   pixel -> cm calibration, live marker positions in cm
tests/test_vision.py     synthetic-image check of detection + homography
tests/sim_selfmodel.py   fake-data check: layout discovery, damage refits, change detection
tests/sim_pick_place.py  fake arm WITH motor-to-link slop: learning + camera-corrected moves
knowthyself/chain.py     arm with ANY number of joints: discovered by wiggling each motor, learned
                         from marker poses (position + heading), numerical reach, camera correction
lab/chain_pick_place.py  pick and place with it (needs one marker per link, any ids < 20)
tests/sim_chain.py       the same code on fake 2- and 3-joint arms (shuffled ports, gearing, slop)
tests/rehearse_lab.py    a whole lab session (chain_pick_place's main, Enter pressed for you) on
                         a fake Dec 11 arm: learn, fetch, box + m + green/amber, wall check.
                         --show: watch it in a window; --by-hand: put the object, destination
                         and box down with the mouse yourself (tests/sim_view.py).
                         --arm dec17: the 2-joint arm of Dec 17 as it learned itself, with the
                         play it really had; --scene N: Dec 17's failed fetch, N times
lab/touch_check.py       before fetching: hold the gripper against the box, see whether the
                         self-model agrees it is touching (nothing moves)
lab/run_report.py        what happened in the last run, from its record (paste it when asking for help)
lab/LAB_PLAN.md          the order of things at the lab, and what to do when something fails
lab/play_check.py        lock the joints, measure the play at the tip by hand (no camera)
```

Marker IDs: 0-3 table corners, 10 tip, 11 elbow, 12 middle of link 2, 20+ obstacles, 30+ targets.

### Calibrating the camera
1. Tape corner markers 0-3 flat. Measure each marker's centre in cm from marker 0
   (x towards 1, y towards 2; 2 sits beside 0, 3 beside 1) and enter them in `config/workspace.json`.
2. Find the camera index first: `python lab/camera_test.py --camera 0` (then 1, 2...).
   Then `python lab/calibrate_table.py --camera N`, keep everything still, press `c`.
3. Check: place another marker at a ruler-measured spot; its label should match to ~0.5 cm.
   Check near the edges and corners of the work area too, not only the centre: a 4-corner
   calibration cannot see lens distortion (cheap wide-angle webcams), it only shows up there.
   A 6 cm marker should be at least ~40-50 px wide in the image; if not, lower the camera.
4. The arm markers sit higher than the table, so they need their own calibration:
   raise the corner markers to the arm-marker height (same blocks under each)
   and run with `--name arm`. Without this, parallax puts arm positions off by several cm.
5. If the camera gets bumped, the window says CAMERA MOVED: press `c` again.

Coming next in `knowthyself/`: joint-angle map + A*, go/re-route/refuse decision, simulator.

## Setup (laptop)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Day-1 lab checklist

1. **Boot the brick** from the ev3dev microSD card (first boot takes a few minutes).
2. **USB link.** Use the kit's cable in the brick's **mini-USB "PC" port** (top edge).
   The brick may say "no connections" -- ignore that. It is reachable over an IPv6
   link-local address. Find it on the laptop (PowerShell):
   ```
   Resolve-DnsName ev3dev.local                      # -> fe80::....
   (Get-NetAdapter | ? InterfaceDescription -like "*NDIS*").ifIndex   # -> e.g. 37
   ping fe80::<...>%37
   ```
   The brick address is `fe80::<...>%<ifIndex>`. On Iain's laptop (Dec 3):
   `fe80::2016:53ff:fe4a:801d%37`. The `%37` changes per laptop / USB port.
3. **Copy and start the motor server:**
   ```
   scp brick/server.py "robot@[<brick-addr>]:~"     # brackets needed for IPv6
   ssh robot@<brick-addr>      # password: maker
   python3 server.py
   ```
   **Shut down from the brick menu (Power Off) -- never pull the battery or card**;
   that corrupted our first card.
   It prints the motors it found and waits for the laptop.
4. **Motor test** (second terminal, venv active):
   `python lab/motor_test.py <brick-ip>`
   Every motor should read back close to +30 and then 0.
5. **Camera test:** `python lab/camera_test.py`
   It finds which ArUco dictionary the markers use. Note the dictionary in this README.
6. **Count the motors** in the kit (need 2 large + 1 medium) and ask the TAs whether the
   kit and webcam can leave the lab.

Results from day 1 (fill in):
- Motors: 2 large + 1 medium, all work. Each stops within 1-2 deg of target (motor_test, Dec 3).
- Brick link that worked: USB, IPv6 link-local (see step 2). ev3dev-stretch 2020-04-10.
- Stall detection: ev3dev's "stalled" flag is unreliable (set for a moment at every start,
  and constantly below ~10 deg/s). The server counts a stall only when the flag is set AND
  the encoder has not moved for 0.3 s. Confirmed on the arm: it caught the elbow hitting a cable.
- Timed two-motor moves (sync_test, motors loose):
  - 90 deg/s: stops ~2 deg past the target in the direction of travel, very repeatably
    (spread 0-1 deg). Finish gap 0.02 s for similar moves, up to 0.23 s when one motor is slow.
  - 45 deg/s: overshoot drops to ~1 deg; the slow motor lags 0.24-0.45 s (~3-4 deg) on
    lopsided moves. Use slow speeds; keep waypoints a few degrees apart.
- Arm prototype (Dec 3, arm_test, joints on ports B and D; data in `data/`):
  - Jog +-10 deg at 45 deg/s: B exact; D +-11, returns to +1 (the ~1 deg overshoot above).
  - Range at 20 deg/s: B free over +-120 deg (the test limit; real range is larger).
    D stopped at -58 / +61 -- it hit a cable, not the arm structure. Re-route the cables and
    re-run with `--max 170`: the elbow needs range on both sides for elbow-up/down poses.
- ArUco dictionary: DICT_4X4 family. Use `--dict 4X4_50` (set in workspace.json): the
  _1000 version reports ghost ids (998, 542, ...) from background clutter. Marker side length: 60 mm.
- Camera (Dec 3): iPhone via Continuity Camera worked (restart the iPhone if it is not listed;
  keep it locked and still). Camera indices change when it connects: run the camera test to check.
  Corner centres 56.5 x 21 cm; calibration gave ~14.8 px/cm on all sides, test marker matched. 
- Backlash / slop (Dec 10, from the Dec 4 16:55 learning run, camera vs encoders): each link sits up
  to **~17 deg (shoulder) / ~19 deg (elbow)** away from its encoder reading, depending on which way it
  last moved; link 1 swung 17 deg while only the ELBOW motor moved (it drags it around inside the
  shoulder's dead band). The links themselves are rigid: marker 11 lies on a circle round the shoulder
  to 0.2 cm, the tip on a circle round the elbow to 0.3 cm. So the encoders cannot say where the grab
  point is to better than 5-10 cm -- exactly the placement misses. Fix in software: learn the shape
  from the camera only and correct every move from the SEEN link angles (camera_pick_place,
  tests/sim_pick_place.py: 5.4 cm -> 0.4 cm median on a fake arm with this slop). Fix in hardware:
  find where the play is (motor held, wiggle each link by hand) and stop the arm dragging on the cloth.
- Slop, Dec 11 (3-joint arm B / C / D, learning poses of the 16:20 and 17:06 runs): dead bands of
  **~20 deg (shoulder B), ~11 (elbow C), ~4-9 (wrist D)**; the elbow's own sweep swung the shoulder
  27 deg with B's motor still. The learning step (a quarter of the range, ~26 motor deg for B) is
  narrower than B's band, so right after each turn-round the link had not moved yet; fitted with a
  straight line through every pose (the other joints' sweeps too), B came out at 7 deg of slop and
  0.86 gearing instead of 20 and ~1.0. Every move then came up short by most of the band (first
  moves 4-10 cm off, corrections stalling 2-5 cm off) and the reach map promised shoulder angles
  10 deg past the stop. Now: each joint's gearing and band come from its own sweep, the link
  followed through the band pose by pose (chain.fit_play); the link's range is the motor's range
  less half the band at each end; every move takes up the band from where the camera sees the link
  sit in it (Chain.motor_targets).
