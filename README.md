# Know Thyself

A LEGO EV3 arm that learns its own body by moving and watching, plans collision-free
motion with that self-model, and after unannounced damage refits, re-routes, or refuses.
NTU Robotics, Fall 2026 final project.

## Layout

```
brick/server.py          runs ON the EV3 (ev3dev, Python 3.5): tiny JSON motor server
knowthyself/             laptop package (all computation happens here)
  brick_client.py        talks to brick/server.py
lab/motor_test.py        day-1 check: list motors, wiggle each, read encoders
lab/camera_test.py       day-1 check: webcam + ArUco detection
```

Coming next in `knowthyself/`: body model, structure discovery, fitting + bootstrap,
joint-angle map + A*, go/re-route/refuse decision, simulator.

## Setup (laptop)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Day-1 lab checklist

1. **Boot the brick** from the ev3dev microSD card (first boot takes a few minutes).
2. **USB networking.** Plug the brick into the laptop by USB. On the brick:
   *Wireless and Networks → All Network Connections → Wired → Connect*.
   The brick's IP appears at the top of its screen. Test: `ping <brick-ip>`.
   (If the IP never appears, try Bluetooth tethering or ask the TAs.)
3. **Copy and start the motor server:**
   ```
   scp brick/server.py robot@<brick-ip>:~
   ssh robot@<brick-ip>        # password: maker
   python3 server.py
   ```
   It prints the motors it found and waits for the laptop.
4. **Motor test** (second terminal, venv active):
   `python lab/motor_test.py <brick-ip>`
   Every motor should read back close to +30 and then 0.
5. **Camera test:** `python lab/camera_test.py`
   It finds which ArUco dictionary the markers use. Note the dictionary in this README.
6. **Count the motors** in the kit (need 2 large + 1 medium) and ask the TAs whether the
   kit and webcam can leave the lab.

Results from day 1 (fill in):
- Motors: 
- Brick IP / link that worked: 
- ArUco dictionary: DICT_4X4 family (detected with DICT_4X4_1000; ids 0 and 3 tested on Dec 3).
  Use `--dict 4X4_1000` to skip auto-detect. Marker side length (mm): 
- Backlash (mm at tip for ±10° wiggle): 
