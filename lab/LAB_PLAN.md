# Lab plan: Friday Dec 18

**Goal:** make Dec 17's fetch work. The bottle (marker 31) goes round the box (markers 20 and 23) to the destination (marker 12).

**No simulations at the lab.** Everything below has already been rehearsed at home on a simulated copy of Dec 17's arm. That copy uses the arm as it learned itself, with the play it really showed: ±10° at the shoulder, and the elbow shoving the shoulder round (see "Checked at home").

If something fails, write down the fetch number, run the report (step 5) and move on. Work out the cause after the lab, not during it.

## What changed since Dec 17, and why
| Dec 17 | Cause | Now |
|---|---|---|
| It moved in an arc towards the destination, then decided it couldn't. It backed off, tried again, and gave up. | Every plan skimmed the box at exactly the 2 cm margin. The shoulder's real play (±10°, against the ±3.7° learning found) and the elbow shoving the shoulder moved it 1–2 cm off the plan. The camera then saw it "closer than planned", and the next plan was the same skim. | Plans keep **4 cm** from the box (2 cm where they must) whenever that way is not much longer. |
| "−3.1 cm from the object" when it was clearly clear. | The model's jaws were too fat and too long (5 cm past the bottle's centre). | The jaws are thin and 3 cm long, as measured. |
| The bottle stopped 1.5–4 cm short of the destination. | The destination is at the shoulder's range end, and the motor was not allowed past the end to take up the play. | A motor may go 7° past a range end, which is still 3° short of where the range sweep stalled. If the marker is still just out of reach, it sets the bottle down up to 3 cm short instead of refusing (it was 1.5 cm). |
| Corrections that turned a joint round came up short. | They took up 3.7° of play when there was 10°. After `--reuse`, the zero was also about 6° out for the same reason. | The play and the zero are measured from the camera as it goes: after each turn up and each turn down. The range ends stay where they physically are. |
| `--reuse` relearned the whole arm because one marker was hidden. | It looked once. | It looks up to 5 times. |
| B and C stayed locked after a run, so the arm could not be moved by hand. | The brick's stop gave up at the first motor that failed (the loose gripper cable on A). | Each motor is released on its own. |

Also found in tonight's rehearsals, and fixed:
- **Backing away from the box** is now in steps of 1.5 cm instead of 0.6 cm. The small steps were smaller than what the play does to each move, so the arm jittered against the box. That was the "goes back, tries again" loop of Dec 17.
- **At the bottle** it keeps correcting, up to 8 times, until it is within 1.5 cm. Each correction lands 1–3 cm either way with this much play, and closing the jaws after the fourth missed the bottle now and then. Expect a few more "object: … correcting" lines than before.
- **"grab point refined by x cm"** now only moves the grab point across the jaws. Along the jaws the bottle stays wherever it was when they closed, so that reading was only the last grab's error. Refining on it made the grab point wander, about 2 cm over 9 grabs, until the jaws closed past the bottle.

## 0. Set up (10 min)
1. **Copy the new brick server** (it now releases B and C even if A's cable is loose):
   ```
   scp brick/server.py "robot@[fe80::2016:53ff:fe4a:97ab%10]:~"
   ssh robot@fe80::2016:53ff:fe4a:97ab%10
   python3 server.py
   ```
   The password is `maker`. If the address is refused, the `%10` part (the laptop's network interface) may have changed; find it the way you did on Dec 17.
2. Push the gripper cable on port **A** all the way in.
3. Run `python lab/camera_test.py`. Check that the camera sees:
   - corners 0–3;
   - object 31 and destination 12;
   - box markers 20 and 23;
   - arm markers 30 and 10.

## 1. Touch check (5 min, nothing moves)
```
python lab/touch_check.py --camera 0
```
This needs no brick program running. The motors are limp, so move the arm by hand.

The window shows the closest part of the arm and how far the self-model thinks it is from the box. Press `t` each time you are touching:
1. Gripper against the box's long side → `t`.
2. Gripper against the box's end → `t`.
3. Bottle in the jaws: press `b`, hold the bottle against the box → `t`.
4. A link (not the gripper) against the box → `t`.
5. Press `q`. It gives a verdict:
   - **"Within 1.5 cm either way … Go ahead."**
   - **"It thinks there is up to x cm left when the gripper TOUCHES the box: it could hit it."** Use the `--margin` it gives in steps 2–4, and note x for Claude.
   - **"It thinks the box is up to x cm nearer than it is: safe"**: it will refuse some tight fetches it could do. Note it and go on.

## 2. Dec 17's scene first (20 min)
Put the box, the bottle and the destination where they were at 21:17 on Dec 17 (use the photo).
```
python lab/chain_pick_place.py fe80::2016:53ff:fe4a:97ab%10 --camera 0 --reuse --grip-duty 85
```
- When it asks, put the arm in its HOME pose and press Enter. It should say "same body (markers within … cm); re-zeroed".
- `--reuse` re-zeroes from the camera instead of learning again. In the first few moves it measures the play and puts the zero right. The log shows lines such as "joints −14 / +9 deg from their encoders": that much play is normal for this arm.
- Do **3 fetches** of this scene. Press `q` to quit (this saves the run record).
- **Good:**
  - it grabs on the first or second try;
  - it goes round the box with a few cm to spare, without backing off and replanning;
  - it ends "DONE" with the bottle within about 1–3 cm of marker 12.
- Marker 12 is at the very end of the shoulder's reach. It may say "the destination is x cm past my reach: setting the object down as near it as I can". That is expected: it sets the bottle down up to 3 cm short instead of refusing.
- **"PLACED, BUT x cm from the destination marker"** means it let go more than 3.5 cm off. Note x and go on.
- If it touches the box, press Ctrl-C. Note the fetch number, then go on.

## 3. Other box placements (25 min)
Restart with the same command, or keep going in the same run:
1. Put the box down somewhere else, then press `m` at the prompt.
2. Wait for the line "where the object can go: …".
3. Put the bottle in the **green** area, not right at its edge, and press Enter.

Do 4–5 fetches this way. One of them should be in the **amber** area, and it must refuse.

## 4. If there's time
- The destination behind the box.
- The bottle right next to the arm's base.

## 5. After every run
```
python lab/run_report.py
```
Paste its output (and any traceback) to Claude. When the fetches work, ask Claude to commit.

## If something goes wrong
| What you see | What to do at the lab |
|---|---|
| B and C still locked after a run | The old server is running: copy the new one (step 0), or reset the brick. |
| The touch check says "it could hit it" | Run steps 2–4 with the `--margin` it gives. |
| The camera says < 1 cm, but the jaws miss | The grab point is off: run again with `--reteach`. |
| It backs away and replans more than twice in one fetch | Note the fetch and paste the report afterwards. It gives up by itself after 6 plans that get it no nearer. |
| A green spot is refused | Note it and move on (the report gives the reason). |
| It says "the arm has changed, learning it again" or "a link marker is hidden: learning the arm instead" | Let it learn (about 10 min). For a hidden marker, check first that nothing covers 30 or 10. |
| A Python traceback | Photograph it or copy it, then restart. Don't debug at the lab. |
| A box marker is remembered where the box was | Press `m` once with the arm clear of it: a marker that isn't seen and isn't hidden is forgotten. |

## Checked at home (Dec 17 evening)
`python tests/rehearse_lab.py --arm dec17 --seed N --plain 1 --boxes 4 --scene 3` runs this whole program on a simulated Dec 17 arm:
- the arm's own learned model (`tests/fixtures/dec17`);
- ±10° of play at the shoulder and ±4.5° at the elbow;
- the elbow shoving the shoulder;
- camera noise, hidden markers, and moves that stall partway.

Final results on the code as it is now: 16 seeds, 117 fetches.

| Fetch | Done | Placed from marker 12 (median / 90% / worst) | Notes |
|---|---|---|---|
| **Dec 17's scene** | **48 of 48** | 0.7 / 1.3 / 2.0 cm | No grab needed a second try |
| No box | 16 of 16 | 0.5 / 1.1 / 4.8 cm | One placed 4.8 cm off (corrections bounced) |
| Green, round the box | 41 of 42 | 0.8 / 1.5 / 3.1 cm | One green spot refused |
| Amber | 11 of 11 refused | | Correct: these must refuse |

- **Touches:** 2 moves in one seed grazed the box (0.0 cm). In the other 15 seeds the closest the arm came was 0.2–4.6 cm.
- **The Dec 11 arm** (`python tests/rehearse_lab.py --seed 0` and `--seed 3`): every fetch it should do placed, within 1.2 cm, with no touches.
- **`python tests/sim_chain.py`:** ok on all four simulated arms; it never touched the wall.

**What made the difference** (each fix, tested on the same seeds with and without it):

| Fix | Without it | With it |
|---|---|---|
| Roomy planning | Dec 17's failure reproduced: "−1.6 cm (gripper)", the real body touching the box | Today's scene planned 5.9 cm clear |
| Zero correction (range ends kept) | 173 touches in one seed, 13 fetches wrong, placements 1–4 cm (8 seeds) | 0 touches, 4 wrong, placements 0.2–1.3 cm |
| Grab point refined across only | 2 of 48 of today's-scene fetches "could not get hold of the object" | 0 of 48 |
| Back away in 1.5 cm steps | One seed: 129 moves up to 1.1 cm into the box, then "stuck, cannot get away" | That fetch placed at 1.1 cm; 2 grazes at 0.0 cm |

**What the rehearsal cannot tell you:**
- **Where the camera puts the box.** In the rehearsal the box is exactly where the camera says. Step 1's touch check tests that on the real arm.
- **The real shove between the joints.** The simulated elbow shoves the shoulder whenever its motor turns, even inside its play. A real gearbox probably shoves less there, so the rehearsal is likely harsher than the real arm.
- **A loose cable, a flat battery, the bottle tipping over.**
