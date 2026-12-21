"""What happened in a run of lab/chain_pick_place.py, from its record, in a few seconds:
what it learned, every fetch (each move's error as the camera saw it, each correction,
the grab checks, refusals and why), and every change of the obstacles.

    python lab/run_report.py                 (the latest data/chain_pick_place_*.json)
    python lab/run_report.py data/chain_pick_place_20261218_143000.json

Paste its output to whoever is helping: it is the whole story of the run.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECT_SLOP = (20, 11, 5)     # Dec 11's arm, learned from its own sweeps (B / C / D)


def fmt(v, f="{:.1f}"):
    return "-" if v is None else f.format(v)


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        runs = sorted((ROOT / "data").glob("chain_pick_place_*.json"))
        if not runs:
            raise SystemExit("no data/chain_pick_place_*.json yet")
        path = runs[-1]
    d = json.loads(path.read_text())
    print("{}  ({})".format(path.name, d.get("time", "?")))
    a = d.get("args", {})
    flags = [k for k in ("reuse", "reteach", "no_avoid", "find_covered") if a.get(k)]
    print("   options: {}; margin {} cm, dps {}".format(", ".join(flags) or "defaults", a.get("margin"), a.get("dps")))

    disc = d.get("discover")
    if disc:
        print("\nDiscover: joints {} markers {}{}".format(
            disc.get("joints"), disc.get("markers"),
            "; not joints: {}".format(disc["still"]) if disc.get("still") else ""))
        if disc.get("note"):
            print("   " + disc["note"])
    learn = d.get("learn")
    if learn:
        info = learn.get("info", {})
        slop = info.get("slop_deg", [])
        print("Learn: {} poses; slop {} deg; pivot fit {} cm{}".format(
            info.get("poses"), " / ".join("{:.0f}".format(v) for v in slop),
            " / ".join("{:.2f}".format(v) for v in info.get("pivot_fit_cm", [])),
            "; gearing " + " / ".join("{:.2f}".format(v) for v in learn["slope"]) if learn.get("slope") else ""))
        if learn.get("ranges"):
            print("   ranges (motor deg): " + "  ".join("{:+.0f}..{:+.0f}".format(*r) for r in learn["ranges"]))
        if info.get("order_corrected"):
            print("   " + info["order_corrected"])
        if len(slop) == len(EXPECT_SLOP) and any(abs(s - e) > 5 for s, e in zip(slop, EXPECT_SLOP)):
            print("   NOTE: Dec 11 this arm's slop was {} deg: something changed (gears, a loose link?)".format(
                " / ".join(map(str, EXPECT_SLOP))))
        if max(info.get("pivot_fit_cm", [0])) > 1.0:
            print("   NOTE: a pivot fit over 1 cm: a loose or tilted marker, or a hidden one")
    if "rezero_deg" in d:
        print("Reused the saved arm; home was {} motor deg from last time".format(
            " / ".join("{:+.0f}".format(v) for v in d["rezero_deg"])))
    if "teach" in d:
        print("Grab point taught at ({:.1f}, {:.1f}) cm".format(*d["teach"]["object_cm"]))

    runs = d.get("runs", [])
    print("\n{} fetch(es)".format(len(runs)))
    for i, r in enumerate(runs, 1):
        obs = r.get("obstacles")
        print("\n#{}  object ({:.1f}, {:.1f}) -> destination ({:.1f}, {:.1f}){}".format(
            i, *r["object_cm"], *r["dest_cm"],
            "; obstacle(s): " + "; ".join("{} from ({:.1f}, {:.1f}) to ({:.1f}, {:.1f})".format(
                o["ids"], *o["a"], *o["b"]) for o in obs) if obs else ("; no obstacles" if obs is not None else "")))
        # the moves, grouped: label -> errors after each try
        moves, cur = [], None
        for c in r.get("checks", []):
            if cur is None or c["label"] != cur[0] or c["try"] == 0:
                cur = (c["label"], [])
                moves.append(cur)
            cur[1].append((c["err_cm"], c.get("slip_deg")))
        for label, tries in moves:
            errs = " -> ".join("{:.1f}".format(e) for e, _ in tries)
            slips = [s for _, s in tries if s]
            big = max((max(abs(v) for v in s) for s in slips), default=0)
            print("   {:12s} {} cm{}".format(label, errs,
                  "   (links up to {:.0f} deg from their encoders)".format(big) if big >= 8 else ""))
        for s in r.get("steps", []):
            if s[0] == "grip":
                print("   grip: {}".format(s[1]))
        for t in r.get("travel", []):
            print("   replanned: " + t)
        if r.get("home"):
            print("   (delivered, then could not get home: {})".format(r["home"]))
        if "refused" in r:
            print("   REFUSED: " + r["refused"])
        if "blocked" in r:
            print("   BLOCKED: " + r["blocked"])
        if "placed_off_cm" in r:
            print("   {}: {:.1f} cm from the destination".format(
                "DONE" if r["placed_off_cm"] <= 3.5 else "PLACED OFF TARGET", r["placed_off_cm"]))

    log = d.get("obstacle_log", [])
    if log:
        print("\nObstacle changes:")
        for e in log:
            print("   {}  markers {}  (seen now: {})  -> {}".format(
                e["time"], ", ".join("{} ({:.0f}, {:.0f})".format(k, v[0], v[1]) for k, v in e["markers"].items()) or "none",
                e["seen_now"], "; ".join("{} ({:.0f}, {:.0f})-({:.0f}, {:.0f})".format(o["ids"], *o["a"], *o["b"])
                                         for o in e["obstacles"]) or "no obstacle"))
    if "stopped" in d:
        print("\nSTOPPED: " + d["stopped"])


if __name__ == "__main__":
    main()
