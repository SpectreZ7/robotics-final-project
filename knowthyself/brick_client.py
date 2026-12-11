"""Laptop-side client for brick/server.py running on the EV3."""
import json
import socket


class BrickError(RuntimeError):
    pass


class Brick:
    def __init__(self, host, port=5000, timeout=15.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.f = self.sock.makefile("rw", encoding="utf-8", newline="\n")
        self.unread = 0   # replies still owed for calls cut short (Ctrl-C while waiting)

    def call(self, op, **kwargs):
        # A Ctrl-C while waiting leaves the brick's reply to that call on its way (the brick
        # finishes the command regardless); read it first, or this call would get it.
        # (Dec 10: brick.stop() after a Ctrl-C in a gripper move -> JSONDecodeError.)
        while self.unread:
            self.f.readline()
            self.unread -= 1
        self.f.write(json.dumps({"op": op, **kwargs}) + "\n")
        self.f.flush()
        try:
            line = self.f.readline()
        except KeyboardInterrupt:
            self.unread += 1
            raise
        if not line:
            raise BrickError("brick closed the connection: server.py stopped (ssh session dropped? brick rebooted?). "
                             "Restart it on the brick with: nohup python3 server.py > server.log 2>&1 &")
        reply = json.loads(line)
        if not reply["ok"]:
            raise BrickError(reply["error"])
        return reply["result"]

    # Convenience wrappers ------------------------------------------------
    def scan(self):
        """Return {port: driver_name} for every motor plugged in."""
        return self.call("scan")

    def state(self, ports=None):
        return self.call("state", ports=ports)

    def positions(self, ports=None):
        return {p: s["position"] for p, s in self.state(ports).items()}

    def reset(self, ports=None):
        return self.call("reset", ports=ports)

    def move(self, port, deg, dps=90):
        """Relative move in degrees. Non-blocking: follow with wait()."""
        return self.call("move", port=port, deg=deg, dps=dps)

    def move_to(self, port, pos, dps=90):
        """Absolute move to encoder position. Non-blocking: follow with wait()."""
        return self.call("move_to", port=port, pos=pos, dps=dps)

    def move_many(self, targets, dps=90):
        """Absolute move of several motors, timed to arrive together. Non-blocking.

        targets: {port: encoder degrees}. Returns {"speeds": {port: dps used}}.
        """
        return self.call("move_many", targets=targets, dps=dps)

    def wait(self, ports=None, timeout=10.0, stall_s=None):
        """Block until motors stop. A stall = no encoder change for stall_s (server default 0.3 s).

        Returns {"done", "stalled", "timed_out", "finished_at": {port: s}, "trace"}.
        """
        # The brick may legitimately take `timeout` seconds to answer: wait longer than that.
        old = self.sock.gettimeout()
        self.sock.settimeout(timeout + 10)
        try:
            kw = {} if stall_s is None else {"stall_s": stall_s}
            return self.call("wait", ports=ports, timeout=timeout, **kw)
        finally:
            self.sock.settimeout(old)

    def seek(self, port, direction, duty=40, max_deg=3600, stall_s=0.3, timeout=30.0,
             start_duty=None):
        """Push one motor at a fixed power (duty %) until it stops moving or turns max_deg.

        Limited power = limited force on whatever stops it. start_duty: more power for
        the first moment, to get going (needs the Dec 4 14:30 server on the brick; an
        older server ignores it). Blocks. Returns
        {"position", "stalled", "reason": "stopped moving" | "max" | "timeout", "trace"}.
        """
        old = self.sock.gettimeout()
        self.sock.settimeout(timeout + 10)
        try:
            return self.call("seek", port=port, direction=direction, duty=duty,
                             max_deg=max_deg, stall_s=stall_s, timeout=timeout,
                             start_duty=start_duty)
        finally:
            self.sock.settimeout(old)

    def gains(self, ports=None, speed_p=None, speed_i=None):
        """Set (or with no values, read) the motors' speed-controller gains."""
        return self.call("gains", ports=ports, speed_p=speed_p, speed_i=speed_i)

    def stop(self):
        return self.call("stop")

    def coast(self):
        return self.call("coast")

    def close(self):
        try:
            self.coast()
        except OSError:
            pass  # connection already broken; the brick coasts the motors when it notices
        finally:
            self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
