"""Strict legacy / checksummed binary streaming decoders; no implicit protocol guessing."""
from __future__ import annotations
from dataclasses import dataclass
import binascii
import json
import math
import re
import struct


@dataclass(frozen=True)
class Sample:
    t_us: int
    xyz: tuple[float, float, float]
    seq: int | None = None
    flags: int = 0


class Decoder:
    def __init__(self, profile):
        self.p = profile
        self.buf = bytearray()
        self.aligned = False
        self.final_tail = None

    def partial_binary_prefix(self):
        b = bytes(self.buf)
        return self.aligned and 0 < len(b) < 24 and (
            b == b"B" or (b.startswith(b"BD") and (len(b) < 3 or b[2] == 2)
                          and (len(b) < 4 or not b[3] & ~7)))

    def feed(self, data: bytes, final=False):
        self.buf.extend(data)
        out = []
        binary = self.p["protocol"] == "bd_binary_v2"
        while self.buf:
            if binary and final and self.partial_binary_prefix():
                self.final_tail = {"kind": "binary_frame_prefix", "bytes": len(self.buf), "hex": bytes(self.buf).hex(),
                                   "context": "immediately after a validated record; valid v2 frame prefix"}
                out.append(("invalid", "Truncated final binary frame"))
                self.buf.clear()
                break
            if binary and self.buf.startswith(b"BD"):
                if len(self.buf) < 24:
                    break
                frame = bytes(self.buf[:24])
                if binascii.crc_hqx(frame[:22], 0xFFFF) != int.from_bytes(frame[22:], "little"):
                    self.aligned = False
                    out.append(("invalid", "CRC mismatch"))
                    del self.buf[0]
                    continue
                _, version, flags, seq, ts, x, y, z = struct.unpack("<2sBBIQhhh", frame[:22])
                del self.buf[:24]
                if version != 2:
                    self.aligned = False
                    out.append(("invalid", "Unsupported binary version"))
                else:
                    self.aligned = True
                    scale = self.p["raw_to_g"]
                    out.append(("sample", Sample(ts, (x*scale, y*scale, z*scale), seq, flags)))
                continue
            if binary and not self.buf.startswith(b"#"):
                # Recover at the next binary frame or startup report without losing partial magic.
                # Require the binary version byte during resync. Bare BD can be
                # the middle of a fragmented #BD2 startup/status line.
                tokens = (b"BD\x02", b"#BD2 ")
                indexes = [i for token in tokens if (i := self.buf.find(token, 1)) >= 0]
                if indexes:
                    self.aligned = False
                    del self.buf[:min(indexes)]
                    out.append(("invalid", "Binary framing loss"))
                    continue
                if len(self.buf) > 4096 or final:
                    self.aligned = False
                    keep = max((n for token in tokens for n in range(1, len(token))
                                if self.buf.endswith(token[:n])), default=0) if not final else 0
                    self.buf[:] = self.buf[-keep:] if keep else b""
                    out.append(("invalid", "Unrecognized binary input"))
                break
            end = self.buf.find(b"\n")
            if end < 0:
                if len(self.buf) > 4096:
                    self.buf.clear()
                    self.aligned = False
                    out.append(("invalid", "Line exceeds 4096 bytes"))
                break
            line = bytes(self.buf[:end]).rstrip(b"\r")
            del self.buf[:end+1]
            item = self.line(line)
            self.aligned = item[0] in ("sample", "startup", "status")
            out.append(item)
        if final and self.buf:
            if not binary and self.aligned:
                try:
                    tail = self.buf.decode("ascii")
                    if re.fullmatch(r"\d+(?:,[-+0-9.eE]*){0,3}", tail):
                        self.final_tail = {"kind": "legacy_numeric_prefix", "bytes": len(self.buf), "context": "numeric CSV prefix after a validated record"}
                except UnicodeError:
                    pass
            out.append(("invalid", "Truncated final frame/line"))
            self.buf.clear()
        return out

    def line(self, raw):
        try:
            text = raw.decode("ascii").strip()
            if not text:
                return "log", "Empty line"
            if self.p["protocol"] == "bd_binary_v2":
                if not text.startswith("#BD2 "):
                    raise ValueError("Unexpected startup line")
                report = json.loads(text[5:])
                if report.get("protocol") != 2:
                    raise ValueError("Unsupported startup protocol")
                return ("status" if report.get("kind") == "status" else "startup"), report
            if text == "t_us,ax_g,ay_g,az_g" or re.fullmatch(r"DEVID\s*=\s*0x[Ee]5", text):
                return "startup", text
            if text.startswith("DEVID"):
                raise ValueError("Unexpected sensor device ID")
            parts = text.split(",")
            if len(parts) != 4:
                raise ValueError("Expected 4 CSV columns (wrong baud or protocol?)")
            c = self.p["columns"]
            stamp = parts[c["timestamp"]]
            if not re.fullmatch(r"\d+", stamp):
                raise ValueError("Timestamp must be an unsigned integer")
            ts = int(stamp)
            if ts >= 2**self.p["timestamp_bits"]:
                raise ValueError("Timestamp outside declared width")
            xyz = tuple(float(parts[c[a]]) * self.p["raw_to_g"] for a in ("x", "y", "z"))
            if not all(math.isfinite(v) for v in xyz):
                raise ValueError("Non-finite sample")
            return "sample", Sample(ts, xyz)
        except (ValueError, UnicodeError, KeyError, TypeError) as e:
            return "invalid", str(e)


class Clock:
    def __init__(self, profile):
        self.p = profile
        self.prev = None
        self.seq = None
        self.offset = 0

    def accept(self, sample):
        event = None
        t = sample.t_us
        if self.prev is not None:
            delta = t - self.prev
            modulus = 2**self.p["timestamp_bits"]
            if delta < 0 and self.prev > modulus*0.9 and t < modulus*0.1:
                delta += modulus
                self.offset += modulus
                event = "wrap"
            elif delta <= 0:
                event = "duplicate" if delta == 0 else "backward_or_reset"
                self.offset = 0
            if delta > self.p["gap_us"]:
                event = "gap"
            if sample.seq is not None and self.seq is not None and sample.seq != (self.seq+1) % 2**32:
                event = "sequence_gap"
        self.prev, self.seq = t, sample.seq
        if sample.flags:
            event = "device_error_flags"
        return t + self.offset, event
