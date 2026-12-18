"""Read-only serial diagnostic after an explicitly authorized firmware flash.

Resets EN through RTS when --reset is requested; never writes flash.
"""
import argparse
import collections
import json
from pathlib import Path
import sys
import time
import serial

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.protocol import Decoder

p = argparse.ArgumentParser()
p.add_argument('--port', default='COM6')
p.add_argument('--seconds', type=float, default=10)
p.add_argument('--reset', action='store_true')
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
profile = json.loads((root/'configs/device/bd_binary_v2.json').read_text())
decoder = Decoder(profile)
counts = collections.Counter()
reports = []
invalid = collections.Counter()
flags = collections.Counter()
first = last = prev = None
seq_gaps = 0
s = serial.Serial(port=None, baudrate=921600, timeout=.1)
s.dtr = False
s.rts = False
s.port = a.port
try:
    s.open()
    if a.reset:
        s.rts = True
        time.sleep(.15)
        s.reset_input_buffer()
        s.rts = False
    began = time.perf_counter()
    with (out/'startup_capture.stream').open('wb') as f:
        while time.perf_counter()-began < a.seconds:
            data = s.read(max(1, s.in_waiting))
            f.write(data)
            for kind, v in decoder.feed(data):
                counts[kind] += 1
                if kind in ('startup', 'status'):
                    reports.append(v)
                elif kind == 'invalid':
                    invalid[str(v)] += 1
                elif kind == 'sample':
                    flags[v.flags] += 1
                    if first is None:
                        first = {'seq':v.seq, 'read_us':v.t_us, 'xyz_g':v.xyz}
                    if prev is not None and v.seq != (prev+1) % 2**32:
                        seq_gaps += 1
                    prev = v.seq
                    last = {'seq':v.seq, 'read_us':v.t_us, 'xyz_g':v.xyz}
    result = {'scope':'Serial startup/transport only; motor state and calibration unconfirmed',
              'port':a.port, 'seconds':time.perf_counter()-began,
              'counts':dict(counts), 'invalid_reasons':dict(invalid),
              'flags':dict(flags), 'sequence_gap_events':seq_gaps,
              'first_sample':first, 'last_sample':last, 'reports':reports,
              'partial_trailing_bytes':len(decoder.buf)}
    (out/'startup_report.json').write_text(json.dumps(result, indent=2),encoding='utf-8')
    print(json.dumps(result, indent=2))
finally:
    if s.is_open:
        s.close()
