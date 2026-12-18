"""No UI/features/model: raw serial plus read trace and observable Win32 CE flags.

Run with the workspace venv, -m scripts.minimal_serial_capture --port COM6.
No device writes/intentional reset. Opening the port uses pySerial defaults,
which can reset an ESP32 through the board DTR/RTS circuit, as in the app.
"""
import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def capture_loop(port, out, seconds, ce_events, clock=time.perf_counter):
    """Save immutable returned bytes before any offline interpretation."""
    began = clock()
    total = reads = 0
    digest = hashlib.sha256()
    error = None
    with (out/'raw.stream').open('xb') as raw, (out/'reads.jsonl').open('x', encoding='utf-8') as trace:
        try:
            while clock()-began < seconds:
                t0 = clock()
                block = port.read(4096)
                t1 = clock()
                row = {'read': reads, 'offset': total, 'length': len(block),
                       'start_s': t0-began, 'end_s': t1-began,
                       'sha256': hashlib.sha256(block).hexdigest(),
                       'comm_error_calls': list(ce_events)}
                ce_events.clear()
                raw.write(block)
                trace.write(json.dumps(row)+'\n')
                digest.update(block)
                total += len(block)
                reads += 1
                if reads % 100 == 0:
                    raw.flush()
                    trace.flush()
        except (Exception, KeyboardInterrupt) as exc:
            error = f'{type(exc).__name__}: {exc}'
    return {'bytes': total, 'reads': reads, 'sha256': digest.hexdigest(),
            'elapsed_s': clock()-began, 'error': error}


def audit(out):
    # Imported only after port is closed. No preprocessing runs during capture.
    from scripts.serial_evidence import direct_scan, transitions
    raw = (out/'raw.stream').read_bytes()
    candidates = direct_scan(raw)
    valid = [c for c in candidates if c['crc_ok']]
    gaps = transitions(valid)
    reports = []
    for line in raw.split(b'\n'):
        start = line.rfind(b'#BD2 ')
        if start >= 0:
            try:
                reports.append(json.loads(line[start+5:]))
            except (ValueError, UnicodeError):
                pass
    ce = Counter()
    read_count = bytes_total = 0
    for line in (out/'reads.jsonl').read_text().splitlines():
        r = json.loads(line)
        assert r['offset'] == bytes_total
        block = raw[r['offset']:r['offset']+r['length']]
        assert len(block) == r['length']
        assert hashlib.sha256(block).hexdigest() == r['sha256']
        bytes_total += r['length']
        read_count += 1
        for call in r['comm_error_calls']:
            if call.get('flags'):
                ce[str(call['flags'])] += 1
    assert bytes_total == len(raw)
    result = {'raw_bytes':len(raw), 'read_trace_hashes_match': True,
              'reads':read_count, 'crc_valid_frames':len(valid),
              'crc_bad_candidates':sum(not c['crc_ok'] for c in candidates),
              'sequence_discontinuities':gaps,
              'flag_counts':dict(Counter(c['flags'] for c in valid)),
              'nonzero_CE_observations':dict(ce), 'device_reports':reports,
              'limits':'No independent UART probe. CE absence does not prove clean wire. '
                       'Fixed4096 read scheduling differs from the UI reader. No sensor loss/calibration claim.'}
    save_json(out/'audit.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', default='COM6')
    p.add_argument('--seconds', type=float, default=120)
    a = p.parse_args()
    if not 0 < a.seconds <= 3600:
        p.error('seconds must be >0 and <=3600')
    import serial
    from serial import win32
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = root/'recordings'/'diagnostics'/f'minimal_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    events = []
    native = win32.ClearCommError

    def observed(handle, flags, stat):
        ok = native(handle, flags, stat)
        # Observe the same CE call made inside pySerial.read; don't add another
        # clearing call that could consume CE flags before the backend sees them.
        if ok:
            bits = ctypes.cast(flags, ctypes.POINTER(win32.DWORD)).contents.value
            queued = ctypes.cast(stat, ctypes.POINTER(win32.COMSTAT)).contents.cbInQue
            events.append({'ok':True,'flags':bits,'cbInQue':queued})
        return ok

    meta = {'port':a.port,'baud':921600,'duration_requested_s':a.seconds,
            'read_size':4096,'timeout_s':.05,'device_write':False,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Minimal Windows raw capture, no UI/features/model; user instructed motor off',
            'CE_bits':{'1':'RXOVER','2':'OVERRUN','4':'RXPARITY','8':'FRAME','16':'BREAK'}}
    save_json(out/'capture.json', meta)
    print(f'Capturing {a.port} for {a.seconds}s -> {out}', flush=True)
    win32.ClearCommError = observed
    try:
        with serial.Serial(a.port,921600,timeout=.05) as port:
            result = capture_loop(port,out,a.seconds,events)
    except Exception as exc:
        result = {'error':f'{type(exc).__name__}: {exc}'}
    finally:
        win32.ClearCommError = native
    meta.update(result)
    save_json(out/'capture.json',meta)
    if 'bytes' in result:
        checked = audit(out)
        print(json.dumps({k:v for k,v in checked.items() if k!='device_reports'},indent=2))
    print(f'Output: {out}',flush=True)
    return 1 if result.get('error') else 0


if __name__ == '__main__':
    raise SystemExit(main())
