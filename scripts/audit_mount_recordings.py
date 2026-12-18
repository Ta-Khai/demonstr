"""Read-only audit of exported mounting-repeatability sessions; writes a separate report."""
from pathlib import Path
import argparse, collections, hashlib, io, json, zipfile
import numpy as np
from app.protocol import Decoder


def audit(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None, 'ZIP CRC failure'
        def read(name):
            return z.read(next(n for n in z.namelist() if n.endswith('/'+name)))
        s = json.loads(read('session.json'))
        raw = read('raw.stream')
        a = np.loadtxt(io.BytesIO(read('signals.csv')), delimiter=',', skiprows=1, ndmin=2)
        events = [json.loads(l) for l in read('events.jsonl').splitlines()]
        windows = [json.loads(l) for l in read('windows.jsonl').splitlines()]
    decoder = Decoder(s['device'])
    kinds = collections.Counter(); invalid = collections.Counter(); flags = collections.Counter()
    sequences = []; previous = None; samples = []
    def consume(items):
        nonlocal previous
        for kind, value in items:
            kinds[kind] += 1
            if kind == 'invalid': invalid[str(value)] += 1
            if kind != 'sample': continue
            flags[value.flags] += 1
            if previous is not None and value.seq != (previous+1) % 2**32:
                sequences.append([previous, value.seq])
            previous = value.seq
            if not value.flags: samples.append((value.t_us, value.seq, *value.xyz))
    for offset in range(0, len(raw), 4096): consume(decoder.feed(raw[offset:offset+4096]))
    consume(decoder.feed(b'', final=True))
    decoded = np.asarray(samples)
    profile = s['signal_profile']; baseline = profile['baseline']; calibration = profile['calibration']
    corrected = (a[:,3:6]-np.asarray(calibration['offset_g'])) * np.asarray(calibration['gain'])
    selected = (corrected-np.asarray(baseline['mean_g'])) @ np.asarray(baseline['unit_vector'])
    v = a[:,9]; fs = s['device']['declared_odr_hz']
    blocks = []
    for start in range(0, len(v)-4096+1, 4096):
        b = v[start:start+4096]; blocks.append(abs(np.fft.rfft((b-b.mean())*np.hanning(len(b))))**2)
    power = np.mean(blocks, axis=0); frequency = np.fft.rfftfreq(4096, 1/fs)
    peaks = np.argsort(power[1:])[-5:][::-1]+1
    sections = []
    for b in np.array_split(v, 6):
        sections.append({'mean_g':float(b.mean()), 'ac_rms_g':float(b.std()), 'peak_abs_g':float(abs(b).max())})
    return {'file':str(path), 'session_id':s['id'], 'specimen':s['specimen'],
        'duration_wall_s':s['summary']['elapsed_s'], 'rows':len(a),
        'raw_hash_matches':hashlib.sha256(raw).hexdigest()==s['raw_sha256'],
        'raw_vs_csv_rows_match':decoded.shape[0]==a.shape[0],
        'raw_vs_csv_values_match':bool(decoded.shape[0]==a.shape[0] and np.allclose(decoded, a[:,1:6],rtol=0,atol=1e-12)),
        'recomputed_corrected_max_error_g':float(abs(corrected-a[:,6:9]).max()),
        'recomputed_vertical_max_error_g':float(abs(selected-v).max()),
        'decoded_kinds':dict(kinds), 'decoded_invalid':dict(invalid), 'flag_counts':dict(flags),
        'sequence_discontinuities':sequences, 'stop_tail':decoder.final_tail,
        'qc':s['summary']['qc_context'], 'window_status':dict(collections.Counter(w['status'] for w in windows)),
        'experimental_enabled':s['experimental_enabled'], 'signal_mode':profile['mode'],
        'baseline':baseline, 'clipped_rows':int(a[:,10].sum()),
        'axis_ac_rms_g':dict(zip('xyz',map(float,a[:,6:9].std(axis=0)))),
        'vertical':{'mean_g':float(v.mean()), 'ac_rms_g':float(v.std()),'peak_abs_g':float(abs(v).max()),
            'abs_p99_g':float(np.percentile(abs(v),99)), 'six_sections':sections},
        'spectral_peaks_nominal_hz':list(map(float,frequency[peaks])),
        'frequency_scope':'FFT by sample index at DECLARED ODR; not verified physical sample rate or RPM',
        'event_kinds':dict(collections.Counter(e['kind'] for e in events))}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('folder'); parser.add_argument('--output',required=True)
    args=parser.parse_args(); reports=[audit(p) for p in sorted(Path(args.folder).glob('*.zip'))]
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    for r in reports:
        print(json.dumps({k:r[k] for k in ['session_id','rows','raw_hash_matches','raw_vs_csv_values_match',
            'recomputed_vertical_max_error_g','sequence_discontinuities','clipped_rows','window_status',
            'vertical','spectral_peaks_nominal_hz']},ensure_ascii=False))
