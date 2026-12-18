"""Read-only verification of the script-only signed-Z capture format."""
from pathlib import Path
import argparse,collections,csv,hashlib,io,json,zipfile
import numpy as np
from app.protocol import Decoder,Clock
from app.sensor import SignalProcessor


def audit(path):
    path=Path(path);source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        def read(name):return archive.read(next(n for n in archive.namelist() if n.endswith('/'+name)))
        meta=json.loads(read('session.json'));raw=read('raw.stream')
        data=np.loadtxt(io.BytesIO(read('signals.csv')),delimiter=',',skiprows=1,ndmin=2)
        windows=[json.loads(l) for l in read('windows.jsonl').splitlines()]
        events=[json.loads(l) for l in read('events.jsonl').splitlines()]
    assert meta['signal_profile']['mode']=='script_signed_z'
    assert meta['dataset']['signal_selection']=='signed_calibrated_z_residual'
    assert not meta['experimental_enabled'] and meta['model'] is None
    assert hashlib.sha256(raw).hexdigest()==meta['raw_sha256']
    profile=dict(meta['signal_profile'],mode='vertical',axis='x')
    SignalProcessor(profile,meta['device'])
    decoder=Decoder(meta['device']);clock=Clock(meta['device']);decoded=[];faults=[];invalid=collections.Counter();flag_counts=collections.Counter()
    def consume(items):
        for kind,value in items:
            if kind=='invalid':invalid[str(value)]+=1
            if kind=='sample':
                t,issue=clock.accept(value);flag_counts[value.flags]+=1
                if issue and issue not in ('wrap','device_error_flags'):faults.append({'after_row':len(decoded),'reason':issue,'seq':value.seq})
                if not value.flags:decoded.append((t,value.seq,*value.xyz))
    for offset in range(0,len(raw),4096):consume(decoder.feed(raw[offset:offset+4096]))
    consume(decoder.feed(b'',final=True))
    assert data.shape[1]==18 and len(decoded)==len(data)
    assert np.allclose(np.asarray(decoded),data[:,1:6],rtol=0,atol=1e-12)
    assert np.array_equal(data[:,0],np.arange(1,len(data)+1))
    c=profile['calibration'];b=profile['baseline']
    corrected=(data[:,3:6]-np.array(c['offset_g']))*np.array(c['gain'])
    expected=np.sign(b['unit_vector'][2])*(corrected[:,2]-b['mean_g'][2])
    assert np.allclose(corrected,data[:,6:9],rtol=0,atol=1e-12)
    assert np.allclose(expected,data[:,9],rtol=0,atol=1e-12)
    assert np.array_equal(data[:,16],data[:,8]) and np.array_equal(data[:,17],data[:,9])
    ranges=abs(data[:,3:6])>=meta['device']['range_g']*.99
    assert np.array_equal(ranges,data[:,11:14].astype(bool))
    assert np.array_equal(ranges.any(axis=1),data[:,10].astype(bool))
    assert np.array_equal(ranges[:,:2].any(axis=1),data[:,15].astype(bool))
    code=np.rint(data[:,3:6]/meta['device']['raw_to_g'])
    impossible=np.any((code < -4096)|(code > 4095),axis=1)|~np.isfinite(data).all(axis=1)
    assert np.array_equal(impossible,data[:,14].astype(bool))
    for w in windows:
        lo=w['start_sample']-1;hi=w['end_sample'];assert hi-lo==1024
        assert np.all(np.diff(data[lo:hi,2])==1)
        assert np.all((np.diff(data[lo:hi,1])>0)&(np.diff(data[lo:hi,1])<=meta['device']['gap_us']))
        rr=ranges[lo:hi];q=w['quality']
        for i,axis in enumerate('xyz'):
            assert bool(q['range_'+axis])==bool(rr[:,i].any())
            assert q['range_samples_'+axis]==int(rr[:,i].sum())
        warn=bool(rr[:,:2].any());bad=bool(rr[:,2].any() or impossible[lo:hi].any() or np.ptp(data[lo:hi,9])==0)
        assert w['status']==('invalid_window' if bad else 'candidate_z_xy_warning' if warn else 'candidate_z')
        assert w['training_admitted'] is False and w['prediction'] is None
    mid_invalid=[e for e in events if e.get('kind')=='invalid' and e.get('after_sample',0)>0 and not(e.get('detail')=='Truncated final binary frame' and decoder.final_tail and meta['summary']['input_end_reason']=='stop')]
    valid_values=expected[~impossible]
    result={'source_zip':str(path.resolve()),'source_zip_sha256':source_hash,'label':meta['dataset']['class_label'],
        'batch_id':meta['dataset']['batch_id'],'bearing':meta['dataset']['physical_bearing_id'],
        'installation':meta['dataset']['installation_id'],'run':meta['dataset']['run_id'],
        'baseline_id':b['mounting_id'],'baseline_path':meta['automation']['baseline_path'],
        'integrity':{'zip_crc':True,'raw_hash':True,'raw_matches_csv':True,'calibration_and_signed_Z':True,'per_axis_flags':True,'window_quality_and_continuity':True},
        'rows':len(data),'range_rows':dict(zip('xyz',map(int,ranges.sum(axis=0)))),
        'impossible_raw_rows':int(impossible.sum()),'sequence_clock_faults':faults,'midstream_invalid_events':mid_invalid,
        'decoded_invalid_counts':dict(invalid),'raw_flag_counts':dict(flag_counts),
        'window_counts':dict(collections.Counter(w['status'] for w in windows)),
        'signed_z':{'mean_g':float(expected.mean()),'ac_rms_g':float(expected.std()),'min_g':float(expected.min()),'max_g':float(expected.max())},
        'signed_z_excluding_impossible_rows':{'samples':len(valid_values),'mean_g':float(valid_values.mean()),
            'ac_rms_g':float(valid_values.std()),'min_g':float(valid_values.min()),'max_g':float(valid_values.max()),
            'scope':'Excludes impossible/nonfinite rows only; transport/range guards not yet applied; not training data'},
        'scope':'Capture verification only. Window guards/status quarantine require offline preparation; XY warnings retained. Not admitted to training.'}
    assert hashlib.sha256(path.read_bytes()).hexdigest()==source_hash
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('zip');parser.add_argument('--output',required=True);args=parser.parse_args()
    result=audit(args.zip);out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
