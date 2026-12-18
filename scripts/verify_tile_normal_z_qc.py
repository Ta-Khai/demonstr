"""Verify offline exports against immutable original captures and capture audits."""
from pathlib import Path
import csv, hashlib, io, json, zipfile
import numpy as np
from scripts.compare_vertical_z_offline import dilate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/rig_dataset/training_dataset/tile_z_v1/Normal_N01_QC_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    summary=json.loads((OUT/'SUMMARY.json').read_text())
    verified=segments=windows=warned=0
    assert {(r['installation'],r['run']) for r in summary['runs']}=={(f'S{s:02d}',f'R{r:02d}') for s in range(1,6) for r in (1,2)}
    for run in summary['runs']:
        path=ROOT/run['source_zip'];audit=ROOT/'outputs/rig_dataset/training_dataset/tile_z_v1/Normal/N01'/run['installation']/(run['run']+'_audit.json')
        assert sha(path)==run['source_zip_sha256']==json.loads(audit.read_text())['source_zip_sha256']
        with zipfile.ZipFile(path) as z:
            def read(name):return z.read(next(n for n in z.namelist() if n.endswith('/'+name)))
            a=np.loadtxt(io.BytesIO(read('signals.csv')),delimiter=',',skiprows=1)
            assert hashlib.sha256(read('raw.stream')).hexdigest()==run['raw_sha256']
        folder=OUT/run['installation']/run['run']
        with np.load(folder/'qc_masks.npz') as masks:
            exclusion=masks['exclusion_bitmask'];warning=masks['xy_warning_bitmask']
        near=abs(a[:,3:6])>=15.84
        expected=dilate(near[:,0],len(a)).astype(np.uint8)|(dilate(near[:,1],len(a)).astype(np.uint8)<<1)
        assert np.array_equal(warning,expected)
        cache={}
        for i,segment in enumerate(run['segments'],1):
            file=OUT/segment['file'];assert sha(file)==segment['sha256']
            with np.load(file) as z: b={k:z[k] for k in z.files}
            ids=b['source_row0'];assert np.all(np.diff(ids)==1) and not exclusion[ids].any()
            assert np.array_equal(b['signed_z_g'],a[ids,9])
            assert np.array_equal(b['nominal_xyz_g'],a[ids,3:6])
            assert np.array_equal(b['corrected_xyz_g'],a[ids,6:9])
            assert np.array_equal(b['z_calibrated_g'],a[ids,8])
            assert np.array_equal(b['range_xyz'],near[ids]) and not near[ids,2].any()
            assert np.array_equal(b['xy_warning_with_guard'],warning[ids])
            assert np.all(np.diff(b['sequence'].astype(np.int64))==1)
            cache[i]=b;verified+=len(ids);segments+=1
        with (folder/'windows.csv').open(newline='') as f:
            for w in csv.DictReader(f):
                b=cache[int(w['segment'])];lo=int(w['offset_in_segment']);hi=lo+1024
                assert len(b['signed_z_g'][lo:hi])==1024
                assert b['source_row0'][lo]==int(w['source_start_row0'])
                assert int(w['source_stop_row0_exclusive'])==int(w['source_start_row0'])+1024
                warn=bool(b['xy_warning_with_guard'][lo:hi].any())
                assert warn==bool(int(w['xy_warning_with_guard']))
                assert w['label']=='Normal' and w['bearing']=='N01' and w['split']=='UNASSIGNED' and w['training_admitted']=='False'
                windows+=1;warned+=warn
        assert sha(path)==run['source_zip_sha256']
    t=summary['totals']
    assert verified==t['retained_samples'] and windows==t['windows_1024_stride512'] and warned==t['windows_with_xy_warning']
    result=dict(original_zip_hashes_match_capture_audits=10,raw_hashes_verified=10,
        exported_segments_compared_to_source_csv=segments,samples_verified_exact=verified,
        windows_verified_inside_one_segment=windows,xy_warning_windows_verified=warned,
        training_started=False,source_data_modified=False,splits_assigned=False)
    (OUT/'VERIFICATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    hashes={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='SHA256.json'}
    (OUT/'SHA256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
