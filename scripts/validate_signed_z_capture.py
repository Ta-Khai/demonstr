"""Focused offline checks for the CLI-only Z signal and quality decisions."""
from pathlib import Path
from collections import Counter
import hashlib,json,zipfile
import numpy as np
from scripts.signed_z_acquisition import SignedZ,ZWindows
from app.protocol import Decoder,Clock
from app.config import load_json

ROOT=Path(__file__).resolve().parents[1]
setup=load_json(ROOT/'recordings/rig_dataset/training_dataset/IR/IR01/S01/sensor_setup_after_shaft_fix.json')
b=load_json(setup['baseline_path']);c=load_json(setup['calibration_path']);device=b['device']
profile={'mode':'vertical','axis':'x','calibration':c,'baseline':b,'mounting_id':b['mounting_id'],'mounting_confirmed':True}
signal=SignedZ(profile,device)
checks=[]
nominal=np.array([.1,.2,-.8]);z,corr,flags,invalid=signal.transform(nominal)
expected=np.sign(b['unit_vector'][2])*((nominal[2]-c['offset_g'][2])*c['gain'][2]-b['mean_g'][2])
assert abs(z-expected)<1e-12 and not invalid
checks.append('Z formula, calibration once, baseline subtraction and sign')
_,_,flags,invalid=signal.transform([0,4094*.0039,-.85]);assert flags[1] and not flags[2] and not invalid
checks.append('Y near range is flagged, not discarded or substituted')
_,_,flags,invalid=signal.transform([0,0,-4096*.0039]);assert flags[2] and not invalid
_,_,_,invalid=signal.transform([5000*.0039,0,-.85]);assert invalid
checks.append('Z near range distinguished from impossible raw codes on any axis')
for flag,expected_status,impossible in [([False,True,False],'candidate_z_xy_warning',False),
    ([False,False,False],'candidate_z',False),([False,False,True],'invalid_window',False),
    ([True,False,False],'invalid_window',True)]:
    windows=ZWindows();r=None
    for i in range(1024):r=windows.add(i*309,np.sin(i*.1),flag,impossible)
    assert r['status']==expected_status and not r['training_admitted'] and r['prediction'] is None
checks.append('Window quality: clean candidate, XY warning, Z reject, impossible-code reject; no prediction/training')
windows=ZWindows()
for i in range(512):assert windows.add(i*309,np.sin(i*.1),[False,False,False],False) is None
windows.boundary()
for i in range(512):assert windows.add(i*309,np.sin(i*.1),[False,False,False],False) is None
checks.append('No window bridges acquisition boundary')
p=ROOT/'recordings/rig_dataset/training_dataset/IR/IR01/S01/R01_retry01/20261218T091157Z_1ea1c579.zip'
source_hash=hashlib.sha256(p.read_bytes()).hexdigest()
with zipfile.ZipFile(p) as archive:raw=archive.read(next(n for n in archive.namelist() if n.endswith('/raw.stream')))
results=[]
for chunk in (4096,23):
    decoder=Decoder(device);clock=Clock(device);windows=ZWindows();counts=Counter();sample_count=0
    def consume(items):
        global sample_count
        for kind,value in items:
            if kind in ('invalid','startup'):windows.boundary()
            if kind!='sample':continue
            t,issue=clock.accept(value)
            if issue and issue!='wrap':windows.boundary()
            if value.flags:continue
            sample_count+=1
            z,corrected,flags,invalid=signal.transform(value.xyz)
            if invalid:windows.boundary();continue
            row=windows.add(t,z,flags,invalid)
            if row:counts[row['status']]+=1
    for offset in range(0,len(raw),chunk):consume(decoder.feed(raw[offset:offset+chunk]))
    consume(decoder.feed(b'',final=True));results.append({'chunk':chunk,'samples':sample_count,'windows':dict(counts)})
    assert sample_count==194105 and counts==Counter(candidate_z_xy_warning=376)
    print('REPLAY_PASS',results[-1],flush=True)
assert hashlib.sha256(p.read_bytes()).hexdigest()==source_hash
checks.append('Real IR replay: chunks 4096/23 identical, 376 warning windows, 194105 samples; source unchanged')
out=ROOT/'outputs/rig_dataset/SIGNED_Z_SCRIPT_VALIDATION'
before=load_json(out/'app_hashes_before.json')
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in before.items())
checks.append('All 25 app source hashes unchanged')
(out/'validation.json').write_text(json.dumps({'passed':checks,'replay':results,'serial_opened':False,'training_started':False},indent=2),encoding='utf-8')
print('ALL_CHECKS_PASS',len(checks),flush=True)
