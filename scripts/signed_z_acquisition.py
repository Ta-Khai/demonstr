"""Script-only signed calibrated Z capture. Does not alter app signal/QC behavior."""
from collections import Counter, deque
from datetime import datetime, timezone
import csv, hashlib, json, time, uuid, zipfile
from pathlib import Path
import numpy as np
import serial
from app.protocol import Decoder, Clock
from app.sensor import SignalProcessor
from app.windowing import Windows
from app.session import write_json


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()


class SignedZ:
    def __init__(self,profile,device):
        # Reuse the existing strict baseline/calibration checks, not its selected signal.
        SignalProcessor(profile,device)
        b=profile['baseline'];c=profile['calibration']
        if abs(b['unit_vector'][2])<.9:raise ValueError('Z is not near vertical; review mounting before using signed Z')
        self.offset=np.array(c['offset_g']);self.gain=np.array(c['gain'])
        self.mean_z=b['mean_g'][2];self.sign=float(np.sign(b['unit_vector'][2]))
        self.scale=device['raw_to_g'];self.limit=.99*device['range_g']
    def transform(self,xyz):
        a=np.asarray(xyz,dtype=float)
        if a.shape!=(3,):raise ValueError('Expected XYZ')
        finite=bool(np.isfinite(a).all())
        raw=np.rint(a/self.scale) if finite else np.array([np.nan]*3)
        impossible=not finite or bool(np.any((raw < -4096)|(raw > 4095)))
        corrected=(a-self.offset)*self.gain
        z=self.sign*(corrected[2]-self.mean_z)
        ranges=abs(a)>=self.limit
        return z,corrected,ranges,impossible or not bool(np.isfinite(corrected).all() and np.isfinite(z))


class ZWindows:
    def __init__(self):
        self.engine=Windows(1024,512,0,None)
        self.flags=deque(maxlen=1024)
    def boundary(self):
        self.flags.clear();return self.engine.boundary()
    def add(self,t,z,ranges,impossible):
        self.flags.append((bool(ranges[0]),bool(ranges[1]),bool(ranges[2]),bool(impossible)))
        window=self.engine.add(t,[z,0,0],bool(ranges[2]) or impossible)
        if window is None:return None
        f=np.array(self.flags,dtype=bool)
        counts=f.sum(axis=0);constant=bool(np.ptp(window.raw)==0)
        invalid=window.clipped or constant;warning=bool(counts[0] or counts[1])
        return {'window_id':window.id,'segment':window.segment,'start_sample':window.start_sample,
            'end_sample':window.end_sample,'t0_us':window.t0_us,'t1_us':window.t1_us,
            'status':'invalid_window' if invalid else 'candidate_z_xy_warning' if warning else 'candidate_z',
            'quality':{'range_x':bool(counts[0]),'range_y':bool(counts[1]),'range_z':bool(counts[2]),
                'range_samples_x':int(counts[0]),'range_samples_y':int(counts[1]),'range_samples_z':int(counts[2]),
                'impossible_raw_code_or_nonfinite':bool(counts[3]),'constant':constant,'xy_range_warning':warning},
            'training_admitted':False,'feature_generated':False,'prediction':None}


def capture(args,destination,device,profile,dataset,ports,setup):
    root=Path(__file__).resolve().parents[1];processor=SignedZ(profile,device)
    identifier=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8]
    folder=destination/'recordings'/identifier;folder.mkdir(parents=True,exist_ok=False)
    decoder=Decoder(device);clock=Clock(device);windows=ZWindows();counts=Counter();ranges_count=np.zeros(3,dtype=int)
    previous_status=None;startup_verified=False;sample_count=0;error=None;last_data=time.monotonic()
    source_profile=dict(profile,mode='script_signed_z',axis='z')
    source_profile['formula']='sign(baseline.unit_vector[2]) * (corrected_z_g - baseline.mean_g[2])'
    source_profile['app_compatibility']='Script-only mode: app replay integration not implemented. Use raw XYZ for independent reprocessing.'
    metadata={'schema_version':2,'id':identifier,'started_utc':now(),'mode':'serial','source':device['port'],
        'device':device,'signal_profile':source_profile,'signal_units':{'nominal_xyz':'g; decoder scale once',
            'corrected_xyz':'g; offset/gain once','selected':'signed calibrated Z residual, g'},
        'experimental_enabled':False,'model':None,'feature_config':None,'dataset':dict(dataset,batch_id=args.batch_id,
            signal_selection='signed_calibrated_z_residual',condition_id=setup['condition_id'],
            support=setup['support'],installation_group=f'{args.batch_id}|{args.mount}',
            feature_scope='No feature transform, model or training invoked; raw and signed Z capture only'),
        'specimen':{'true_label':args.label,'specimen_id':args.specimen_id,'mounting_id':args.mount,
            'run_id':args.run_id,'fault_method_size':dataset['fault_method_size'],'evaluation_split':'UNASSIGNED'},
        'automation':{'operator_confirmed_state':args.state,'duration_requested_s':args.seconds,
            'baseline_path':str(setup['baseline_path']),'ports':ports},
        'qc_policy':{'version':'script_signed_z_v1','range_threshold_fraction':.99,
            'reject':'Z range, constant signal, impossible full-resolution raw code outside [-4096,4095], nonfinite',
            'warning':'X/Y near range preserved; warning is not fully-valid sensor data',
            'boundaries':'CRC/framing, sequence, clock gap/reset/duplicate, firmware flags/startup, status risk counters',
            'training_admission':'Not automatic. Offline guard +/-1023 around errors and Z/impossible-code rows; quarantine full status intervals; keep XY warning.',
            'no_repair':'No clipping substitution, interpolation, XYZ deletion or per-sample axis switching'},
        'software':{'engine':'script only; app source unchanged','script_sha256':sha(__file__),
            'cli_sha256':sha(root/'scripts/capture_mount_session.py')},'device_reports':[]}
    write_json(folder/'session.json',metadata)
    def boundary(reason,event_file,detail=None):
        closed=windows.boundary()
        event_file.write(json.dumps({'utc':now(),'kind':'boundary','reason':reason,'detail':detail,
            'after_sample':sample_count,'closed_segment':closed})+'\n')
    start=time.monotonic();print('SIGNED_Z_CAPTURE_START',identifier,folder,flush=True)
    try:
        with (folder/'raw.stream').open('wb') as raw,(folder/'signals.csv').open('w',newline='',encoding='utf-8') as signal_file,(folder/'events.jsonl').open('w',encoding='utf-8') as event_file,(folder/'windows.jsonl').open('w',encoding='utf-8') as window_file:
            writer=csv.writer(signal_file);writer.writerow(['sample','t_us','seq','nominal_x_g','nominal_y_g','nominal_z_g',
                'corrected_x_g','corrected_y_g','corrected_z_g','selected_g','clipped_xyz','range_x','range_y','range_z',
                'impossible_raw_code_or_nonfinite','xy_range_warning','z_calibrated_g','z_signed_residual_g'])
            def consume(items):
                nonlocal previous_status,startup_verified,sample_count,last_data
                for kind,v in items:
                    counts[kind]+=1
                    if kind!='sample':
                        event_file.write(json.dumps({'utc':now(),'kind':kind,'detail':v,'after_sample':sample_count})+'\n')
                    if kind=='invalid':boundary(str(v),event_file)
                    elif kind=='startup':
                        if v.get('ok') is not True or v.get('devid')!=229 or v.get('scale_g')!=device['raw_to_g'] or v.get('odr_hz')!=device['declared_odr_hz']:
                            raise ValueError('Startup/profile mismatch')
                        startup_verified=True;metadata['device_reports'].append(v);boundary('startup',event_file)
                    elif kind=='status':
                        metadata['last_device_status']=v
                        if previous_status is not None:
                            changed=[k for k in ('overrun_observations','queue_drops','fifo_risk_observations') if v.get(k,0)!=previous_status.get(k,0)]
                            if changed:counts['status_counter_change']+=1;boundary('status_counter_change',event_file,{'counters':changed,'previous':previous_status,'current':v})
                        previous_status=v
                    elif kind=='sample':
                        t,issue=clock.accept(v)
                        if issue and issue!='wrap':counts[issue]+=1;boundary(issue,event_file,{'seq':v.seq,'flags':v.flags})
                        if v.flags:continue
                        if not startup_verified:raise ValueError('No verified startup before samples')
                        z,corrected,range_flags,impossible=processor.transform(v.xyz)
                        last_data=time.monotonic();sample_count+=1;ranges_count[:]+=range_flags
                        counts['impossible_raw_rows']+=int(impossible)
                        writer.writerow([sample_count,t,v.seq,*v.xyz,*corrected,z,int(range_flags.any()),
                            *map(int,range_flags),int(impossible),int(range_flags[:2].any()),corrected[2],z])
                        if impossible:
                            boundary('impossible_raw_code_or_nonfinite',event_file,{'sample':sample_count});continue
                        row=windows.add(t,z,range_flags,impossible)
                        if row:
                            row['start_sample']=sample_count-1023;row['end_sample']=sample_count
                            row['sample_index_scope']='1-based signals.csv row; not raw flagged-frame index'
                            counts[row['status']]+=1;window_file.write(json.dumps(row,allow_nan=False)+'\n')
                signal_file.flush();event_file.flush();window_file.flush()
            with serial.Serial(device['port'],device['baud'],timeout=.2) as port:
                start=time.monotonic();last_data=start
                while time.monotonic()-start<args.seconds:
                    data=port.read(max(1,min(port.in_waiting,8192)));raw.write(data)
                    consume(decoder.feed(data))
                    if time.monotonic()-last_data>device['timeout_s']:raise TimeoutError('No valid sensor data before timeout')
                consume(decoder.feed(b'',final=True))
            boundary('stop',event_file)
    except Exception as exc:error=str(exc)
    metadata['finished_utc']=now();metadata['raw_sha256']=sha(folder/'raw.stream')
    metadata['decoder_final_tail']=decoder.final_tail
    metadata['summary']={'elapsed_s':time.monotonic()-start,'counts':dict(counts),'stored_sample_rows':sample_count,
        'range_rows_by_axis':dict(zip('xyz',map(int,ranges_count))),'error':error,'input_end_reason':'error' if error else 'stop',
        'completion_state':'Error' if error else 'Stopped','training_started':False,'training_admitted':False}
    write_json(folder/'session.json',metadata)
    output=destination/(identifier+'.zip')
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(folder.iterdir()):
            if file.is_file():z.write(file,identifier+'/'+file.name)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:raise ValueError('Export CRC failure')
    record={'record_type':'capture','label':args.label,'bearing_id':args.specimen_id,'batch_id':args.batch_id,
        'installation_id':args.mount,'installation_group':f'{args.batch_id}|{args.mount}','run_id':args.run_id,
        'session_id':identifier,'zip':str(output),'zip_sha256':sha(output),'signal_selection':'signed_calibrated_z_residual',
        'qc_status':'CAPTURED_PENDING_OFFLINE_QC; preserve XY warnings; not admitted to training','summary':metadata['summary']}
    with (root/'recordings/rig_dataset/training_dataset/capture_index.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
    print('SIGNED_Z_CAPTURE_FINISHED',json.dumps({'zip':str(output),'summary':metadata['summary']},ensure_ascii=False),flush=True)
    if error:raise RuntimeError(error)
    return output
