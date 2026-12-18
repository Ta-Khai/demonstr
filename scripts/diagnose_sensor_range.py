"""Short operator-authorized raw XYZ diagnostic, separate from training data."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, collections, csv, hashlib, json, time, uuid
import numpy as np
import serial
from serial.tools import list_ports
from app.config import load_json
from app.protocol import Decoder, Clock
from app.session import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',required=True)
    p.add_argument('--seconds',type=float,default=12)
    args=p.parse_args()
    if not 3<=args.seconds<=30:raise ValueError('Diagnostic duration must be 3..30 seconds')
    if not args.condition.replace('_','').isalnum():raise ValueError('Use ASCII identifier for condition')
    root=Path(__file__).resolve().parents[1]
    ports=[p for p in list_ports.comports() if p.vid==0x10c4]
    if len(ports)!=1:raise ValueError('Expected exactly one CP210x ESP32')
    dev=load_json(root/'configs/device/bd_binary_v2.json');dev['port']=ports[0].device
    folder=root/'recordings/diagnostics/ir_y_range'/(
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+args.condition+'_'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    meta={'purpose':'diagnostic_only_NOT_training','condition':args.condition,'duration_requested_s':args.seconds,
        'device':dev,'settling_seconds_for_summary':2,'reference':'IR01/S01; preserve baseline and dataset recordings',
        'timestamp_scope':'FIFO read time, not verified physical sensor sample time','training_started':False}
    write_json(folder/'capture.json',meta)
    decoder=Decoder(dev);clock=Clock(dev);rows=[];events=[];reports=[];kinds=collections.Counter();error=None
    def consume(items,elapsed):
        for kind,value in items:
            kinds[kind]+=1
            if kind=='sample':
                t,issue=clock.accept(value)
                if issue:events.append({'host_elapsed_s':elapsed,'kind':issue,'seq':value.seq,'flags':value.flags})
                rows.append((elapsed,value.t_us,value.seq,value.flags,*value.xyz))
            elif kind in ('startup','status'):reports.append({'host_elapsed_s':elapsed,'kind':kind,'report':value})
            elif kind=='invalid':events.append({'host_elapsed_s':elapsed,'kind':'invalid','reason':value})
    print('DIAGNOSTIC_START',folder,flush=True)
    start=time.monotonic()
    try:
        with serial.Serial(dev['port'],dev['baud'],timeout=.2) as port,(folder/'raw.stream').open('wb') as raw:
            while time.monotonic()-start<args.seconds:
                data=port.read(max(1,min(port.in_waiting,8192)));raw.write(data)
                consume(decoder.feed(data),time.monotonic()-start)
            consume(decoder.feed(b'',final=True),time.monotonic()-start)
    except Exception as exc:error=str(exc)
    finally:
        with (folder/'samples.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['host_elapsed_s','fifo_read_us','seq','flags','nominal_x_g','nominal_y_g','nominal_z_g']);w.writerows(rows)
        with (folder/'events.jsonl').open('w',encoding='utf-8') as f:
            for event in events:f.write(json.dumps(event)+'\n')
    a=np.asarray(rows,dtype=float);axis={}
    if len(a):
        a=a[(a[:,0]>=2)&(a[:,3]==0)]
    if len(a):
        for i,name in enumerate('xyz'):
            v=a[:,4+i];counts=np.rint(v/dev['raw_to_g']).astype(int)
            axis[name]={'samples':len(v),'mean_nominal_g':float(v.mean()),'ac_rms_g':float(v.std()),
                'min_nominal_g':float(v.min()),'max_nominal_g':float(v.max()),
                'near_range_rows':int((abs(v)>=.99*dev['range_g']).sum()),
                'raw_min':int(counts.min()),'raw_max':int(counts.max()),
                'raw_minus4096_count':int((counts==-4096).sum()),'raw_plus4094_count':int((counts==4094).sum())}
    summary={**meta,'elapsed_s':time.monotonic()-start,'decoded_counts':dict(kinds),'axis_after_settling':axis,
        'events':events,'device_reports':reports,'final_tail':decoder.final_tail,'error':error,
        'raw_sha256':hashlib.sha256((folder/'raw.stream').read_bytes()).hexdigest() if (folder/'raw.stream').exists() else None}
    write_json(folder/'summary.json',summary)
    print('DIAGNOSTIC_FINISHED',json.dumps({'folder':str(folder),'axis':axis,'error':error,'events':events},ensure_ascii=False),flush=True)
    if error or not len(a):raise RuntimeError(error or 'No unflagged samples after settling')


if __name__=='__main__':main()
