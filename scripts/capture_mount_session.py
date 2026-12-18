"""Timed capture: legacy app engine or explicit script-only signed-Z acquisition."""
from pathlib import Path
import argparse, json, time, zipfile
import torch
from serial.tools import list_ports
from app.config import load_json, digest
from app.session import Session, write_json
from app.sensor import SignalProcessor


def dataset_metadata(label, bearing, mounting, run, setup):
    if label not in ('Normal','IR','OR'):
        raise ValueError('Explicit dataset label Normal/IR/OR required')
    expected_prefix={'Normal':'N','IR':'IR','OR':'OR'}[label]
    if not bearing or not bearing.startswith(expected_prefix) or not bearing[len(expected_prefix):].isdigit():
        raise ValueError('Bearing ID does not match dataset label')
    if not mounting.startswith(f'{label.upper()}_{bearing}_S'):
        raise ValueError('Mounting ID does not match label/bearing')
    if setup.get('class_label',label)!=label or setup.get('physical_bearing_id',bearing)!=bearing:
        raise ValueError('Setup label/bearing mismatch')
    return {'purpose':'official_rig_dataset','class_label':label,
        'physical_bearing_id':bearing,'installation_id':mounting,'run_id':run,
        'ground_truth_source':f'operator reports {label} bearing; no independent inspection',
        'fault_method_size':setup.get('fault_method_size','none reported by operator' if label=='Normal' else 'unknown; operator details pending'),
        'specimen_details':setup.get('specimen_details',{}),
        'mount_origin':setup.get('mount_origin','not recorded'),
        'feature_scope':'CWRU feature preview only; rig training preprocessing not yet selected',
        'split_policy':'Keep all windows from the same physical bearing/installation grouped; split before windowing'}


def main():
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('--mount',required=True)
    p.add_argument('--state',choices=['OFF','ON'],required=True)
    p.add_argument('--seconds',type=float,default=30)
    p.add_argument('--destination',required=True)
    p.add_argument('--dataset',action='store_true',help='Official dataset rather than mount-repeatability capture')
    p.add_argument('--label',choices=['Normal','IR','OR'],help='Explicit label required for official dataset')
    p.add_argument('--specimen-id',help='Physical bearing identifier; required for official dataset')
    p.add_argument('--run-id',help='Independent run identifier; required for official dataset')
    p.add_argument('--signal-mode',choices=['vertical','signed-z'],default='vertical')
    p.add_argument('--batch-id',help='Separate collection condition, required for signed-z')
    p.add_argument('--setup',default=r'C:\Users\vankh\AppData\Local\BearingDiagnostics\settings\sensor_setup.json')
    args=p.parse_args()
    if not 1<=args.seconds<=120: raise ValueError('Capture duration must be 1..120 seconds')
    root=Path(__file__).resolve().parents[1]
    destination=Path(args.destination).resolve()
    allowed=(root/('recordings/rig_dataset/training_dataset' if args.dataset else 'recordings/rig_dataset/mount_repeatability')).resolve()
    if args.batch_id:
        if not args.dataset or not args.batch_id.replace('_','').isalnum():raise ValueError('Invalid dataset batch ID')
        allowed=allowed/args.batch_id
    if not destination.is_relative_to(allowed):raise ValueError('Destination outside mounting dataset')
    if args.dataset and (not args.specimen_id or not args.run_id or args.state!='ON'):
        raise ValueError('Official dataset requires specimen ID, run ID and ON state')
    setup=load_json(args.setup); baseline=load_json(setup['baseline_path'])
    if args.signal_mode=='signed-z':
        if not args.dataset or not args.batch_id:raise ValueError('signed-z requires explicit dataset and batch ID')
        if setup.get('batch_id')!=args.batch_id or setup.get('signal_selection')!='signed_calibrated_z_residual':
            raise ValueError('Signed-Z setup/condition does not match requested capture')
    dataset=None
    if args.dataset:
        dataset=dataset_metadata(args.label,args.specimen_id,args.mount,args.run_id,setup)
        expected_folder=allowed/args.label/args.specimen_id/args.mount.rsplit('_',1)[1]/args.run_id
        if destination!=expected_folder:
            raise ValueError('Destination must match label/bearing/installation/run')
    if setup['mounting_id']!=args.mount or baseline['mounting_id']!=args.mount:
        raise ValueError('Baseline mounting ID mismatch')
    calibration=load_json(setup['calibration_path'])
    profile={'mode':'vertical','axis':'x','calibration':calibration,'baseline':baseline,
             'mounting_id':args.mount,'mounting_confirmed':True}
    device=load_json(root/'configs/device/bd_binary_v2.json')
    device['port']=baseline['device']['port']
    ports=[{'port':v.device,'description':v.description,'vid':v.vid,'pid':v.pid,'serial_number':v.serial_number} for v in list_ports.comports()]
    candidate=next((v for v in ports if v['port']==device['port']),None)
    if not candidate or candidate['vid']!=0x10c4:raise ValueError('Expected Silicon Labs ESP32 serial port not present')
    SignalProcessor(profile,device)
    if args.signal_mode=='signed-z':
        from .signed_z_acquisition import capture
        capture(args,destination,device,profile,dataset,ports,setup)
        return
    feature=load_json(root/'configs/model/selected/EXP0018.features.json')
    specimen={'true_label':'Normal','specimen_id':f'{args.mount}_{args.state}',
        'mounting':f'{args.mount}: PCB edge clamped under KP08 M4 head; no through-hole fastening',
        'rpm':'unknown','load_motor':f'motor {args.state}; low PWM setting fixed from M02; numeric PWM/RPM unmeasured',
        'fault_method_size':'none reported by operator','evaluation_split':'mount_repeatability_only'}
    if args.dataset:
        specimen.update(true_label=args.label,specimen_id=args.specimen_id,mounting_id=args.mount,run_id=args.run_id,
                        fault_method_size=dataset['fault_method_size'],
                        evaluation_split='unassigned_group_by_bearing_and_mount_before_windowing')
    session=Session(destination,device,feature,device['port'],mode='serial',model=None,
        experimental=False,specimen=specimen,signal_profile=profile,
        config_sources={'device':{'path':str(root/'configs/device/bd_binary_v2.json'),'sha256':digest(root/'configs/device/bd_binary_v2.json')},
                        'feature':{'path':str(root/'configs/model/selected/EXP0018.features.json'),'sha256':digest(root/'configs/model/selected/EXP0018.features.json')}})
    session.meta['automation']={'operator_confirmed_state':args.state,'duration_requested_s':args.seconds,
        'sensor_unchanged_confirmed_by_operator':True,'ports':ports,'baseline_path':setup['baseline_path']}
    if args.dataset:
        session.meta['dataset']=dataset
    write_json(session.path/'session.json',session.meta)
    print('CAPTURE_START',session.id,args.state,'baseline',baseline['mounting_id'],'path',session.path,flush=True)
    session.start();start=time.monotonic()
    try:
        while time.monotonic()-start<args.seconds and not session.input_done.is_set():time.sleep(.1)
    finally:
        session.stop()
    if not session.done.wait(30):raise TimeoutError('Session finalization pending; raw remains on disk')
    session.capture.join(5);session.processor.join(5)
    output=destination/(session.id+'.zip')
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(session.path.iterdir()):
            if file.is_file():z.write(file,session.id+'/'+file.name)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:raise ValueError('Export CRC failure')
    meta=load_json(session.path/'session.json')
    print('CAPTURE_FINISHED',json.dumps({'zip':str(output),'summary':meta['summary']},ensure_ascii=False),flush=True)
    if meta['summary'].get('error'):raise RuntimeError(meta['summary']['error'])


if __name__=='__main__':main()
