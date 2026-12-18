"""Operator-authorized motor-OFF baseline for a new tile_z_v1 installation."""
from pathlib import Path
import argparse, json
from serial.tools import list_ports
from app.baseline_capture import capture_baseline
from app.config import load_json
from app.sensor import SignalProcessor

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True,choices=['IR','OR','Normal'])
    p.add_argument('--bearing',required=True)
    p.add_argument('--installation',required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    parent=root/'recordings/rig_dataset/training_dataset/tile_z_v1'/args.label/args.bearing
    seed=parent/'S01/sensor_setup_automated.json'
    if seed.exists():
        setup=load_json(seed)
    elif args.label=='Normal' and args.bearing=='N01' and args.installation=='S01':
        setup=dict(calibration_path=str(root/'configs/sensor/six_pose_provisional.json'),
            class_label='Normal',physical_bearing_id='N01',batch_id='tile_z_v1',
            signal_selection='signed_calibrated_z_residual',condition_id='tiled_floor_low_pwm_v1',
            support='tiled floor; operator reported',fault_method_size='No intentional defect; operator reports Normal bearing',
            specimen_details=dict(rolling_elements=7,fault_location='none reported',creation_method='not applicable'))
    else:
        raise ValueError('Initial installation setup missing; prepare explicit specimen metadata first')
    assert setup['class_label']==args.label and setup['physical_bearing_id']==args.bearing
    assert args.installation.startswith('S') and args.installation[1:].isdigit()
    destination=parent/args.installation
    target=destination/'sensor_setup_automated.json'
    assert not target.exists(), 'Preserve existing setup; inspect before remeasurement'
    ports=[v for v in list_ports.comports() if v.vid==0x10c4]
    assert len(ports)==1, f'Expected one Silicon Labs ESP32, found {len(ports)}'
    device=load_json(root/'configs/device/bd_binary_v2.json');device['port']=ports[0].device
    mounting=f'{args.label.upper()}_{args.bearing}_{args.installation}'
    calibration=load_json(setup['calibration_path'])
    print('BASELINE_START',mounting,device['port'],'motor OFF; 10 seconds',flush=True)
    path=capture_baseline(destination,device,calibration,mounting,duration=10.)
    baseline=load_json(path)
    assert abs(baseline['unit_vector'][2])>=.9, 'Mount is not near Z; setup not activated'
    SignalProcessor(dict(mode='vertical',axis='x',calibration=calibration,baseline=baseline,
        mounting_id=mounting,mounting_confirmed=True),device)
    setup.update(baseline_path=str(path),mounting_id=mounting,
        mount_origin=f'Operator confirmed {args.bearing} {args.installation} remounted on tiled floor; motor OFF and app closed during new baseline. Fixed low PWM for subsequent ON capture.')
    with target.open('x',encoding='utf-8') as f:json.dump(setup,f,indent=2)
    print('BASELINE_PASSED',json.dumps(dict(path=str(path),setup=str(target),baseline=baseline),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
