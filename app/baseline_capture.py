"""User-initiated mounted stationary acquisition; never invoked automatically."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import uuid
import serial
from .protocol import Decoder
from .sensor import measure_baseline
from .config import digest,load_json,resource_root
from .session import write_json


def capture_baseline(root,device,calibration,mounting_id,duration=10.,cancel=None):
    folder=Path(root)/"baselines"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid.uuid4().hex[:8]);folder.mkdir(parents=True)
    decoder=Decoder(device);xyz=[];seq=[];times=[];events=[];start=time.perf_counter();previous_status=None
    try:
        with serial.Serial(device["port"],device["baud"],timeout=.2) as port,(folder/"raw.stream").open("wb") as raw:
            while time.perf_counter()-start<duration:
                if cancel and cancel.is_set():raise ValueError("Baseline cancelled")
                data=port.read(max(1,min(port.in_waiting,8192)))
                raw.write(data);raw.flush();settled=time.perf_counter()-start>=2
                for kind,value in decoder.feed(data):
                    if kind=="startup":
                        if value.get("ok") is not True or value.get("scale_g")!=device["raw_to_g"]:raise ValueError("Device startup mismatch")
                    if kind=="status":
                        if settled and previous_status and any(value.get(k,0)>previous_status.get(k,0) for k in ("overrun_observations","queue_drops","fifo_risk_observations")):
                            raise ValueError("Device error counter increased during baseline")
                        previous_status=value
                    if kind=="sample" and settled:
                        if value.flags:raise ValueError("Firmware error flag during baseline")
                        xyz.append(value.xyz);seq.append(value.seq);times.append(value.t_us)
                    elif kind=="invalid":
                        events.append({"elapsed_s":time.perf_counter()-start,"reason":value})
                        if settled:raise ValueError("Invalid transport during baseline; remeasure")
        baseline=measure_baseline(xyz,calibration,mounting_id=mounting_id,sequences=seq,timestamps_us=times,range_g=device["range_g"],limits=load_json(resource_root()/"configs/sensor/baseline_limits.json"))
        baseline.update(created_utc=datetime.now(timezone.utc).isoformat(),source_raw_sha256=digest(folder/"raw.stream"),device=device,
                        settling_seconds=2,duration_seconds=duration,events=events)
        write_json(folder/"baseline.json",baseline)
        return folder/"baseline.json"
    except Exception as e:
        write_json(folder/"error.json",{"error":str(e),"events":events,"raw_preserved":(folder/"raw.stream").exists()})
        raise
