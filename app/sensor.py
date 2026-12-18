"""Nominal-g -> provisional calibration -> signed, fixed mounted projection."""
from copy import deepcopy
import hashlib
import json
import numpy as np


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate_calibration(c):
    if c.get("schema_version") != 1 or c.get("input_units") != "nominal_g" or c.get("status") != "provisional":
        raise ValueError("Expected provisional nominal-g calibration v1")
    for key in ("offset_g", "gain"):
        a=np.asarray(c[key],dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Calibration needs three finite offsets/gains")
    if np.any(np.asarray(c["gain"]) <= 0):
        raise ValueError("Calibration gains must be positive")
    return c


def calibrate(nominal_g, calibration):
    validate_calibration(calibration)
    a=np.asarray(nominal_g,dtype=np.float64)
    if a.shape[-1:] != (3,) or not np.isfinite(a).all():
        raise ValueError("Calibration input must be finite XYZ nominal g, scaled exactly once")
    return (a-np.asarray(calibration["offset_g"]))*np.asarray(calibration["gain"])


DEFAULT_LIMITS={"minimum_samples":24000,"minimum_duration_s":7.5,"norm_min_g":.85,"norm_max_g":1.15,
                "max_read_gap_us":20000,
                "max_axis_std_g":.08,"max_segment_angle_deg":2.,"max_segment_mean_span_g":.04,"segments":4,
                "rationale":"Provisional stationary acceptance: accommodates observed static noise ~0.02-0.04g; rejects gross movement; not metrological calibration"}


def measure_baseline(nominal_g, calibration, *, mounting_id, sequences, timestamps_us, range_g=16., limits=None):
    limits=deepcopy(limits or DEFAULT_LIMITS)
    if not mounting_id.strip():
        raise ValueError("Enter a mounting identifier before baseline measurement")
    a=np.asarray(nominal_g,float);seq=np.asarray(sequences,dtype=np.int64);times=np.asarray(timestamps_us,dtype=np.int64)
    if len(a)<limits["minimum_samples"] or len(a)!=len(seq) or len(a)!=len(times):
        raise ValueError("Insufficient simultaneous XYZ samples for mounted baseline")
    if np.any(np.abs(a)>=range_g*.99):
        raise ValueError("Axis clipping before calibration/projection; remeasure baseline")
    if not np.all((np.diff(seq)%2**32)==1) or not np.all(np.diff(times)>0) or np.max(np.diff(times))>limits.get("max_read_gap_us",20000):
        raise ValueError("Discontinuous baseline: sequence/reset/timestamp fault")
    if (times[-1]-times[0])/1e6<limits["minimum_duration_s"]:
        raise ValueError("Baseline duration too short")
    corrected=calibrate(a,calibration);m=corrected.mean(0);norm=float(np.linalg.norm(m))
    if not limits["norm_min_g"]<=norm<=limits["norm_max_g"]:
        raise ValueError("Baseline mean norm outside stationary gravity range")
    u=m/norm;std=corrected.std(0);segments=np.array([s.mean(0) for s in np.array_split(corrected,limits["segments"])])
    norms=np.linalg.norm(segments,axis=1)
    if np.any(norms<=0):raise ValueError("Zero segment direction")
    angles=np.degrees(np.arccos(np.clip((segments/norms[:,None])@u,-1,1)))
    span=np.ptp(segments,axis=0)
    if np.max(std)>limits["max_axis_std_g"] or np.max(angles)>limits["max_segment_angle_deg"] or np.max(span)>limits["max_segment_mean_span_g"]:
        raise ValueError("Baseline moving/unstable; stop motor and remeasure")
    return {"schema_version":1,"calibration_sha256":fingerprint(calibration),"mounting_id":mounting_id,
            "sensor_id":calibration.get("sensor_id","unknown"),"mean_g":m.tolist(),"unit_vector":u.tolist(),
            "sign_convention":"Positive along measured static specific-force vector; negative opposite; orientation follows sensor axes",
            "metrics":{"samples":len(a),"duration_s":float((times[-1]-times[0])/1e6),"first_sequence":int(seq[0]),"last_sequence":int(seq[-1]),"first_read_us":int(times[0]),"last_read_us":int(times[-1]),"norm_g":norm,"axis_std_g":std.tolist(),"segment_angle_deg":angles.tolist(),"segment_mean_span_g":span.tolist()},
            "limits":limits,"scope":"Mounted stationary direction estimate; not dynamic accuracy validation"}


class SignalProcessor:
    def __init__(self, profile, device):
        self.profile=deepcopy(profile or {"mode":"legacy","axis":device["axis"]})
        self.mode=self.profile["mode"];self.axis="xyz".index(self.profile.get("axis",device["axis"]))
        self.range=device.get("range_g");self.calibration=self.profile.get("calibration");self.baseline=self.profile.get("baseline")
        if self.mode not in ("legacy","calibrated","vertical"):raise ValueError("Unknown signal mode")
        if self.mode != "legacy":
            validate_calibration(self.calibration)
            for key in ("raw_to_g","range_g","declared_odr_hz","protocol"):
                if self.calibration["device"][key] != device[key]:raise ValueError("Calibration device profile mismatch: "+key)
            self.offset=np.asarray(self.calibration["offset_g"]);self.gain=np.asarray(self.calibration["gain"])
        if self.mode=="vertical":
            b=self.baseline
            if not b or b["calibration_sha256"]!=fingerprint(self.calibration):raise ValueError("Measure a baseline for this calibration")
            if not self.profile.get("mounting_confirmed") or self.profile.get("mounting_id")!=b["mounting_id"]:
                raise ValueError("Confirm unchanged sensor and mounting for this session")
            m=np.asarray(b["mean_g"],float);u=np.asarray(b["unit_vector"],float)
            if m.shape!=(3,) or u.shape!=(3,) or not np.isfinite(m).all() or not np.isfinite(u).all() or np.linalg.norm(m)<1e-6 or not np.isclose(np.linalg.norm(u),1,atol=1e-6) or not np.allclose(m/np.linalg.norm(m),u,atol=1e-6):
                raise ValueError("Invalid baseline vector")
            metrics=b.get("metrics",{});limits=b.get("limits",{})
            try:
                passed=(b.get("schema_version")==1 and metrics["samples"]>=limits["minimum_samples"] and metrics["duration_s"]>=limits["minimum_duration_s"]
                        and limits["norm_min_g"]<=metrics["norm_g"]<=limits["norm_max_g"]
                        and np.isclose(metrics["norm_g"],np.linalg.norm(m),atol=1e-6))
                for name,threshold in (("axis_std_g","max_axis_std_g"),("segment_angle_deg","max_segment_angle_deg"),("segment_mean_span_g","max_segment_mean_span_g")):
                    values=np.asarray(metrics[name],float)
                    passed=passed and values.size>0 and np.isfinite(values).all() and bool(np.all(values>=0)) and np.max(values)<=limits[threshold]
            except (KeyError,TypeError,ValueError):passed=False
            if not passed:raise ValueError("Baseline lacks passing stationary QC; measure a new mounted baseline")
            self.mean,self.unit=m,u

    def transform(self, nominal_g):
        nominal=np.asarray(nominal_g,float)
        if nominal.shape!=(3,) or not np.isfinite(nominal).all():raise ValueError("Invalid nominal XYZ")
        clipped=self.range is not None and bool(np.any(np.abs(nominal)>=self.range*.99))
        corrected=(nominal-self.offset)*self.gain if self.mode!="legacy" else nominal
        value=float(np.dot(self.unit,corrected-self.mean)) if self.mode=="vertical" else float(corrected[self.axis])
        return value,corrected,clipped
