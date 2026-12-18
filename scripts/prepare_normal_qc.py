"""Offline, conservative QC segmentation. Never edits captures or starts training."""
from pathlib import Path
import collections, csv, hashlib, io, json, zipfile
import numpy as np
from app.protocol import Decoder, Clock
from app.sensor import SignalProcessor

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'recordings/rig_dataset/training_dataset/Normal/N01'
DEST=ROOT/'outputs/rig_dataset/training_dataset/Normal_QC_v1'
N=1024
STRIDE=512
GUARD=N-1


def sha(data): return hashlib.sha256(data).hexdigest()
def save_json(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def prepare(path):
    original_hash=sha(path.read_bytes())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        def read(name):return z.read(next(n for n in z.namelist() if n.endswith('/'+name)))
        meta=json.loads(read('session.json')); raw=read('raw.stream')
        data=np.loadtxt(io.BytesIO(read('signals.csv')),delimiter=',',skiprows=1,ndmin=2)
    assert sha(raw)==meta['raw_sha256']
    assert meta['dataset']['class_label']=='Normal' and meta['dataset']['physical_bearing_id']=='N01'
    assert meta['signal_profile']['mode']=='vertical' and not meta['experimental_enabled']
    SignalProcessor(meta['signal_profile'],meta['device'])
    count=len(data);mask=np.zeros(count,dtype=np.uint8);faults=[];boundaries=set()
    decoder=Decoder(meta['device']);clock=Clock(meta['device'])
    cursor=0;verified=False;previous_status=None;previous_status_row=0
    raw_flags=collections.Counter();invalid=collections.Counter();decoded=[]
    def mark(position,kind,bit=1):
        boundaries.add(position)
        # Exclude one window's worth on both sides, including the suspect record.
        lo=max(0,position-GUARD);hi=min(count,position+GUARD+1)
        mask[lo:hi] |= bit
        faults.append({'row0':position,'reason':kind,'excluded_start0':lo,'excluded_stop0':hi})
    def consume(items):
        nonlocal cursor,verified,previous_status,previous_status_row
        for kind,value in items:
            if kind=='invalid':
                invalid[str(value)]+=1
                if cursor and not (str(value)=='Truncated final binary frame' and decoder.final_tail and meta['summary']['input_end_reason']=='stop'):
                    mark(cursor,'transport: '+str(value))
            elif kind=='startup':
                assert value.get('ok') is True and value.get('devid')==0xE5
                assert value.get('scale_g')==meta['device']['raw_to_g'] and value.get('odr_hz')==meta['device']['declared_odr_hz']
                if cursor:mark(cursor,'startup/reset')
                verified=True
            elif kind=='status':
                keys=('overrun_observations','queue_drops','fifo_risk_observations')
                if previous_status is not None:
                    changed=[k for k in keys if value.get(k,0)!=previous_status.get(k,0)]
                    if changed:
                        # Exact time of firmware observation is unknown: quarantine the full reporting interval.
                        lo=max(0,previous_status_row-GUARD);hi=min(count,cursor+GUARD+1)
                        mask[lo:hi] |= 4
                        boundaries.update((previous_status_row,cursor))
                        faults.append({'row0':cursor,'reason':'status counters: '+','.join(changed),'excluded_start0':lo,'excluded_stop0':hi})
                previous_status=value;previous_status_row=cursor
            elif kind=='sample':
                _,event=clock.accept(value);raw_flags[value.flags]+=1
                if cursor and event and event!='wrap':mark(cursor,'clock/sequence/flags: '+event)
                if value.flags:continue
                assert verified,'No verified sensor startup'
                decoded.append((value.t_us,value.seq,*value.xyz))
                cursor+=1
    for offset in range(0,len(raw),4096):consume(decoder.feed(raw[offset:offset+4096]))
    consume(decoder.feed(b'',final=True))
    assert cursor==count and np.allclose(np.asarray(decoded),data[:,1:6],rtol=0,atol=1e-12)
    assert np.array_equal(data[:,0],np.arange(1,count+1))
    profile=meta['signal_profile'];cal=profile['calibration'];baseline=profile['baseline']
    corrected=(data[:,3:6]-np.asarray(cal['offset_g']))*np.asarray(cal['gain'])
    vertical=(corrected-np.asarray(baseline['mean_g']))@np.asarray(baseline['unit_vector'])
    assert np.allclose(corrected,data[:,6:9],rtol=0,atol=1e-12)
    assert np.allclose(vertical,data[:,9],rtol=0,atol=1e-12)
    bad=(~np.isfinite(data).all(axis=1))|(np.abs(data[:,3:6])>=meta['device']['range_g']*.99).any(axis=1)|(data[:,10]!=0)
    for i in np.flatnonzero(bad):mark(int(i),'nonfinite/out-of-range XYZ',2)
    mounting=path.parents[1].name;run=path.parent.name
    folder=DEST/mounting/run;folder.mkdir(parents=True,exist_ok=False)
    # Derive spans without joining across masks or any original stream boundary.
    clean=mask==0;edges=np.flatnonzero(np.diff(np.r_[False,clean,False]))
    spans=[]
    for lo,hi in edges.reshape(-1,2):
        cuts=[int(lo)]+sorted(b for b in boundaries if lo<b<hi)+[int(hi)]
        spans.extend(zip(cuts[:-1],cuts[1:]))
    segments=[];window_rows=[];short=0;covered=0;kept=0
    for lo,hi in spans:
        length=hi-lo
        if length<N:short+=length;continue
        segment=len(segments)+1;selected=data[lo:hi]
        assert np.all(np.diff(selected[:,2])==1)
        assert np.all(np.diff(selected[:,1])>0) and np.all(np.diff(selected[:,1])<=meta['device']['gap_us'])
        assert not np.any(mask[lo:hi]) and np.isfinite(selected).all()
        windows=1+(length-N)//STRIDE;cover=N+(windows-1)*STRIDE
        # Constant projected windows are not candidates; retain original samples and document rejection.
        starts=[]
        for start in range(lo,hi-N+1,STRIDE):
            if np.ptp(data[start:start+N,9])==0:continue
            starts.append(start)
            window_rows.append({'segment':segment,'start_row0':start,'stop_row0_exclusive':start+N,
                'offset_in_segment':start-lo,'label':'Normal','bearing':'N01','installation':mounting,
                'run':run,'split':'UNASSIGNED'})
        assert len(starts)==windows,'Unexpected constant window; requires explicit QC policy revision'
        name=f'segment_{segment:03d}.npz'
        np.savez_compressed(folder/name,source_row0=np.arange(lo,hi,dtype=np.int64),
            t_us=selected[:,1].astype(np.uint64),sequence=selected[:,2].astype(np.uint32),
            nominal_xyz_g=selected[:,3:6],corrected_xyz_g=selected[:,6:9],vertical_g=selected[:,9])
        segments.append({'file':str((folder/name).relative_to(DEST)),'source_start_row0':lo,
            'source_stop_row0_exclusive':hi,'samples':length,'windows_1024_stride512':windows,
            'nonoverlapping_windows_1024':length//N,'window_covered_unique_samples':cover,
            'nominal_sample_seconds_at_3200':length/3200,'vertical_ac_rms_g':float(selected[:,9].std()),
            'sha256':sha((folder/name).read_bytes())})
        kept+=length;covered+=cover
    np.savez_compressed(folder/'qc_mask.npz',exclusion_bitmask=mask)
    with (folder/'windows.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['segment','start_row0','stop_row0_exclusive','offset_in_segment','label','bearing','installation','run','split']);writer.writeheader();writer.writerows(window_rows)
    result={'installation':mounting,'run':run,'source_zip':str(path.relative_to(ROOT)),
        'source_zip_sha256':original_hash,'raw_sha256':sha(raw),'baseline_id':baseline['mounting_id'],
        'input_csv_samples':count,'excluded_qc_and_guard_samples':int(np.count_nonzero(mask)),
        'clean_but_short_span_samples':short,'retained_samples':kept,'retained_nominal_seconds':kept/3200,
        'window_covered_unique_samples':covered,'retained_unwindowed_tail_samples':kept-covered,
        'windows_1024_stride512':len(window_rows),'nonoverlapping_windows_1024':sum(s['nonoverlapping_windows_1024'] for s in segments),
        'segments':segments,'faults':faults,'raw_flag_counts':dict(raw_flags),'raw_invalid_counts':dict(invalid),
        'original_session_summary':meta['summary'],'integrity':{'zip_crc':True,'raw_hash':True,'raw_csv_values':True,'calibration_projection':True,'segment_continuity':True}}
    assert count==int(np.count_nonzero(mask))+short+kept
    assert sha(path.read_bytes())==original_hash,'Source ZIP changed'
    save_json(folder/'qc_report.json',result)
    print(mounting,run,'retained',kept,'windows',len(window_rows),'segments',len(segments),flush=True)
    return result


def main():
    paths=sorted(SOURCE.glob('S*/R*/*.zip'));assert len(paths)==10
    assert not DEST.exists(),'Version output already exists; do not overwrite'
    DEST.mkdir(parents=True)
    policy={'version':'Normal_QC_v1','window':N,'stride':STRIDE,'guard_samples_each_side':GUARD,
        'rule':'Boundary at every decoder error, non-wrap clock/sequence anomaly, firmware flag, reset; exclude 1023 samples each side including suspect current sample. Quarantine whole status-report interval on counter changes. Reject XYZ >=99% of nominal range and guard. Retain only spans >=1024. No interpolation, no concatenation across gaps.',
        'startup_stop':'Initial verified startup recovery and initial flagged frames are not faults in subsequent clean samples. Verified explicit-stop partial tail has no additional guard.',
        'training':'NOT STARTED; Normal only; IR/OR missing; all splits UNASSIGNED. Sample seconds use nominal unverified 3200 Hz; not measured physical duration. Windows overlap and are not independent observations.',
        'scope':'QC-passing does not prove fault label, analog bandwidth, mechanical repeatability or rig/model validity.',
        'software_sha256':{'preparation':sha(Path(__file__).read_bytes()),'decoder':sha((ROOT/'app/protocol.py').read_bytes())}}
    save_json(DEST/'QC_POLICY.json',policy)
    results=[prepare(path) for path in paths]
    fields=['input_csv_samples','excluded_qc_and_guard_samples','clean_but_short_span_samples','retained_samples','window_covered_unique_samples','retained_unwindowed_tail_samples','windows_1024_stride512','nonoverlapping_windows_1024']
    totals={k:sum(r[k] for r in results) for k in fields}
    totals.update(runs=10,installations=5,physical_bearings=1,label='Normal',retained_nominal_seconds=totals['retained_samples']/3200,retained_fraction=totals['retained_samples']/totals['input_csv_samples'],segments=sum(len(r['segments']) for r in results),training_started=False)
    save_json(DEST/'SUMMARY.json',{'policy':policy,'totals':totals,'runs':results})
    with (DEST/'SUMMARY.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['installation','run']+fields+['retained_nominal_seconds']);writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in results)
    lines=['# Normal N01 — Kết quả chọn đoạn QC','',
        'Dữ liệu gốc giữ nguyên. Chưa train; chưa có IR và OR. Các đoạn này đạt chính sách QC đã ghi, chưa chứng minh khả năng phân loại trên rig.','',
        '| Gá | Lượt | Mẫu gốc CSV | Mẫu giữ | Window 1024/512 |','|---|---|---:|---:|---:|']
    lines += [f"| {r['installation']} | {r['run']} | {r['input_csv_samples']:,} | {r['retained_samples']:,} | {r['windows_1024_stride512']:,} |" for r in results]
    lines += ['',f"Tổng: {totals['retained_samples']:,}/{totals['input_csv_samples']:,} mẫu ({totals['retained_fraction']:.2%}), {totals['segments']} đoạn, {totals['windows_1024_stride512']:,} window chồng lấn; {totals['nonoverlapping_windows_1024']:,} window nếu stride 1024.",
        f"Thời lượng quy đổi tại ODR DANH ĐỊNH 3200 Hz: {totals['retained_nominal_seconds']:.2f} giây; không phải đo thời gian lấy mẫu vật lý. Window chồng lấn không phải quan sát độc lập.",
        '', 'Loại thêm 1023 mẫu ở mỗi phía lỗi; không nối qua lỗi. Khi bộ đếm firmware tăng, loại cả khoảng giữa hai status cùng vùng đệm. Đoạn còn lại ngắn hơn 1024 không dùng. Không nội suy hoặc sửa đỉnh để làm đẹp dữ liệu.',
        'NPZ từng đoạn chứa index hàng gốc, timestamp đọc FIFO, sequence, XYZ danh định/hiệu chỉnh và Vertical. windows.csv chỉ chứa vị trí window; chưa tạo GASF/CWT hoặc tensor train.',
        'Split chưa gán. Giữ cùng lần gá trong cùng tập, chia trước windowing. N01 là một vòng bi vật lý; không tuyên bố khái quát sang vòng bi chưa thấy. S01 dùng lại gá M05 kiểm tra: không coi dữ liệu kiểm tra gá M05 là độc lập với S01.']
    (DEST/'REPORT_VI.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={str(p.relative_to(DEST)):sha(p.read_bytes()) for p in DEST.rglob('*') if p.is_file()}
    save_json(DEST/'SHA256.json',files)
    print('TOTALS',json.dumps(totals),flush=True)


if __name__=='__main__':main()
