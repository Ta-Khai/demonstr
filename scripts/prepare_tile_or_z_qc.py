"""Conservative offline segmentation for tile_z_v1 OR01. No acquisition or training."""
from pathlib import Path
import csv,hashlib,io,json,zipfile
import numpy as np
from app.config import load_json
from scripts.signed_z_acquisition import SignedZ
from scripts.compare_vertical_z_offline import masks_from_raw,dilate,spans_and_windows

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'recordings/rig_dataset/training_dataset/tile_z_v1/OR/OR01'
OUT=ROOT/'outputs/rig_dataset/training_dataset/tile_z_v1/OR01_QC_v1'
N=1024
STRIDE=512
GUARD=1023

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def prepare(path):
    original_hash=sha(path)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        def read(name):return z.read(next(n for n in z.namelist() if n.endswith('/'+name)))
        meta=json.loads(read('session.json'));raw=read('raw.stream')
        a=np.loadtxt(io.BytesIO(read('signals.csv')),delimiter=',',skiprows=1,ndmin=2)
    assert hashlib.sha256(raw).hexdigest()==meta['raw_sha256']
    assert meta['dataset']['batch_id']=='tile_z_v1' and meta['dataset']['class_label']=='OR'
    assert meta['dataset']['physical_bearing_id']=='OR01' and meta['signal_profile']['mode']=='script_signed_z'
    assert meta['model'] is None and meta['experimental_enabled'] is False
    profile=dict(meta['signal_profile'],mode='vertical',axis='x');processor=SignedZ(profile,meta['device'])
    transport,boundaries,decoded,faults=masks_from_raw(raw,meta['device'],len(a),meta['summary']['input_end_reason']=='stop')
    assert a.shape[1]==18 and np.array_equal(a[:,0],np.arange(1,len(a)+1))
    assert np.allclose(decoded,a[:,1:6],rtol=0,atol=1e-12)
    corrected=(a[:,3:6]-processor.offset)*processor.gain
    selected=processor.sign*(corrected[:,2]-processor.mean_z)
    assert np.allclose(corrected,a[:,6:9],rtol=0,atol=1e-12)
    assert np.allclose(selected,a[:,9],rtol=0,atol=1e-12)
    assert np.array_equal(a[:,8],a[:,16]) and np.array_equal(a[:,9],a[:,17])
    near=abs(a[:,3:6])>=meta['device']['range_g']*.99
    assert np.array_equal(near,a[:,11:14].astype(bool))
    assert np.array_equal(near.any(axis=1),a[:,10].astype(bool))
    assert np.array_equal(near[:,:2].any(axis=1),a[:,15].astype(bool))
    code=np.rint(a[:,3:6]/meta['device']['raw_to_g'])
    impossible=np.any((code < -4096)|(code > 4095),axis=1)|~np.isfinite(a).all(axis=1)
    assert np.array_equal(impossible,a[:,14].astype(bool))
    bad_codes=dilate(impossible,len(a));bad_z=dilate(near[:,2],len(a))
    exclusion=transport.astype(np.uint8)|(bad_codes.astype(np.uint8)<<1)|(bad_z.astype(np.uint8)<<2)
    # Keep direct X/Y flags plus a conservative warning envelope, never silently waive them.
    warning=dilate(near[:,0],len(a)).astype(np.uint8)|(dilate(near[:,1],len(a)).astype(np.uint8)<<1)
    spans,starts=spans_and_windows(exclusion!=0,boundaries)
    folder=OUT/path.parents[1].name/path.parent.name;folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'qc_masks.npz',exclusion_bitmask=exclusion,xy_warning_bitmask=warning)
    manifest=[];windows=[];kept=0;covered=0;nonoverlap=0;warning_samples=0
    for segment,(lo,hi) in enumerate(spans,1):
        b=a[lo:hi];length=hi-lo
        assert length>=N and not exclusion[lo:hi].any()
        assert np.all(np.diff(b[:,2])==1) and np.all((np.diff(b[:,1])>0)&(np.diff(b[:,1])<=meta['device']['gap_us']))
        assert np.isfinite(b).all() and not near[lo:hi,2].any()
        segment_windows=[]
        for start in range(lo,hi-N+1,STRIDE):
            stop=start+N;z=selected[start:stop]
            assert np.ptp(z)>0,'Constant window needs an explicit additional exclusion'
            warn=bool(warning[start:stop].any())
            row={'segment':segment,'source_start_row0':start,'source_stop_row0_exclusive':stop,
                'offset_in_segment':start-lo,'label':'OR','bearing':'OR01','installation':path.parents[1].name,
                'installation_group':f"tile_z_v1|{meta['dataset']['installation_id']}",
                'run':path.parent.name,'condition_id':meta['dataset']['condition_id'],
                'split':'UNASSIGNED','quality':'experimental_xy_range_warning' if warn else 'numeric_qc_no_xy_range_warning',
                'training_admitted':False,'xy_warning_with_guard':int(warn),
                'range_x_rows':int(near[start:stop,0].sum()),'range_y_rows':int(near[start:stop,1].sum()),
                'range_z_rows':0,'signed_z_ac_rms_g':float(z.std())}
            windows.append(row);segment_windows.append(row)
        file=folder/f'segment_{segment:03d}.npz'
        np.savez_compressed(file,source_row0=np.arange(lo,hi,dtype=np.int64),
            fifo_read_us=b[:,1].astype(np.uint64),sequence=b[:,2].astype(np.uint32),
            nominal_xyz_g=b[:,3:6],corrected_xyz_g=b[:,6:9],z_calibrated_g=b[:,8],
            signed_z_g=b[:,9],range_xyz=near[lo:hi],xy_warning_with_guard=warning[lo:hi])
        cover=N+(len(segment_windows)-1)*STRIDE
        manifest.append({'file':str(file.relative_to(OUT)),'sha256':sha(file),'source_start_row0':lo,
            'source_stop_row0_exclusive':hi,'samples':length,'windows_1024_stride512':len(segment_windows),
            'windows_with_xy_warning':sum(w['xy_warning_with_guard'] for w in segment_windows),
            'window_covered_unique_samples':cover,'signed_z_ac_rms_g':float(b[:,9].std())})
        kept+=length;covered+=cover;nonoverlap+=length//N;warning_samples+=int(np.count_nonzero(warning[lo:hi]))
    assert len(windows)==len(starts)
    clean_short=int(np.count_nonzero(exclusion==0))-kept
    with (folder/'windows.csv').open('w',newline='',encoding='utf-8') as f:
        fieldnames=list(windows[0]) if windows else ['segment','source_start_row0']
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(windows)
    baseline_path=Path(meta['automation']['baseline_path']);assert load_json(baseline_path)==profile['baseline']
    dump(folder/'signal_snapshot.json',{'calibration':profile['calibration'],'baseline':profile['baseline'],
        'baseline_source_path':str(baseline_path),'baseline_source_sha256':sha(baseline_path),
        'formula':meta['signal_profile']['formula'],'source_session_id':meta['id'],
        'dataset':meta['dataset'],'source_software':meta['software']})
    result={'installation':path.parents[1].name,'run':path.parent.name,'source_zip':str(path.relative_to(ROOT)),
        'source_zip_sha256':original_hash,'raw_sha256':meta['raw_sha256'],'baseline_id':profile['baseline']['mounting_id'],
        'input_csv_samples':len(a),'excluded_samples_including_guards':int(np.count_nonzero(exclusion)),
        'transport_guard_samples':int(transport.sum()),'impossible_raw_rows':int(impossible.sum()),
        'range_rows_by_axis':dict(zip('xyz',map(int,near.sum(axis=0)))),
        'clean_but_too_short_samples':clean_short,'retained_samples':kept,'retained_nominal_seconds_at_3200':kept/3200,
        'retained_samples_with_xy_warning_envelope':warning_samples,
        'window_covered_unique_samples':covered,'unwindowed_segment_tail_samples':kept-covered,
        'windows_1024_stride512':len(windows),'nonoverlapping_windows_1024':nonoverlap,
        'windows_with_xy_warning':sum(w['xy_warning_with_guard'] for w in windows),
        'windows_without_xy_warning':sum(not w['xy_warning_with_guard'] for w in windows),
        'windows_with_direct_xy_range_sample':sum(w['range_x_rows']+w['range_y_rows']>0 for w in windows),
        'windows_warning_due_to_guard_only':sum(w['xy_warning_with_guard'] and w['range_x_rows']+w['range_y_rows']==0 for w in windows),
        'segment_count':len(manifest),'segments':manifest,'transport_exclusion_events':faults,
        'training_admitted':False,'integrity_checks':{'zip_crc':True,'raw_hash':True,'raw_csv_match':True,
            'signed_z_recomputed':True,'per_axis_flags':True,'segment_continuity':True}}
    assert len(a)==kept+clean_short+np.count_nonzero(exclusion)
    assert result['windows_with_xy_warning']+result['windows_without_xy_warning']==len(windows)
    assert sha(path)==original_hash
    dump(folder/'qc_report.json',result)
    print(path.parents[1].name,path.parent.name,'samples',kept,'windows',len(windows),
        'warning',result['windows_with_xy_warning'],'no_warning',result['windows_without_xy_warning'],flush=True)
    return result


def main():
    paths=sorted(SOURCE.glob('S*/R*/*.zip'));assert len(paths)==10
    assert not OUT.exists(),'Create a new version; do not overwrite existing QC outputs'
    # A small synthetic check catches accidental rejection of X/Y warnings or no guard on Z.
    test=np.zeros((5000,3),dtype=bool);test[:,1]=True
    assert not dilate(test[:,2],5000).any() and dilate(test[:,:2].any(axis=1),5000).all()
    test[2500,2]=True;mask=dilate(test[:,2],5000)
    assert mask.sum()==2047 and mask[1477] and mask[3523] and not mask[1476] and not mask[3524]
    OUT.mkdir(parents=True)
    policy={'version':'tile_z_OR01_QC_v1','window':N,'stride':STRIDE,'guard_samples_each_side':GUARD,
        'exclude':'CRC/framing, sequence/clock/flags/reset with guards; entire status interval+guards for overrun/drop/risk counter changes; impossible raw code/nonfinite on ANY axis; nominal Z >=99% of range with guards. Never bridge gaps.',
        'keep_warning':'X/Y near range is NOT a rejection. Preserve direct per-axis sample flags and +/-1023-sample XY warning envelope; window warns if it intersects envelope.',
        'startup_stop':'Initial startup/initial flags excluded as records, not expanded into subsequent clean data; proven explicit-stop prefix tail not treated as a midstream fault.',
        'signal':'sign(u_z)*(corrected_z_g-baseline_mean_z); baseline and calibration preserved per run.',
        'duration':'Sample-count equivalents at nominal, unverified 3200 Hz; not confirmed physical sampling duration.',
        'quality_scope':'No XY warning does not establish calibrated dynamic accuracy. Warning candidates remain experimental. No train admission, no train/validation/test assignment; overlapping windows are not independent.',
        'mask_bits':{'exclusion':{'1':'transport/status guard','2':'impossible raw/nonfinite guard','4':'Z range guard'},
                     'xy_warning':{'1':'X range guard envelope','2':'Y range guard envelope'}},
        'software_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/compare_vertical_z_offline.py',ROOT/'app/protocol.py']}}
    dump(OUT/'QC_POLICY.json',policy)
    results=[prepare(p) for p in paths]
    keys=['input_csv_samples','excluded_samples_including_guards','clean_but_too_short_samples','retained_samples',
        'retained_samples_with_xy_warning_envelope','window_covered_unique_samples','unwindowed_segment_tail_samples',
        'windows_1024_stride512','windows_with_xy_warning','windows_without_xy_warning',
        'windows_with_direct_xy_range_sample','windows_warning_due_to_guard_only','nonoverlapping_windows_1024','segment_count']
    total={k:sum(r[k] for r in results) for k in keys}
    total.update(runs=10,installations=5,physical_bearings=1,label='OR',batch_id='tile_z_v1',
        retained_fraction=total['retained_samples']/total['input_csv_samples'],
        retained_nominal_seconds_at_3200=total['retained_samples']/3200,training_started=False,training_admitted=False)
    dump(OUT/'SUMMARY.json',{'policy':policy,'totals':total,'runs':results})
    with (OUT/'SUMMARY.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['installation','run']+keys+['retained_nominal_seconds_at_3200']);writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in results)
    lines=['# OR01 nền gạch — QC offline Z, giữ cảnh báo X/Y','',
        'Giữ nguyên dữ liệu gốc, chưa train và chưa gán split. Đây là các đoạn ứng viên sau QC số/truyền dữ liệu, không phải xác nhận tín hiệu vật lý đúng dưới bão hòa X/Y.','',
        '| Gá | Lượt | Mẫu CSV gốc | Mẫu giữ | Window 1024/512 | Có cảnh báo XY | Không cảnh báo XY |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in results:lines.append(f"| {r['installation']} | {r['run']} | {r['input_csv_samples']:,} | {r['retained_samples']:,} | {r['windows_1024_stride512']:,} | {r['windows_with_xy_warning']:,} | {r['windows_without_xy_warning']:,} |")
    lines += ['',f"Giữ {total['retained_samples']:,}/{total['input_csv_samples']:,} mẫu ({total['retained_fraction']:.2%}), {total['segment_count']} đoạn. Quy đổi {total['retained_nominal_seconds_at_3200']:.2f} giây ở ODR DANH ĐỊNH 3200 Hz; tần số lấy mẫu vật lý chưa xác nhận.",
        f"Có {total['windows_1024_stride512']:,} window chồng lấn, trong đó {total['windows_with_xy_warning']:,} mang cảnh báo XY và {total['windows_without_xy_warning']:,} không mang cảnh báo XY. Nếu stride 1024: {total['nonoverlapping_windows_1024']:,} window; không coi đây là các lượt thực nghiệm độc lập.",
        f"Trong các window, {total['windows_with_direct_xy_range_sample']:,} có mẫu X/Y sát giới hạn trực tiếp; {total['windows_warning_due_to_guard_only']:,} chỉ bị cảnh báo do vùng đệm lân cận.",
        f"Loại {total['excluded_samples_including_guards']:,} mẫu gồm vùng đệm; {total['clean_but_too_short_samples']:,} mẫu còn lại trong đoạn quá ngắn. Có {total['unwindowed_segment_tail_samples']:,} mẫu cuối đoạn giữ nguyên nhưng chưa ghép thêm window theo stride 512.",
        '', '## Quy tắc',
        'Không nối qua lỗi. Loại thêm 1023 mẫu mỗi phía lỗi truyền, Z sát giới hạn và mã số đọc bất hợp lệ trên bất kỳ trục nào. Khi bộ đếm trạng thái thay đổi, loại cả khoảng giữa hai status và đệm. Không sửa giá trị về 0, không nội suy.',
        'X/Y sát giới hạn được giữ trong nominal/corrected XYZ và range_xyz. Cảnh báo mở rộng 1023 mẫu mỗi phía để không xem các window sát vùng bão hòa là không cảnh báo. Vì tái chia đoạn/lưới window và đệm cảnh báo, số cửa sổ có/không cảnh báo khác số khi thu trực tiếp.',
        '', '## File',
        'Mỗi lượt có các segment_*.npz riêng; không ghép các segment thành một chuỗi liên tục. Mỗi NPZ chứa source_row0, timestamp đọc FIFO, sequence, XYZ danh định/hiệu chỉnh, Z hiệu chỉnh, signed_z, range_xyz và xy_warning_with_guard.',
        'windows.csv chỉ vị trí window trong một segment, ghi quality và split UNASSIGNED. Giữ các cờ cảnh báo khi xử lý sau này. qc_masks.npz và qc_report.json giúp truy ngược hàng gốc bị loại. signal_snapshot.json giữ baseline, calibration và điều kiện đo.',
        'Mask loại ở cấp mẫu và cửa sổ đều dựa vào XYZ gốc, không chỉ xét biên độ signed Z. Không có cửa sổ nào bắc qua lỗi hoặc mẫu Z sát giới hạn còn giữ lại.',
        '', '## Phạm vi',
        'Một vòng bi OR01 vật lý, 5 lần gá, 10 lượt; IR01 đã có bộ QC riêng; vẫn cần Normal đối chứng cùng nền gạch/chính sách tín hiệu. Không gộp tự động với Normal bàn gỗ. Chia dữ liệu theo vòng bi/lần gá trước windowing khi đủ các lớp. Chưa train, chưa sửa app, không mở Serial trong bước QC.']
    (OUT/'REPORT_VI.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(OUT/'SHA256.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print('TOTALS',json.dumps(total),flush=True)


if __name__=='__main__':main()
