"""Read-only checkpoint/config inventory. Execute on the training host via stdin."""
import os
import json
import hashlib
import subprocess
import zipfile
from pathlib import Path
from datetime import datetime, timezone
import yaml

home = Path.home()
project = home / 'Documents/DoAnTotNghiep'
skip = {'.cache', 'miniconda3', '.local', '.git', '.vscode-server', '.conda', '.ollama', '.triton', '.mozilla', '.thunderbird', 'snap', '.nv', '.arduino15', '.arduinoIDE'}
extensions = {'.pth', '.pt', '.ckpt', '.safetensors', '.onnx', '.h5', '.keras'}
files = []
archives = []
errors = []
for directory, dirs, names in os.walk(home, onerror=lambda e: errors.append(str(e))):
    dirs[:] = [d for d in dirs if d not in skip]
    for name in names:
        p = Path(directory) / name
        if p.suffix.lower() in extensions:
            files.append(p)
        elif project in p.parents and p.suffix.lower() == '.zip':
            archives.append(p)

def git(*args):
    proc = subprocess.run(['git', '-C', str(project / 'Bearing_GAF_HybridDL'), *args], capture_output=True, text=True)
    return proc.stdout.strip()

rows = []
for p in sorted(files):
    candidates = [p.with_name(p.stem + '_config.yaml'), p.parent / 'config.yaml', p.parent / 'config.json']
    config_path = next((c for c in candidates if c.exists()), None)
    cfg = None
    if config_path:
        try:
            cfg = yaml.safe_load(config_path.read_text())
        except Exception as exc:
            errors.append(str(config_path) + ': ' + str(exc))
    config = cfg if isinstance(cfg, dict) else {}
    model = config.get('model', {})
    data = config.get('data', {})
    run = p.stem.split('_')[0]
    root = next((a for a in p.parents if (a / 'results' / run).is_dir()), None)
    metrics = []
    metric_candidates = [p.parent / 'metrics.json']
    if root:
        metric_candidates += [root / 'results' / run / 'summary_metrics.csv', root / 'results' / run / 'val_summary_metrics.csv']
    for m in metric_candidates:
        if m.is_file():
            metrics.append({'path': str(m), 'text': m.read_text()[:15000]})
    rows.append({'path': str(p), 'bytes': p.stat().st_size,
                 'mtime_utc': datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
                 'model': model.get('name') if isinstance(model, dict) else model,
                 'input_type': data.get('input_type') if isinstance(data, dict) else None,
                 'seed': config.get('seed'), 'config_path': str(config_path) if config_path else None,
                 'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest() if config_path else None,
                 'config': cfg, 'metrics': metrics})
archive_rows = []
for p in sorted(archives):
    try:
        with zipfile.ZipFile(p) as z:
            contents = [{'name': i.filename, 'bytes': i.file_size, 'crc32': i.CRC} for i in z.infolist()
                        if Path(i.filename).suffix.lower() in extensions or i.filename.endswith(('.yaml', '.yml'))]
        archive_rows.append({'path': str(p), 'bytes': p.stat().st_size, 'checkpoint_config_entries': contents})
    except Exception as exc:
        errors.append(str(p) + ': ' + str(exc))
print(json.dumps({'host': os.uname().nodename, 'scanned_utc': datetime.now(timezone.utc).isoformat(),
                  'scope': str(home), 'excluded_directories': sorted(skip), 'errors': errors,
                  'checkout': {'path': str(project / 'Bearing_GAF_HybridDL'), 'branch': git('branch', '--show-current'),
                               'head': git('rev-parse', 'HEAD'), 'status': git('status', '--short'),
                               'branches': git('branch', '-a'), 'recent_commits': git('log', '-8', '--format=%H %s')},
                  'checkpoints': rows, 'archives': archive_rows}, ensure_ascii=False, default=str))
