"""Download approved checkpoint bundles and verify against remote SHA-256."""
import hashlib
import json
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / 'docs/CHECKPOINT_SELECTION_VALIDATION_20261217.json'
DESTINATION = ROOT / 'checkpoints/selected_20261217'
SSH = ['ssh', '-i', str(Path.home() / '.ssh/pc_cua_du_inventory_ed25519'),
       '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', 'pc-cua-du']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    choices = json.loads(SELECTION.read_text(encoding='utf-8'))['recommendations']
    remote_script = '''import json,hashlib
from pathlib import Path
choices = json.loads(CHOICES)
rows=[]
for choice in choices:
    weights=Path(choice['remote_checkpoint'])
    config=Path(choice['remote_config'])
    results=weights.parent.parent/'results'/choice['exp']
    files=[weights,config]+sorted(p for p in results.rglob('*') if p.is_file())
    entries=[]
    for path in files:
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        relative=('reports/'+path.relative_to(results).as_posix()) if results in path.parents else path.name
        entries.append({'remote_path':str(path),'relative_path':relative,'bytes':path.stat().st_size,'sha256':h.hexdigest()})
    rows.append({'selection':choice,'files':entries})
print(json.dumps(rows,ensure_ascii=False))
'''.replace('CHOICES', repr(json.dumps(choices)))
    result = subprocess.run(SSH + ['python3 -'], input=remote_script,
                            capture_output=True, encoding='utf-8', check=True)
    bundles = json.loads(result.stdout)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'host': 'pc-cua-du',
                'source_revision_note': 'Current checkout HEAD recorded in inventory; historical per-run revision unconfirmed.',
                'bundles': bundles, 'verified': False}
    manifest_path = DESTINATION / 'TRANSFER_MANIFEST.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    for bundle in bundles:
        choice = bundle['selection']
        folder = DESTINATION / f"{choice['exp']}_{choice['model']}_seed{choice['seed']}"
        folder.mkdir(exist_ok=True)
        pending = []
        for entry in bundle['files']:
            target = folder / entry['relative_path']
            if target.exists():
                if digest(target) != entry['sha256']:
                    raise RuntimeError(f'Existing local file differs: {target}')
            else:
                pending.append(entry)
        if pending:
            mapping = {entry['remote_path'].lstrip('/'): entry for entry in pending}
            command = 'tar -c -f - -C / -- ' + ' '.join(shlex.quote(name) for name in mapping)
            print(f"Downloading {choice['exp']}: {len(pending)} files, {sum(e['bytes'] for e in pending)/1e6:.1f} MB", flush=True)
            process = subprocess.Popen(SSH + [command], stdout=subprocess.PIPE)
            try:
                with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                    for member in archive:
                        name = PurePosixPath(member.name).as_posix()
                        if name not in mapping or not member.isfile():
                            raise RuntimeError(f'Unexpected archive member: {name}')
                        entry = mapping[name]
                        target = folder / entry['relative_path']
                        target.parent.mkdir(parents=True, exist_ok=True)
                        partial = target.with_name(target.name + '.partial')
                        h = hashlib.sha256()
                        with archive.extractfile(member) as source, partial.open('wb') as output:
                            for block in iter(lambda: source.read(1024 * 1024), b''):
                                h.update(block)
                                output.write(block)
                        if partial.stat().st_size != entry['bytes'] or h.hexdigest() != entry['sha256']:
                            raise RuntimeError(f'Transfer hash mismatch: {name}')
                        partial.replace(target)
            finally:
                process.stdout.close()
            if process.wait() != 0:
                raise RuntimeError('Remote transfer failed')
        for entry in bundle['files']:
            target = folder / entry['relative_path']
            entry['local_path'] = str(target.relative_to(DESTINATION))
            entry['local_sha256'] = digest(target)
            if entry['local_sha256'] != entry['sha256']:
                raise RuntimeError(f'Final hash mismatch: {target}')
        print(f"Verified {choice['exp']}", flush=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest['verified'] = True
    manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"All bundles verified: {manifest_path}", flush=True)


if __name__ == '__main__':
    main()
