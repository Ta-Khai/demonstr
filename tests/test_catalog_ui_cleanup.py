"""Catalog routing and diagnostics placement without private model weights."""
from pathlib import Path

from app.config import digest, load_json, resource_root
from app.inference import Inference
from app.ui import MainWindow
from PySide6 import QtWidgets as W

ROOT = resource_root()


def test_exp0054_routes_to_existing_tree_backend(monkeypatch):
    catalog = load_json(ROOT / 'configs/model/catalog.json')
    entries = [entry for entry in catalog['models'] if entry['id'] == 'EXP0054']
    assert len(entries) == 1 and catalog['default'] == 'EXP0054'
    entry = entries[0]
    assert entry['name'].startswith('EXP0054 / Rig Extra Trees')
    manifest = ROOT / 'configs/model' / entry['manifest']
    data = load_json(manifest)
    assert data['backend_type'] == 'rig_extra_trees_v1'
    assert (manifest.parent / data['original_joblib']).resolve() == ROOT / 'checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1.joblib'
    assert (manifest.parent / data['portable_forest']).resolve() == ROOT / 'checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1_portable.npz'
    # Exercise Inference's real backend dispatch without needing private files.
    import app.rig_model
    sentinel = object()
    monkeypatch.setattr(app.rig_model, 'RigExtraTrees', lambda path: sentinel)
    assert Inference(manifest) is sentinel
    assert not list((ROOT / 'configs/model/selected').glob('EXP0054.*'))
    for e in catalog['models']:
        if e['input_type'] == 'xyz_stats18':
            continue
        path = ROOT / 'configs/model' / e['manifest']
        m = load_json(path)
        transfer = path.parent / m['transfer_manifest']
        assert digest(transfer) == m['transfer_manifest_sha256']
        assert all(b['selection']['exp'] != 'EXP0054' for b in load_json(transfer)['bundles'])
        assert digest(path.parent / m['run_config']) == m['run_config_sha256']


def test_main_monitor_hides_diagnostics_but_details_keeps_them(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    window = MainWindow(tmp_path)
    window.show()
    window.notice.setText('Invalid data detected — see Details.')
    window.notice.show()
    window.signal_profile = {'mode': 'vertical'}
    window.refresh_signal_label()
    app.processEvents()
    assert window.select_model.isVisible()
    assert not window.model_label.isVisible()
    assert not window.notice.isVisible()
    assert not window.signal_label.isVisible()
    assert window.catalog.count() == 6
    index = window.catalog.findText('EXP0054 / Rig Extra Trees v1 / XYZ / 3 classes')
    assert Path(window.catalog.itemData(index)) == ROOT / 'configs/model/rig_extra_trees_v1/manifest.json'
    window.open_details()
    app.processEvents()
    assert window.model_label.isVisible() and window.notice.isVisible() and window.signal_label.isVisible()
    assert 'Invalid data detected' in window.notice.text()
    window.details_dialog.hide()
    app.processEvents()
    assert not window.notice.isVisible()
    window.close()
