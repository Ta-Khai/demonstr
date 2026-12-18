"""Rendered widget evidence; never opens a physical port or enables inference."""
import json
from pathlib import Path
from .integration_ui import SensorSetup,CompareDialog


def capture_ui(qt,window,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    checks=[]
    for width,height in ((1366,697),(910,441),(520,420)):
        window.resize(width,height);qt.processEvents();qt.processEvents()
        assert window.scroll.horizontalScrollBar().maximum()==0
        window.grab().save(str(output/f"monitor_{width}.png"))
        checks.append({"logical_size":[width,height],"horizontal_scroll":window.scroll.horizontalScrollBar().maximum(),"vertical_scroll":window.scroll.verticalScrollBar().maximum()})
    for cls,name in ((SensorSetup,"sensor_setup"),(CompareDialog,"compare")):
        dialog=cls(window);dialog.resize(600,440);dialog.show();qt.processEvents()
        button=dialog.apply if cls is SensorSetup else dialog.start
        assert dialog.rect().contains(button.mapTo(dialog,button.rect().bottomRight()))
        dialog.grab().save(str(output/f"{name}.png"));dialog.reject()
    screen=qt.primaryScreen()
    (output/"ui.json").write_text(json.dumps({"checks":checks,"screen_logical":[screen.size().width(),screen.size().height()],"dpr":screen.devicePixelRatio(),"catalog_items":window.catalog.count(),"signal_default":window.signal_profile,"experimental_default":window.experimental_enabled,"scope":"Programmatic Qt rendering/layout checks; no Windows input automation, no serial opened"},indent=2))
