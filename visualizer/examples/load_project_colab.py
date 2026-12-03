# Upload the updated occudo_execution_lab.zip from this chat.
import io, sys, zipfile, importlib.util
from pathlib import Path
from google.colab import files
uploaded = files.upload()
archives = [name for name in uploaded if name.lower().endswith('.zip')]
if len(archives) != 1:
    raise ValueError('Upload exactly one updated project ZIP.')
PROJECT_PARENT = Path('/content/occudo_execution_v10')
PROJECT_PARENT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(uploaded[archives[0]])) as archive:
    if 'occudo_replay/hft/v10_bridge.py' not in archive.namelist():
        raise ValueError('This is not the updated execution project ZIP.')
    for member in archive.infolist():
        if Path(member.filename).is_absolute() or '..' in Path(member.filename).parts:
            raise ValueError('Unexpected path in project ZIP.')
    archive.extractall(PROJECT_PARENT)
PROJECT_DIR = PROJECT_PARENT / 'occudo_replay'
sys.path.insert(0, str(PROJECT_DIR))
# Reload only the execution package if an older version was already imported.
for name in list(sys.modules):
    if name == 'hft' or name.startswith('hft.'):
        del sys.modules[name]
if importlib.util.find_spec('pyarrow') is None:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pyarrow'])
from hft.v10_bridge import discover_runs, export_v10_bundle
print('Execution integration loaded:', PROJECT_DIR)
