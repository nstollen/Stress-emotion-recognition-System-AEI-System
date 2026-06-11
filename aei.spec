# aei.spec
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# Collect all necessary data files
datas = [
    ('templates', 'templates'),
    ('static', 'static'),
    ('saved_models', 'saved_models'),
    ('utils', 'utils'),
    ('models', 'models'),
]

# Collect transformers and tokenizers data files
datas += collect_data_files('transformers')
datas += collect_data_files('tokenizers')
datas += collect_data_files('datasets')

hidden_imports = [
    'flask',
    'transformers',
    'transformers.models.bert',
    'transformers.models.bert.modeling_bert',
    'transformers.models.bert.tokenization_bert',
    'tokenizers',
    'torch',
    'torch.nn',
    'numpy',
    'sklearn',
    'sklearn.metrics',
    'datasets',
    'safetensors',
    'safetensors.torch',
    'accelerate',
    'werkzeug',
    'werkzeug.serving',
    'werkzeug.debug',
    'jinja2',
    'click',
    'itsdangerous',
]

hidden_imports += collect_submodules('transformers')
hidden_imports += collect_submodules('torch')

a = Analysis(
    ['run.py'],
    pathex=[os.getcwd()],
    binaries=[],
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'PIL', 'cv2', 'notebook', 'IPython'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AEI_System',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,      # shows a terminal window so you can see errors
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='AEI_System',
)
