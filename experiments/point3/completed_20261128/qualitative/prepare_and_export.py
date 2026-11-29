"""Colab entry point for a separate, verified three-hypothesis geometry export."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

SHARED = Path('/content/drive/MyDrive/Point3_Hypothesis54')
BUNDLE_HASH = '04096da1573e2e355b499ab83a1dc5fcd84ef088343fcaa13ff8633cd9b29020'
BUNDLE = SHARED / ('point3_shared54_source_' + BUNDLE_HASH[:12] + '.zip')
SOURCE = Path('/content') / ('point3_shared54_source_' + BUNDLE_HASH[:12])
STUDY_ROOT = SHARED / 'results/hypotheses54_04096da1573e_cal18_v1'
OUTPUT = SHARED / 'qualitative/hypotheses_comparison_v1'
WORK = Path('/content/adaptiveattend_point3')
EVAL_PY = WORK / 'envs/vggt/bin/python'
SAM_PY = WORK / 'envs/sam3/bin/python'
DEADLINE = time.monotonic() + 3 * 3600


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hypotheses', nargs='+', choices=['H1', 'H2', 'H3'], default=['H1', 'H2', 'H3'])
    hypotheses = parser.parse_args().hypotheses
    cases = json.loads(Path(__file__).with_name('cases.json').read_text())
    assert SHARED.is_dir(), 'Mount Google Drive before launching the export.'
    nvidia_smi = shutil.which('nvidia-smi')
    assert nvidia_smi, 'The runtime must have an allocated NVIDIA L4 GPU.'
    gpu = subprocess.check_output(
        [nvidia_smi, '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    assert gpu == 'NVIDIA L4', ('Use the original L4 hardware.', gpu)
    gpu_jobs = subprocess.check_output(
        [nvidia_smi, '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert not gpu_jobs, 'Another process is using the GPU; let it finish before exporting.'
    assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == BUNDLE_HASH
    with zipfile.ZipFile(BUNDLE) as archive:
        assert archive.testzip() is None
        for entry in archive.infolist():
            destination = (SOURCE / entry.filename).resolve()
            assert destination.is_relative_to(SOURCE.resolve())
            if entry.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            payload = archive.read(entry)
            if destination.exists():
                assert destination.read_bytes() == payload, ('Source changed', str(destination))
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(SOURCE / 'experiments/point3/shared54'),
                   str(SOURCE / 'experiments/point3'), str(SOURCE)]
    from gpu_setup import setup_for
    from notebook_setup import SETUP

    expected = json.loads((STUDY_ROOT / 'H1/execution_environment.json').read_text())['packages']
    for h in hypotheses:
        assert json.loads((STUDY_ROOT / h / 'execution_environment.json').read_text())['packages'] == expected
    constraints = OUTPUT / 'export_constraints.txt'
    constraints.write_text(''.join(name + '==' + expected[name] + '\n'
                                  for name in ('numpy', 'scipy', 'open3d', 'safetensors')))
    setup = setup_for(SETUP, 'evaluation')
    setup = setup.replace(
        "['numpy==2.2.6', 'safetensors', '-r', SOURCE / 'requirements.txt']",
        "['--constraint', CONSTRAINTS, 'numpy==2.2.6', 'safetensors', '-r', SOURCE / 'requirements.txt']")
    setup = setup.replace(
        "sam_probe = (",
        "eval_probe += ';import importlib.metadata as md;expected=' + repr(EXPECTED) + "
        "';actual={k:md.version(k) for k in expected};assert actual==expected,(actual,expected)'\n"
        "sam_probe = (", 1)
    namespace = {**globals(), 'CONSTRAINTS': constraints, 'EXPECTED': expected}
    exec(compile(setup, '<original-evaluation-setup-with-version-constraints>', 'exec'), namespace)
    exporter = Path(__file__).with_name('export_geometry.py')
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES='0', PYTHONHASHSEED='1729')
    for h in hypotheses:
        case_output = SHARED / 'qualitative' / cases[h]['output_folder']
        progress = {'status': 'exporting', 'hypothesis': h, 'scene': cases[h]['scene']}
        (OUTPUT / 'export_status.json').write_text(json.dumps(progress, indent=2))
        print('EXPORT_CASE', h, cases[h]['scene'], flush=True)
        command = [str(EVAL_PY), '-u', str(exporter), '--hypothesis', h,
                   '--source', str(SOURCE), '--study-root', str(STUDY_ROOT),
                   '--output', str(case_output)]
        subprocess.run(command, cwd=SOURCE, env=environment, check=True)
    (OUTPUT / 'export_status.json').write_text(json.dumps({'status': 'complete', 'hypotheses': hypotheses}))
    print('ALL_REQUESTED_EXPORTS_VERIFIED', hypotheses, flush=True)


if __name__ == '__main__':
    import fcntl
    assert (STUDY_ROOT / 'H1/execution_environment.json').is_file(), 'Mount the study Google Drive first.'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    local_lock = Path('/content/point3_visual_export/export.lock')
    local_lock.parent.mkdir(parents=True, exist_ok=True)
    with local_lock.open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except Exception as error:
            (OUTPUT / 'export_status.json').write_text(json.dumps({
                'status': 'failed', 'error': type(error).__name__, 'message': str(error)
            }, indent=2))
            raise
