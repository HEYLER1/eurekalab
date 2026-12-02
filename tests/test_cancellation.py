import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class CancellationTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'posix', 'Process groups require POSIX')
    def test_sigterm_stops_worker_and_persists_failed_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'images').mkdir()
            Image.new('RGB', (3, 3), 'white').save(root/'images/a.png')
            (root/'params.pkl').write_bytes(b'fixture: heavy inference replaced by live sleeper')
            worker = root/'light-worker'
            worker.write_text(f'#!{sys.executable}\nimport os,time\nfrom pathlib import Path\nPath("worker.pid").write_text(str(os.getpid()))\ntime.sleep(60)\n')
            worker.chmod(0o700)
            args = ['--input-dir', str(root/'images'), '--params', str(root/'params.pkl'),
                    '--output-root', str(root/'runs'), '--run-id', 'cancelled',
                    '--model-cache', str(root/'cache')]
            launcher = f'import src.baseline as b\nb.sys.executable={str(worker)!r}\nraise SystemExit(b.run_baseline({args!r}))'
            process = subprocess.Popen([sys.executable, '-c', launcher], cwd=ROOT,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                       start_new_session=True)
            child_pid = None
            try:
                pid_file = root/'runs/cancelled/worker.pid'
                deadline = time.monotonic()+8
                while time.monotonic() < deadline and process.poll() is None:
                    if pid_file.exists() and pid_file.read_text().strip():
                        child_pid = int(pid_file.read_text())
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(child_pid, 'The real worker must start before cancellation')
                process.terminate()
                process.communicate(timeout=10)
                self.assertNotEqual(process.returncode, 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
                record = json.loads((root/'runs/cancelled/run.json').read_text())
                self.assertEqual(record['status'], 'failed')
                self.assertIsNone(record['metrics'])
                self.assertTrue((root/'runs/cancelled/inference.log').exists())
            finally:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=10)
                if child_pid is not None:
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
