"""Small reproducibility entry point around the original TEXTRON pipeline."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

from src.image_files import IMAGE_SUFFIXES, is_image_file

ROOT = Path(__file__).resolve().parents[1]


class _Termination(Exception):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(f'Ejecución interrumpida por señal {signum}')


def _run_worker(command, **kwargs):
    """Own the inference process group and reap it on cancellation."""
    def terminated(signum, frame):
        raise _Termination(signum)

    with subprocess.Popen(command, start_new_session=(os.name == 'posix'), **kwargs) as process:
        previous = signal.signal(signal.SIGTERM, terminated)
        try:
            return subprocess.CompletedProcess(command, process.wait())
        except BaseException:
            try:
                if os.name == 'posix':
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                if os.name == 'posix':
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)


def _cache_inventory(cache):
    # Exact files for the explicitly selected architectures in docTR 1.1.0.
    files = []
    for name in ['db_resnet50-79bd7d70.pt', 'crnn_vgg16_bn-0417f351.pt']:
        path = cache / 'models' / name
        item = {'file': str(Path('models') / name)}
        try:
            item.update(sha256=sha256(path), bytes=path.stat().st_size)
        except OSError as exc:
            item['error'] = f'{type(exc).__name__}: {exc}'
        files.append(item)
    return {'path': str(cache.resolve()), 'files': files}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def select_images(directory, limit=None):
    if limit is not None and limit <= 0:
        raise ValueError('El límite debe ser positivo')
    paths = sorted(p for p in Path(directory).iterdir() if is_image_file(p))
    if not paths:
        raise ValueError('No se encontraron imágenes')
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError('Nombres base ambiguos: dos imágenes producirían el mismo archivo de cajas')
    return paths[:limit] if limit is not None else paths


def _save_record(run_dir, record):
    target = run_dir / 'run.json'
    temporary = run_dir / '.run.json.tmp'
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(target)


def prepare_run(input_dir, params, output_root, run_id, limit=None, ground_truth_dir=None):
    """Snapshot selected inputs into a newly created run; never alter the originals."""
    from PIL import Image

    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', run_id):
        raise ValueError('Identificador de ejecución inválido')
    params = Path(params).resolve()
    if not params.is_file():
        raise ValueError(f'Faltan parámetros CAGE: {params}')
    paths = select_images(input_dir, limit)
    if ground_truth_dir is not None:
        ground_truth_dir = Path(ground_truth_dir).resolve()
        for source in paths:
            if not (ground_truth_dir / (source.stem + '.txt')).is_file():
                raise ValueError(f'Falta anotación independiente para {source.name}')
    run_dir = Path(output_root).resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {'run_id': run_id, 'status': 'preparing', 'metrics': None, 'inputs': [],
              'started_at': datetime.now(timezone.utc).isoformat(),
              'cage_params': {'source': str(params), 'sha256': sha256(params),
                              'provenance': 'local checkpoint; publication provenance unverified'},
              'ground_truth': None, 'normalization': 'RGB PNG; alpha composited on white; original dimensions'}
    _save_record(run_dir, record)
    try:
        image_dir = run_dir / 'input/images'
        image_dir.mkdir(parents=True)
        (run_dir / 'params').mkdir()
        shutil.copyfile(params, run_dir / 'params/cage.pkl')
        if ground_truth_dir is not None:
            (run_dir / 'input/txt').mkdir()
            record['ground_truth'] = {'source': str(ground_truth_dir), 'format': 'text x y width height', 'files': []}
        for source in paths:
            normalized_name = source.stem + '.png'
            target = image_dir / normalized_name
            with Image.open(source) as image:
                if getattr(image, 'n_frames', 1) != 1:
                    raise ValueError(f'Se requiere una imagen de una sola página: {source.name}')
                mode, size = image.mode, image.size
                if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
                    rgba = image.convert('RGBA')
                    normalized = Image.new('RGBA', image.size, 'white')
                    normalized.alpha_composite(rgba)
                    normalized = normalized.convert('RGB')
                else:
                    normalized = image.convert('RGB')
                normalized.save(target)
            record['inputs'].append({'source': str(source.resolve()), 'original_name': source.name,
                                     'original_sha256': sha256(source), 'original_mode': mode,
                                     'size': list(size), 'normalized_name': normalized_name,
                                     'normalized_sha256': sha256(target)})
            if ground_truth_dir is not None:
                annotation = ground_truth_dir / (source.stem + '.txt')
                shutil.copyfile(annotation, run_dir / 'input/txt' / annotation.name)
                record['ground_truth']['files'].append({'name': annotation.name, 'sha256': sha256(annotation)})
        record['status'] = 'prepared'
        _save_record(run_dir, record)
    except (Exception, KeyboardInterrupt) as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        _save_record(run_dir, record)
        raise
    return run_dir, record


def _configuration():
    keys = {'lab_funcs', 'QUALITY_GUIDE', 'WIDTH_THRESHOLD', 'HEIGHT_THRESHOLD',
            'CONTOUR_THICKNESS', 'SEGMENT_THICKNESS', 'LUMINOSITY'}
    result = {}
    for node in ast.parse((ROOT / 'src/config.py').read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in keys:
                    result[target.id] = ast.literal_eval(node.value)
    return result


def _source_metadata():
    def git(*args):
        result = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    packages = {}
    for name in ['torch', 'torchvision', 'numpy', 'pandas', 'scipy', 'scikit-image',
                 'opencv-python', 'python-doctr', 'pytesseract', 'scikit-learn']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'commit': git('rev-parse', 'HEAD'), 'status': git('status', '--porcelain'),
            'spear_commit': git('-C', 'spear', 'rev-parse', 'HEAD'),
            'source_diff': git('diff', 'HEAD', '--', 'src', 'main.py', 'metrics', 'run_baseline.py'),
            'python': sys.version, 'interpreter': sys.executable, 'packages': packages}


def run_baseline(argv=None):
    parser = argparse.ArgumentParser(description='TEXTRON: ejecución aislada y reproducible del baseline.')
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'data/eurekalab/textron-devanagari-3/images',
                        help='Default: public benchmark created by scripts/prepare_benchmark.py')
    parser.add_argument('--params', type=Path, default=ROOT / 'results/params/SAP_8LF_params.pkl')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results/baseline')
    parser.add_argument('--ground-truth-dir', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--run-id', default=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8])
    parser.add_argument('--model-cache', type=Path, default=ROOT / '.cache/doctr')
    parser.add_argument('--analyze-lfs', action='store_true', help='Análisis adicional; no cambia las detecciones')
    parser.add_argument('--fusion', choices=['reference', 'patterns', 'cage-connected'], default='reference',
                        help='CAGE fusion: reference, exact pattern table, or connected 1100 agreement')
    parser.add_argument('--save-patterns', action='store_true',
                        help='Save four-signal pattern codes for reproducible analysis')
    parser.add_argument('--binarization', choices=['otsu', 'sauvola'], default='otsu',
                        help='Page binarization for the contour and segmentation signals (experimental)')
    parser.add_argument('--sauvola-window', type=int, default=25)
    parser.add_argument('--sauvola-k', type=float, default=0.2)
    parser.add_argument('--tesseract-lang', help='Tesseract language, e.g. hin (default: Tesseract default, eng)')
    parser.add_argument('--nested-containment', type=float,
                        help='Experimental: drop boxes lying at least this fraction inside a larger box')
    args = parser.parse_args(argv)
    if args.save_patterns and args.fusion == 'reference':
        parser.error('--save-patterns requires a pattern-based fusion mode')
    try:
        run_dir, record = prepare_run(args.input_dir, args.params, args.output_root,
                                      args.run_id, args.limit, args.ground_truth_dir)
    except (OSError, ValueError) as exc:
        print(f'No se puede preparar la ejecución: {exc}', file=sys.stderr)
        return 2
    started = time.perf_counter()
    try:
        config = _configuration()
        config.update(device='cpu', seed=0, det_arch='db_resnet50', reco_arch='crnn_vgg16_bn',
                      analyze_lfs=args.analyze_lfs, fusion=args.fusion, save_patterns=args.save_patterns,
                      binarization=args.binarization, tesseract_lang=args.tesseract_lang,
                      nested_containment=args.nested_containment)
        if args.binarization == 'sauvola':
            config.update(sauvola_window=args.sauvola_window, sauvola_k=args.sauvola_k)
        record.update(status='running', configuration=config, environment=_source_metadata())
        _save_record(run_dir, record)
        env = os.environ.copy()
        native = Path(sys.prefix) / 'native'
        env.update(TEXTRON_INPUT_DATA_DIR=str(run_dir / 'input'),
                   TEXTRON_RESULTS_DATA_DIR=str(run_dir / 'output'),
                   TEXTRON_PARAMS_FILE=str(run_dir / 'params/cage.pkl'),
                   TEXTRON_SAVE_PATTERNS=str(int(args.save_patterns)),
                   TEXTRON_FUSION=args.fusion, TEXTRON_ANALYZE_LFS='1' if args.analyze_lfs else '0',
                   TEXTRON_BINARIZATION=args.binarization, TEXTRON_SAUVOLA_WINDOW=str(args.sauvola_window),
                   TEXTRON_SAUVOLA_K=str(args.sauvola_k), TEXTRON_TESSERACT_LANG=args.tesseract_lang or '',
                   TEXTRON_NESTED_CONTAINMENT='' if args.nested_containment is None else str(args.nested_containment),
                   TEXTRON_GROUND_TRUTH_AVAILABLE='0', TEXTRON_DEVICE='cpu',
                   CUDA_VISIBLE_DEVICES='',
                   DOCTR_CACHE_DIR=str(args.model_cache.resolve()),
                   MPLCONFIGDIR=str(ROOT / '.cache/matplotlib'),
                   XDG_CACHE_HOME=str(ROOT / '.cache'),
                   PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        if (native / 'bin/tesseract').is_file():
            env['PATH'] = str(native / 'bin') + os.pathsep + env.get('PATH', '')
            env['TESSDATA_PREFIX'] = str(native / 'share/tessdata')
        record['tesseract'] = {'executable': shutil.which('tesseract', path=env.get('PATH')),
                               'tessdata_prefix': env.get('TESSDATA_PREFIX')}
        with (run_dir / 'inference.log').open('w') as log:
            result = _run_worker([sys.executable, str(ROOT / 'main.py')], cwd=run_dir,
                                 env=env, stdout=log, stderr=subprocess.STDOUT)
        record['worker_exit_code'] = result.returncode
        if result.returncode:
            raise RuntimeError(f'Inferencia fallida (exit {result.returncode}); revisar inference.log')
        names = [row['normalized_name'] for row in record['inputs']]
        det_dir = run_dir / 'output/txt/devanagari'
        predictions = []
        for name in names:
            boxes = det_dir / (Path(name).stem + '.txt')
            overlay = run_dir / 'output/predictions/devanagari' / (Path(name).stem + '_pred.jpg')
            if not boxes.is_file() or not overlay.is_file():
                raise RuntimeError(f'Faltan predicciones completas para {name}')
            predictions.append({'image': name, 'boxes': len(boxes.read_text().splitlines()),
                                'file': str(boxes.relative_to(run_dir)), 'sha256': sha256(boxes),
                                'overlay': str(overlay.relative_to(run_dir))})
        record['predictions'] = predictions
        if args.ground_truth_dir is not None:
            from metrics.evaluate import evaluate_directories
            record['metrics'] = evaluate_directories(run_dir / 'input/txt', det_dir, names)
        model_info = run_dir / 'model_info.json'
        if model_info.is_file():
            record['model_info'] = json.loads(model_info.read_text())
        record['status'] = 'completed'
        code = 0
    except (Exception, KeyboardInterrupt) as exc:
        record.update(status='failed', metrics=None, error=f'{type(exc).__name__}: {exc}')
        code = 128 + exc.signum if isinstance(exc, _Termination) else (130 if isinstance(exc, KeyboardInterrupt) else 1)
        print(record['error'], file=sys.stderr)
    record['model_cache'] = _cache_inventory(args.model_cache)
    if record['status'] == 'completed' and any('error' in item for item in record['model_cache']['files']):
        record.update(status='failed', metrics=None, error='No se pudieron registrar los hashes de los pesos utilizados')
        code = 1
    record.update(duration_seconds=time.perf_counter() - started,
                  finished_at=datetime.now(timezone.utc).isoformat())
    _save_record(run_dir, record)
    print(f"{record['status']}: {run_dir}")
    return code
