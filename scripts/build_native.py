"""Build and validate one native target without installing into Python or Pj."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TEST_SUITES = ('test_native.py', 'test_repeated.py', 'test_helpers.py',
               'test_bootstrap_ci.py', 'test_distributions.py', 'test_contingency.py',
               'test_regression_multipla.py', 'test_presupposti.py', 'test_non_parametrici.py',
               'test_audit_regressions.py', 'test_effects_resampling.py', 'test_extensions.py', 'test_examples.py')


def source_digest():
    digest = hashlib.sha256()
    for path in sorted([ROOT / 'Cargo.toml', ROOT / 'Cargo.lock', ROOT / 'COPYING',
                        ROOT / 'build_native.py', ROOT / 'prepare_jmo_source.py',
                        *ROOT.glob('src/**/*.rs'), *ROOT.glob('python/pj_stats_rust/*.py'),
                        *ROOT.glob('scripts/*.py'),
                        *ROOT.glob('examples/*.py'),
                        *(p for p in ROOT.glob('tests/**/*') if p.is_file()
                          and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo'))],
                       key=lambda path: path.relative_to(ROOT).as_posix()):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


def prepare_macos_binary(binary, env):
    # Modificare l'install name prima della firma; verificare il risultato reale.
    name = '@rpath/pj_stats_rust.abi3.so'
    subprocess.run(['install_name_tool', '-id', name, str(binary)], env=env, check=True)
    subprocess.run(['codesign', '--force', '--sign', '-', str(binary)], env=env, check=True)
    actual = subprocess.check_output(['otool', '-D', str(binary)], env=env, text=True).splitlines()
    if len(actual) != 2 or actual[1].strip() != name:
        raise RuntimeError('Unexpected macOS install name: ' + repr(actual))
    subprocess.run(['codesign', '--verify', '--strict', str(binary)], env=env, check=True)
    return dict(installName=name, signature='ad-hoc', verified=True,
                quarantinedBrowserSideloadTested=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--target-dir', type=Path, default=ROOT / 'target')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist')
    args = parser.parse_args()
    arch = platform.machine().lower()
    if sys.maxsize <= 2**32 or platform.python_implementation() != 'CPython':
        parser.error('A supported 64-bit CPython interpreter is required.')
    if sys.platform == 'win32' and arch in ('amd64', 'x86_64'):
        target, binary, tag, suffix = 'x86_64-pc-windows-msvc', 'pj_stats_rust.dll', 'win_amd64', '.pyd'
    elif sys.platform == 'linux' and arch in ('amd64', 'x86_64'):
        target, binary, tag, suffix = 'x86_64-unknown-linux-gnu', 'libpj_stats_rust.so', 'linux_x86_64', '.abi3.so'
    elif sys.platform == 'darwin' and arch in ('x86_64', 'arm64', 'aarch64'):
        arm = arch in ('arm64', 'aarch64')
        target = 'aarch64-apple-darwin' if arm else 'x86_64-apple-darwin'
        binary, tag, suffix = 'libpj_stats_rust.dylib', 'macosx_arm64' if arm else 'macosx_x86_64', '.abi3.so'
    else:
        parser.error('Unsupported native platform or architecture.')
    executable = 'cargo.exe' if sys.platform == 'win32' else 'cargo'
    native_bin = Path(os.environ.get('CARGO_HOME', str(Path.home() / '.cargo'))) / 'bin'
    cargo = str(native_bin / executable) if (native_bin / executable).is_file() else shutil.which(executable)
    if not cargo:
        parser.error('Cargo is required on PATH.')
    env = dict(os.environ, PYO3_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE='1')
    env['PATH'] = str(Path(cargo).parent) + os.pathsep + env.get('PATH', '')
    if sys.platform == 'darwin':
        env['RUSTFLAGS'] = (env.get('RUSTFLAGS', '') + ' -C link-arg=-undefined -C link-arg=dynamic_lookup').strip()
    target_dir = args.target_dir.resolve()
    initial_digest = source_digest()
    command = [cargo, 'build', '--release', '--locked', '--target', target,
               '--target-dir', str(target_dir), '--manifest-path', str(ROOT / 'Cargo.toml')]
    if args.offline:
        command.append('--offline')
    unit_command = command.copy()
    # Tests are executables and must link libpython. Unix extension modules
    # intentionally leave Python symbols to their host interpreter instead.
    unit_command[1:2] = ['test', '--lib', '--no-default-features']
    subprocess.run(unit_command, env=env, check=True)
    subprocess.run(command, env=env, check=True)
    compiled = target_dir / target / 'release' / binary
    macos_validation = prepare_macos_binary(compiled, env) if sys.platform == 'darwin' else None
    version = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / 'Cargo.toml').read_text(encoding='utf-8'), re.M).group(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    filename = 'pj_stats_rust' + suffix
    with tempfile.TemporaryDirectory(prefix='native-check-', dir=output) as temporary:
        candidate = Path(temporary) / 'pj_stats_rust'
        (candidate / tag).mkdir(parents=True)
        for name in ('__init__.py','pj_helpers.py'):
            (candidate/name).write_bytes((ROOT/'python/pj_stats_rust'/name).read_bytes().replace(b'\r\n',b'\n'))
        shutil.copy2(compiled, candidate / tag / filename)
        env['PJ_NATIVE_PATH'] = str(candidate.parent)
        for test in TEST_SUITES:
            subprocess.run([sys.executable, '-B', str(ROOT / 'tests' / test)], env=env, check=True)
        if source_digest() != initial_digest:
            raise RuntimeError('Source/test inputs changed during build. Use a fixed snapshot.')
        destination = output / tag
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / filename).exists():
            backup = output / 'backups' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
            backup.mkdir(parents=True)
            for name in (filename, 'BUILD_NATIVE.json'):
                if (destination / name).exists():
                    shutil.copy2(destination / name, backup / name)
        shutil.copy2(compiled, destination / filename)
        layer = destination / 'python'
        layer.mkdir(exist_ok=True)
        for name in ('__init__.py', 'pj_helpers.py'):
            shutil.copy2(candidate / name, layer / name)
        package = output / 'python/pj_stats_rust'
        (package / tag).mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate / '__init__.py', package / '__init__.py')
        shutil.copy2(candidate / 'pj_helpers.py', package / 'pj_helpers.py')
        shutil.copy2(compiled, package / tag / filename)
    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    git_root = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True, text=True)
    own_checkout = git_root.returncode == 0 and Path(git_root.stdout.strip()).resolve() == ROOT.resolve()
    git_status = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'], capture_output=True, text=True) if own_checkout else None
    python_files = {name: hashlib.sha256((destination / 'python' / name).read_bytes()).hexdigest()
                    for name in ('__init__.py', 'pj_helpers.py')}
    report = {'version': version, 'platform': tag, 'target': target, 'python': sys.version,
              'rust': subprocess.check_output(['rustc', '--version'], env=env, text=True).strip(),
              'sourceCommit': commit.stdout.strip() if own_checkout and commit.returncode == 0 else None,
              'sourceDirty': bool(git_status.stdout.strip()) if git_status is not None else None,
              'sourceDigest': initial_digest, 'sha256': hashlib.sha256((destination / filename).read_bytes()).hexdigest(),
              'pythonFiles': python_files, 'requiresPythonLayer': True, 'macosValidation': macos_validation,
              'binary': filename, 'tests': 'PASSED', 'rustUnitTests': 'PASSED', 'suites': list(TEST_SUITES),
              'installedIntoPj': False}
    (destination / 'BUILD_NATIVE.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Native build and numerical references PASSED:', destination)


if __name__ == '__main__':
    main()
