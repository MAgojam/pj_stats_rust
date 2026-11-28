"""Explicitly stage a tested native artifact into a Pj source tree."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module', type=Path, required=True)
    parser.add_argument('--artifact', type=Path, required=True, help='Platform directory containing BUILD_NATIVE.json')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--python-layer', action='store_true',
                        help='Also stage __init__.py and pj_helpers.py from python/pj_stats_rust (with backup).')
    args = parser.parse_args()
    root = args.module.resolve(strict=True)
    artifact = args.artifact.resolve(strict=True)
    if not (root / 'DESCRIPTION').is_file() or 'Package: Pj' not in (root / 'DESCRIPTION').read_text(encoding='utf-8').splitlines():
        parser.error('--module must identify the Pj source tree.')
    report = json.loads((artifact / 'BUILD_NATIVE.json').read_text(encoding='utf-8'))
    tag = report['platform']
    names = {'win_amd64': 'pj_stats_rust.pyd', 'linux_x86_64': 'pj_stats_rust.abi3.so',
             'macosx_x86_64': 'pj_stats_rust.abi3.so', 'macosx_arm64': 'pj_stats_rust.abi3.so'}
    if tag not in names or report.get('binary') != names[tag] or report.get('tests') != 'PASSED':
        parser.error('Unsupported artifact or tests not PASSED.')
    binary = artifact / names[tag]
    if binary.is_symlink() or hashlib.sha256(binary.read_bytes()).hexdigest() != report['sha256']:
        parser.error('Artifact checksum/path mismatch.')
    catalog = json.loads((root / 'inst/extdata/mzPj_native_libraries.json').read_text(encoding='utf-8'))
    library = next(row for row in catalog['libraries'] if row['module'] == 'pj_stats_rust')
    if library['version'] != report['version'] or tag not in library['supported_platforms']:
        parser.error('Pj catalog version/platform does not match. Review the integration before staging.')
    destination = root / 'inst/python/pj_stats_rust' / tag / binary.name
    if not destination.resolve().is_relative_to(root) or destination.is_symlink():
        parser.error('Unexpected destination path.')
    print(('Would stage: ' if args.dry_run else 'Staging: ') + str(destination))
    layer = []
    if report.get('requiresPythonLayer') and not args.python_layer:
        parser.error('This artifact requires its tested Python layer. Add --python-layer.')
    if args.python_layer:
        source = artifact / 'python'
        package = root / 'inst/python/pj_stats_rust'
        layer = [(source / name, package / name) for name in ('__init__.py', 'pj_helpers.py')]
        for origin, target in layer:
            if not origin.is_file() or target.is_symlink() or not target.resolve().is_relative_to(root):
                parser.error('Unexpected Python layer path: ' + str(target))
            if hashlib.sha256(origin.read_bytes()).hexdigest() != report.get('pythonFiles', {}).get(origin.name):
                parser.error('Python-layer checksum mismatch. Rebuild and test the artifact.')
            print(('Would stage: ' if args.dry_run else 'Staging: ') + str(target))
    if args.dry_run:
        return
    backup = Path(__file__).resolve().parents[1] / 'dist/staging-backups' / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f') / tag
    backup.mkdir(parents=True)
    if destination.exists():
        shutil.copy2(destination, backup / binary.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, destination)
    shutil.copy2(artifact / 'BUILD_NATIVE.json', backup / 'STAGED_BUILD.json')
    for origin, target in layer:
        if target.exists():
            shutil.copy2(target, backup / ('python_' + target.name))
        shutil.copy2(origin, target)
    print('Native binary staged. Rebuild and test the Pj JMO separately; no JMO was modified.')


if __name__ == '__main__':
    main()
