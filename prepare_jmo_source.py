"""Create a platform-specific JMO source snapshot without copying Rust caches.

Use --output for a fresh isolated source. --in-place is reserved for disposable
CI checkouts: foreign binaries are moved to build-native-foreign, never deleted.
"""
from pathlib import Path
import argparse,json,shutil
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--module',required=True,type=Path,help='Explicit Pj source directory');p.add_argument('--platform',required=True,choices=['win_amd64','linux_x86_64','macosx_x86_64','macosx_arm64']);p.add_argument('--output',type=Path);p.add_argument('--in-place',action='store_true');a=p.parse_args()
root=a.module.resolve(strict=True);package=root/'inst/python/pj_stats_rust';selected=package/a.platform
if not (root/'DESCRIPTION').is_file() or not any(line.strip()=='Package: Pj' for line in (root/'DESCRIPTION').read_text(encoding='utf-8').splitlines()):p.error('--module must point to Pj.')
if not selected.is_dir()or not any(selected.glob('pj_stats_rust.*')):p.error('Build and test the requested native platform first.')
if a.in_place:
    if a.output:p.error('Choose --output or --in-place.')
    tags=['win_amd64','linux_x86_64','macosx_x86_64','macosx_arm64']
    for child in list(package.iterdir()):
        if child.name in tags and child.name!=a.platform:
            target=root/'build-native-foreign'/child.name
            if target.exists():p.error('Foreign-binary backup exists; use a fresh CI checkout.')
            if child.is_symlink()or not child.resolve().is_relative_to(package.resolve()):p.error('Unexpected native path.')
            target.parent.mkdir(exist_ok=True);shutil.move(str(child),str(target))
    destination=root
else:
    if a.output is None:p.error('Provide --output for an isolated source.')
    destination=a.output.resolve()
    if destination==root or destination.is_relative_to(root):p.error('Place the snapshot outside the project source.')
    if destination.exists():p.error('Output must not exist.')
    destination.mkdir(parents=True)
    def ignore(directory,names):
        excluded={n for n in names if n=='__pycache__'or n.endswith(('.pyc','.pyo'))}
        if Path(directory).resolve()==package.resolve():
            excluded|={n for n in names if n!=a.platform and not n.endswith('.py')}
        return excluded
    for name in ['R','inst','jamovi','data','man']:
        if(root/name).is_dir():shutil.copytree(root/name,destination/name,ignore=ignore)
    for name in ['DESCRIPTION','NAMESPACE','COPYING','LICENSE','README.md','package.json','.Rbuildignore']:
        if(root/name).is_file():shutil.copy2(root/name,destination/name)
catalog=destination/'inst/extdata/mzPj_native_libraries.json';value=json.loads(catalog.read_text());value['libraries'][0]['supported_platforms']=[a.platform];catalog.write_text(json.dumps(value,indent=2)+'\n')
print('JMO source prepared:',destination,a.platform)
