"""Install missing H200 dependencies into the existing interpreter, without upgrades."""
from importlib import metadata
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def install(arguments):
    subprocess.run([sys.executable, '-m', 'pip', 'install', *arguments], cwd=ROOT, check=True)


def setup():
    # Explicit CUDA index prevents accidentally installing CPU PyTorch on the server.
    cuda = [('torch', '2.10.0+cu128'), ('torchvision', '0.25.0+cu128')]
    missing = [f'{name}=={version}' for name, version in cuda if installed_version(name) != version]
    if missing:
        install([*missing, '--index-url', 'https://download.pytorch.org/whl/cu128'])
    if installed_version('torchcodec') not in ('0.10.0', '0.10.0+cpu'):
        install(['torchcodec==0.10.0', '--index-url', 'https://download.pytorch.org/whl/cpu', '--no-deps'])

    requirements = []
    for line in (ROOT / 'requirements-h200.txt').read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or line.startswith(('torch==', 'torchvision==', 'torchcodec==')):
            continue
        if line.startswith('-e '):
            version = installed_version('lerobot')
            if version:
                # Asking for the installed distribution with extras lets pip fill missing
                # transitive dependencies without rebuilding the editable project.
                requirements.append(f'lerobot[training,smolvla]=={version}')
            else:
                checkout = ROOT / 'lerobot'
                if not (checkout / 'pyproject.toml').is_file():
                    raise RuntimeError('LeRobot is not installed. Place the documented fork in ./lerobot first.')
                requirements.extend(['-e', str(checkout) + '[training,smolvla]'])
        else:
            requirements.append(line)
    # pip's default behavior keeps already satisfied packages; do not use --upgrade
    # or --force-reinstall. Exact pins intentionally correct incompatible versions.
    install(requirements)
    subprocess.run([sys.executable, '-m', 'pip', 'check'], cwd=ROOT, check=True)


if __name__ == '__main__':
    setup()
