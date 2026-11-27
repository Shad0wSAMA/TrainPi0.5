"""Install missing H200 dependencies into the existing interpreter, without upgrades."""
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def install(arguments):
    subprocess.run([
        'env', '-u', 'PIP_CONSTRAINT', '-u', 'PIP_BUILD_CONSTRAINT',
        sys.executable, '-m', 'pip', 'install', *arguments,
    ], cwd=ROOT, check=True)


def setup():
    # Preserve the server's existing PyTorch/CUDA stack, including through pip's
    # transitive dependency resolver. Conflicts must fail rather than downgrade it.
    torch_version = installed_version('torch')
    if torch_version is None:
        raise RuntimeError('PyTorch must already be installed; setup does not install torch.')
    protected = {'torch': torch_version}
    for name in ('torchvision', 'torchaudio', 'torchcodec'):
        version = installed_version(name)
        if version is not None:
            protected[name] = version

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
    with tempfile.TemporaryDirectory(prefix='h200_constraints_') as directory:
        constraints = Path(directory) / 'existing_torch.txt'
        constraints.write_text(''.join(f'{name}=={version}\n' for name, version in protected.items()))
        install(['--constraint', str(constraints), *requirements])
    subprocess.run([sys.executable, '-m', 'pip', 'check'], cwd=ROOT, check=True)


if __name__ == '__main__':
    setup()
