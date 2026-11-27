import unittest
from unittest.mock import patch

from scripts import setup_h200


class SetupH200Test(unittest.TestCase):
    def test_existing_cuda_and_lerobot_are_not_reinstalled(self):
        versions = {'torch': '2.15.0+cu132', 'torchvision': '0.30.0+cu132',
                    'torchcodec': '0.10.0+cpu', 'lerobot': '0.7.1'}
        captured = []
        def capture(arguments):
            from pathlib import Path
            captured.append(Path(arguments[1]).read_text())
        with patch.object(setup_h200, 'installed_version', side_effect=versions.get), \
                patch.object(setup_h200, 'install', side_effect=capture) as install, \
                patch.object(setup_h200.subprocess, 'run'):
            setup_h200.setup()
        install.assert_called_once()
        requirements = install.call_args.args[0]
        self.assertIn('lerobot[training,smolvla]==0.7.1', requirements)
        self.assertNotIn('-e', requirements)
        self.assertFalse(any(arg.startswith(('torch==', 'torchvision==', 'torchcodec==')) for arg in requirements))
        self.assertNotIn('--upgrade', requirements)
        self.assertNotIn('--force-reinstall', requirements)
        self.assertIn('torch==2.15.0+cu132\n', captured[0])
        self.assertIn('torchvision==0.30.0+cu132\n', captured[0])
        self.assertIn('torchcodec==0.10.0+cpu\n', captured[0])

    def test_missing_torch_fails_without_installing_it(self):
        with patch.object(setup_h200, 'installed_version', return_value=None), \
                patch.object(setup_h200, 'install') as install, \
                patch.object(setup_h200.subprocess, 'run'):
            with self.assertRaisesRegex(RuntimeError, 'does not install torch'):
                setup_h200.setup()
        install.assert_not_called()
