import unittest
from unittest.mock import patch

from scripts import setup_h200


class SetupH200Test(unittest.TestCase):
    def test_existing_cuda_and_lerobot_are_not_reinstalled(self):
        versions = {'torch': '2.10.0+cu128', 'torchvision': '0.25.0+cu128',
                    'torchcodec': '0.10.0+cpu', 'lerobot': '0.7.1'}
        with patch.object(setup_h200, 'installed_version', side_effect=versions.get), \
                patch.object(setup_h200, 'install') as install, \
                patch.object(setup_h200.subprocess, 'run'):
            setup_h200.setup()
        install.assert_called_once()
        requirements = install.call_args.args[0]
        self.assertIn('lerobot[training,smolvla]==0.7.1', requirements)
        self.assertNotIn('-e', requirements)
        self.assertFalse(any(arg.startswith(('torch==', 'torchvision==', 'torchcodec==')) for arg in requirements))
        self.assertNotIn('--upgrade', requirements)
        self.assertNotIn('--force-reinstall', requirements)

    def test_cpu_torch_is_replaced_with_cuda_wheels(self):
        versions = {'torch': '2.10.0+cpu', 'torchvision': '0.25.0+cpu', 'lerobot': '0.7.1'}
        with patch.object(setup_h200, 'installed_version', side_effect=versions.get), \
                patch.object(setup_h200, 'install') as install, \
                patch.object(setup_h200.subprocess, 'run'):
            setup_h200.setup()
        self.assertEqual(install.call_args_list[0].args[0], [
            'torch==2.10.0+cu128', 'torchvision==0.25.0+cu128',
            '--index-url', 'https://download.pytorch.org/whl/cu128'])
        self.assertIn('--no-deps', install.call_args_list[1].args[0])
