import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.train_smolvla import record_checkpoint
from scripts.training import CAMERAS, NAMES, ROOT, train_command, validate_schema


class TrainingTest(unittest.TestCase):
    def test_resume_overrides_saved_checkpoint_frequency(self):
        args = SimpleNamespace(resume=Path('train_config.json'), steps=20000, save_freq=500)
        self.assertIn('--save_freq=500', train_command(args))

    def test_checkpoints_publish_only_completed_and_keep_latest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'004000').mkdir()  # incomplete future checkpoint must not count toward retention
            for n in (1000, 2000, 3000):
                folder = root / f"{n:06d}" / "pretrained_model"
                folder.mkdir(parents=True)
                (folder / "train_config.json").write_text('{}')
                (folder / "model.safetensors").write_bytes(b'weights')
                state = folder.parent/'training_state'
                state.mkdir()
                (state/'training_step.json').write_text('{}')
                record_checkpoint(folder.parent)
            self.assertFalse((root / '001000').exists())
            self.assertFalse((root / '002000').exists())
            self.assertTrue((root / '003000').is_dir())
            pointer = json.loads((root / 'latest.json').read_text())
            self.assertTrue((root / pointer['config']).is_file())
            with self.assertRaises(ValueError):
                record_checkpoint(root / '004000')
            self.assertEqual(json.loads((root / 'latest.json').read_text()), pointer)

    def test_schema_rejects_swapped_gripper_and_wrist(self):
        info = {'codebase_version': 'v3.0', 'fps': 30, 'features': {
            k: {'dtype': 'video', 'shape': [480,640,3]} for k in CAMERAS}}
        for key in ('action', 'observation.state'):
            info['features'][key] = {'dtype': 'float32', 'shape': [12], 'names': list(NAMES)}
        validate_schema(info)
        names = info['features']['action']['names']
        names[4], names[5] = names[5], names[4]
        with self.assertRaises(ValueError):
            validate_schema(info)

    def test_task_paths_and_pretrained_loading(self):
        args = SimpleNamespace(resume=None, dataset=ROOT/'datasets/smolvla_data1126/box',
            output=ROOT/'outputs/test_box', steps=20000, eval_split=.1, chunk_size=40,
            lr=1e-4, accumulation=1, batch_size=8, workers=2, eval_freq=1000, log_freq=20, save_freq=1000)
        command = train_command(args)
        self.assertIn('--policy.load_vlm_weights=false', command)
        features = json.loads(next(c.split('=',1)[1] for c in command if c.startswith('--policy.input_features=')))
        self.assertEqual(list(features)[1:], ['observation.images.camera1', 'observation.images.camera2', 'observation.images.camera3'])
        self.assertEqual(features['observation.state']['shape'], [12])
        self.assertTrue(any('data1126\\box' in c or 'data1126/box' in c for c in command))
        self.assertIn('--policy.push_to_hub=false', command)

    def test_act_has_independent_model_and_image_normalization(self):
        args = SimpleNamespace(policy='act', resume=None, dataset=ROOT/'datasets/smolvla_data1126/light',
            output=ROOT/'outputs/act_data1126/light', steps=20000, eval_split=.1, chunk_size=100,
            lr=1e-5, accumulation=1, batch_size=4, workers=2, eval_freq=1000, log_freq=20, save_freq=1000)
        command = train_command(args)
        self.assertIn('--policy.type=act', command)
        self.assertIn('--dataset.use_imagenet_stats=true', command)
        self.assertFalse(any('--policy.path' in c for c in command))
        self.assertIn('--policy.chunk_size=100', command)


class FakeBus:
    pos = 50.
    load = 500.

    def sync_read(self, *args, **kwargs):
        return {'gripper': self.pos}

    def read(self, *args, **kwargs):
        return self.load


class GripperControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual user controller without importing serial/hardware drivers.
        import lerobot
        path = Path(lerobot.__file__).parent/'robots/so_follower/gripper_trigger.py'
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        scope = {'SerialMotorsBus': object}
        exec(compile(tree, str(path), 'exec'), scope)
        cls.controller = scope['SOFollowerGripperTrigger']

    def test_threshold_contact_latch_and_reopen(self):
        bus = FakeBus()
        controller = self.controller(bus)
        self.assertLess(controller.apply(24.9), 50)
        self.assertLess(controller.apply(0), 50)
        self.assertEqual(controller.apply(0), 50)  # third sustained contact sample latches
        bus.pos = 40
        self.assertEqual(controller.apply(0), 50)  # latch remains
        self.assertEqual(controller.apply(25), 55)  # exact boundary opens, clears latch
        self.assertLess(controller.apply(0), 40)

    def test_inversion_and_open_saturation(self):
        bus = FakeBus()
        bus.pos = 99
        controller = self.controller(bus, inverted=True)
        self.assertEqual(controller.apply(0), 100)
        self.assertLess(controller.apply(100), 99)


if __name__ == '__main__':
    unittest.main()
