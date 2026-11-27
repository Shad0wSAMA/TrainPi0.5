import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.training import main, run_training, train_command, smolvla_encoder_size


class H200Test(unittest.TestCase):
    def test_backbone_metadata_checked_separately_from_local_weights(self):
        from unittest.mock import Mock
        from scripts.training import check_smolvla_cache
        loaders = [Mock(), Mock(), Mock()]
        fake = SimpleNamespace(**dict(zip(('AutoConfig', 'AutoProcessor', 'AutoTokenizer'), loaders)))
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json'
            config.write_text(json.dumps({'vlm_model_name': 'local/backbone'}))
            with patch.dict('sys.modules', {'transformers': fake}):
                check_smolvla_cache(config)
                for loader in loaders:
                    loader.from_pretrained.assert_called_once_with('local/backbone', local_files_only=True)
                loaders[0].from_pretrained.side_effect = OSError('not cached')
                with self.assertRaisesRegex(ValueError, 'weights are local.*backbone.*missing'):
                    check_smolvla_cache(config)

    def test_checkpoint_check_rejects_hidden_smolvla_upscale(self):
        from scripts.check_resolution import check
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'policy_preprocessor.json').write_text(json.dumps({'steps':[{'registry_name':'image_crop_resize_processor','config':{'resize_size':[256,256]}}]}))
            (root/'config.json').write_text(json.dumps({'type':'smolvla','resize_imgs_with_padding':[512,512]}))
            with self.assertRaisesRegex(ValueError,'encoder resize'):
                check(root)
            (root/'config.json').write_text(json.dumps({'type':'smolvla','resize_imgs_with_padding':[256,256]}))
            with self.assertRaisesRegex(ValueError,'external image resize'):
                check(root)
            (root/'policy_preprocessor.json').write_text(json.dumps({'steps':[]}))
            self.assertEqual(check(root)['encoder_size'],[256,256])

    def test_checkpoint_config_accepts_smolvla_resize_override(self):
        from lerobot.configs.default import DatasetConfig
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        with tempfile.TemporaryDirectory() as directory:
            cfg=TrainPipelineConfig(dataset=DatasetConfig(repo_id='local/test'),policy=SmolVLAConfig(device='cpu'))
            cfg.save_pretrained(directory)
            restored=TrainPipelineConfig.from_pretrained(directory,cli_args=['--policy.resize_imgs_with_padding=[256,256]'])
            self.assertEqual(restored.policy.resize_imgs_with_padding,(256,256))

    def test_both_models_default_to_256x256(self):
        for policy in ('act','smolvla'):
            with patch('sys.argv',['training','train','--policy',policy,'--task','bin','--dry-run']), patch('scripts.training.run_training') as run:
                main()
            args=run.call_args.args[0]
            self.assertEqual((args.image_width,args.image_height),(256,256))
            self.assertEqual(args.dataset.name,'recording_dual_so101_bin')
            self.assertEqual(args.dataset.parent.name,'data_1126')

    def test_smolvla_square_encoder_override_includes_resume(self):
        args=SimpleNamespace(resume=Path('train_config.json'),policy='smolvla',steps=20000,save_freq=5000,
                             image_width=256,image_height=256)
        self.assertEqual(smolvla_encoder_size(args),[256,256])
        self.assertIn('--policy.resize_imgs_with_padding=[256,256]',train_command(args))
        args.image_width=352
        self.assertEqual(smolvla_encoder_size(args),[384,384])

    def test_h200_defaults_and_independent_act_entry(self):
        output = io.StringIO()
        with patch('sys.argv',['training','train','--policy','act','--task','bin','--dry-run']), contextlib.redirect_stdout(output):
            main()
        command = output.getvalue()
        for expected in ('scripts.train_act','--policy.type=act','--batch_size=64','--num_workers=8','--save_freq=5000'):
            self.assertIn(expected,command)

    def test_explicit_act_cannot_resume_smolvla(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/'train_config.json'
            config.write_text(json.dumps({'policy':{'type':'smolvla'}}))
            args=SimpleNamespace(resume=config,policy='act',policy_explicit=True)
            with self.assertRaisesRegex(ValueError,'Requested act but resume checkpoint is smolvla'):
                run_training(args,[])

    def test_resume_batch_and_workers_override_only_when_requested(self):
        args=SimpleNamespace(resume=Path('train_config.json'),policy='act',steps=20000,save_freq=5000,
                             batch_size=32,workers=8,accumulation=1,batch_size_explicit=True,workers_explicit=True)
        command=train_command(args)
        self.assertIn('scripts.train_act',command)
        self.assertIn('--batch_size=32',command)
        self.assertIn('--num_workers=8',command)
        args.batch_size_explicit=False
        args.workers_explicit=False
        self.assertFalse(any(c.startswith('--batch_size=') for c in train_command(args)))


if __name__=='__main__':
    unittest.main()
