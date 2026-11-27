import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.training import main, run_training, train_command


class H200Test(unittest.TestCase):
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
