import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import training
from scripts.dataset_stats import apply_training_stats


def dataset_fixture(root, tasks=None):
    features={key:{'dtype':'float32','shape':[12],'names':training.NAMES} for key in ('action','observation.state')}
    features.update({key:{'dtype':'video','shape':[480,640,3]} for key in training.CAMERAS})
    info={'codebase_version':'v3.0','fps':30,'features':features,'total_episodes':4,'total_frames':8,
          'data_path':'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
          'video_path':'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'}
    training.write_json(root/'meta/info.json',info)
    training.write_json(root/'meta/stats.json',{'source_metadata':'must remain untouched'})
    episodes=[]
    for index in range(4):
        row={'episode_index':index,'length':2,'dataset_from_index':index*2,'dataset_to_index':index*2+2,
             'data/chunk_index':0,'data/file_index':0,'tasks':[tasks[index] if tasks else 'task']}
        for key in training.CAMERAS:
            row[f'videos/{key}/chunk_index']=0
            row[f'videos/{key}/file_index']=0
        episodes.append(row)
    ep_path=root/'meta/episodes/chunk-000/file-000.parquet'
    ep_path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(episodes),ep_path)
    values=np.full((8,12),10,dtype=np.float32)
    values[:,0]=[0,1,2,3,4,5,9999,9999]
    table=pa.table({'index':list(range(8)),'episode_index':[i//2 for i in range(8)],'frame_index':[i%2 for i in range(8)],
                    'action':pa.array(values.tolist(),type=pa.list_(pa.float32(),12)),
                    'observation.state':pa.array(values.tolist(),type=pa.list_(pa.float32(),12))})
    path=root/'data/chunk-000/file-000.parquet'
    path.parent.mkdir(parents=True)
    pq.write_table(table,path)
    for key in training.CAMERAS:
        path=root/f'videos/{key}/chunk-000/file-000.mp4'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'video identity fixture')


class DirectDatasetTest(unittest.TestCase):
    def test_interrupted_metadata_cache_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source'
            dataset_fixture(root)
            with patch.object(training,'STATS_CACHE',Path(folder)/'cache'):
                cache=training.stats_cache_path(root,.25)
                cache.parent.mkdir(parents=True)
                cache.write_text('{interrupted')
                training.prepare_one(root,.25)
                self.assertEqual(training.read_json(cache)['format_version'],1)
                self.assertFalse(list(cache.parent.glob('*.tmp')))

    def test_prepare_is_read_only_and_excludes_held_out_episode(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source/recording_dual_so101_bin'
            dataset_fixture(root)
            before={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch.object(training,'STATS_CACHE',Path(folder)/'cache'):
                training.prepare_one(root,.25)
                cache=training.stats_cache_path(root,.25)
                saved=training.read_json(cache)
                self.assertEqual(saved['normalization_train_episodes'],[0,1,2])
                self.assertEqual(saved['stats']['action']['count'],[6])
                self.assertEqual(saved['stats']['action']['mean'][0],2.5)
                self.assertEqual(saved['source_root'],str(root.resolve()))
                with patch.object(training,'audit',side_effect=AssertionError('unchanged cache should be reused')):
                    training.prepare_one(root,.25)
                self.assertLess(cache.stat().st_size,50000)
            after={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            self.assertEqual({p.suffix for p in (Path(folder)/'cache').rglob('*') if p.is_file()},{'.json'})
            self.assertFalse((Path(folder)/'datasets/prepared_data1126').exists())

    def test_cache_refreshes_when_source_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source'
            dataset_fixture(root)
            with patch.object(training,'STATS_CACHE',Path(folder)/'cache'):
                training.prepare_one(root,.25)
                cache=training.stats_cache_path(root,.25)
                before=training.read_json(cache)['source_fingerprint']
                path=root/'data/chunk-000/file-000.parquet'
                table=pq.read_table(path)
                values=table['action'].to_pylist()
                values[0][0]=6
                table=table.set_column(table.schema.get_field_index('action'),'action',pa.array(values,type=pa.list_(pa.float32(),12)))
                pq.write_table(table,path)
                training.prepare_one(root,.25)
                result=training.read_json(cache)
                self.assertNotEqual(before,result['source_fingerprint'])
                self.assertEqual(result['stats']['action']['mean'][0],3.5)

    def test_split_matches_lerobot_per_task_episode_holdout(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source'
            dataset_fixture(root,['a','a','b','b'])
            with patch.object(training,'STATS_CACHE',Path(folder)/'cache'):
                training.prepare_one(root,.25)
                result=training.read_json(training.stats_cache_path(root,.25))
                self.assertEqual(result['normalization_train_episodes'],[0,2])
                self.assertEqual(result['stats']['action']['mean'][0],2.5)

    def test_cached_stats_are_injected_in_memory_and_image_stats_remain(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source'
            dataset_fixture(root)
            with patch.object(training,'STATS_CACHE',Path(folder)/'cache'):
                training.prepare_one(root,.25)
                cache=training.stats_cache_path(root,.25)
                image_stats={'mean':np.ones((3,1,1))}
                train=SimpleNamespace(episodes=[0,1,2],meta=SimpleNamespace(stats={'observation.images.head':image_stats}))
                evaluation=SimpleNamespace(meta=SimpleNamespace(stats={}))
                apply_training_stats(train,evaluation,cache,root,.25)
                self.assertEqual(train.meta.stats['action']['mean'][0],2.5)
                self.assertEqual(evaluation.meta.stats['action']['count'][0],6)
                self.assertIs(train.meta.stats['observation.images.head'],image_stats)
                with self.assertRaisesRegex(ValueError,'another episode split'):
                    apply_training_stats(train,evaluation,cache,root,.5)
                train.episodes=[0,1]
                with self.assertRaisesRegex(ValueError,'episode selection'):
                    apply_training_stats(train,evaluation,cache,root,.25)

    def test_resume_maps_old_prepared_root_to_original_source(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            source=folder/'data_1126'
            original=training.task_dataset('box',source)
            config=folder/'train_config.json'
            config.write_text(json.dumps({'policy':{'type':'act'},'output_dir':str(folder/'output'),
                'dataset':{'root':str(folder/'datasets/prepared_data1126/box'),'eval_split':.1}}))
            args=SimpleNamespace(resume=config,policy='act',policy_explicit=True,dataset_explicit=False,
                source=source,dataset=None,dry_run=True,steps=20000,save_freq=5000)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                training.run_training(args,[])
            self.assertEqual(args.dataset,original)
            self.assertIn(str(original.resolve()),output.getvalue())


if __name__=='__main__':
    unittest.main()
