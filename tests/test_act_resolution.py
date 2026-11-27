import tempfile
from pathlib import Path
import unittest

import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import ImageCropResizeProcessorStep, NormalizerProcessorStep, PolicyProcessorPipeline
from scripts.act_resolution import add_act_resize


class ACTResolutionTest(unittest.TestCase):
    def make_pipeline(self):
        config = ACTConfig(device='cpu', input_features={
            'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(12,)),
            **{f'observation.images.{k}': PolicyFeature(type=FeatureType.VISUAL, shape=(3,480,640))
               for k in ('head','left_wrist','right_wrist')}},
            output_features={'action': PolicyFeature(type=FeatureType.ACTION,shape=(12,))})
        stats = {key: {'mean': torch.zeros(12), 'std': torch.ones(12)} for key in ('observation.state','action')}
        for key in config.image_features:
            stats[key] = {'mean': torch.full((3,1,1),.5), 'std': torch.full((3,1,1),.5)}
        return make_act_pre_post_processors(config,stats)[0]

    def test_three_images_resize_before_normalization_and_round_trip(self):
        torch.set_num_threads(2)
        pipeline = add_act_resize(self.make_pipeline())
        pipeline = add_act_resize(pipeline)  # resume must not duplicate resize
        self.assertEqual(sum(isinstance(s,ImageCropResizeProcessorStep) for s in pipeline.steps),1)
        self.assertLess(next(i for i,s in enumerate(pipeline.steps) if isinstance(s,ImageCropResizeProcessorStep)),
                        next(i for i,s in enumerate(pipeline.steps) if isinstance(s,NormalizerProcessorStep)))
        batch = {'observation.state': torch.zeros(1,12), 'action': torch.zeros(1,100,12),
                 **{f'observation.images.{k}': torch.full((1,3,480,640),.25)
                    for k in ('head','left_wrist','right_wrist')}}
        output = pipeline(batch)
        for k in ('head','left_wrist','right_wrist'):
            key = f'observation.images.{k}'
            self.assertEqual(tuple(output[key].shape),(1,3,256,256))
            self.assertTrue(torch.allclose(output[key],torch.full_like(output[key],-.5),atol=1e-5))
        self.assertTrue(torch.equal(output['action'],batch['action']))
        with tempfile.TemporaryDirectory() as directory:
            pipeline.save_pretrained(directory)
            restored = PolicyProcessorPipeline.from_pretrained(directory, config_filename='policy_preprocessor.json')
            replay = restored(batch)
            self.assertTrue(torch.equal(replay['observation.images.head'],output['observation.images.head']))

    def test_invalid_resolution_rejected(self):
        with self.assertRaises(ValueError):
            add_act_resize(self.make_pipeline(),height=0)


if __name__ == '__main__':
    unittest.main()
