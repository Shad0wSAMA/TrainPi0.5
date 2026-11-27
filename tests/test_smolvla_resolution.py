from types import SimpleNamespace
import unittest

import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import make_default_pre_post_processors
from scripts.act_resolution import add_act_resize
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector


class SmolVLAResolutionTest(unittest.TestCase):
    def test_native_processor_and_model_prepare_low_resolution(self):
        torch.set_num_threads(2)
        features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(12,)),
                  'observation.images.camera1':PolicyFeature(type=FeatureType.VISUAL,shape=(3,480,640))}
        cfg=SmolVLAConfig(device='cpu',input_features=features,
                         output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(12,))},
                         resize_imgs_with_padding=(256,256))
        stats={k:{'mean':torch.zeros(12),'std':torch.ones(12)} for k in ('observation.state','action')}
        pipeline=add_act_resize(make_default_pre_post_processors(cfg,stats)[0])
        batch={'observation.state':torch.zeros(1,12),'observation.images.camera1':torch.full((1,3,480,640),.25)}
        processed=pipeline(batch)
        self.assertEqual(tuple(processed['observation.images.camera1'].shape),(1,3,256,256))
        images,masks=SmolVLAPolicy.prepare_images(SimpleNamespace(config=cfg),processed)
        self.assertEqual(tuple(images[0].shape),(1,3,256,256))
        self.assertTrue(masks[0].all())
        self.assertTrue(torch.allclose(images[0],torch.full((1,3,256,256),-.5),atol=1e-5))

    def test_real_smolvlm_connector_accepts_reduced_square_patch_grid(self):
        config=SimpleNamespace(scale_factor=4,vision_config=SimpleNamespace(hidden_size=4),text_config=SimpleNamespace(hidden_size=8))
        connector=SmolVLMConnector(config)
        # 256/16=16 patches per side; shuffle groups four patches per side.
        result=connector(torch.zeros(1,16*16,4))
        self.assertEqual(tuple(result.shape),(1,16,8))


if __name__=='__main__':
    unittest.main()
