"""Check saved preprocessing resolution without loading model weights."""
import argparse
import json
from pathlib import Path


def check(checkpoint, width=256, height=256):
    checkpoint=Path(checkpoint)
    policy=json.loads((checkpoint/'config.json').read_text(encoding='utf-8-sig'))
    pipeline=json.loads((checkpoint/'policy_preprocessor.json').read_text(encoding='utf-8-sig'))
    resize=[s for s in pipeline['steps'] if s.get('registry_name')=='image_crop_resize_processor']
    result={'policy':policy['type'],'image_size':[height,width]}
    if policy['type']=='smolvla':
        import math
        side=math.ceil(max(width,height)/64)*64
        if policy['resize_imgs_with_padding'] != [side,side]:
            raise ValueError('SmolVLA encoder resize does not match low-resolution preprocessing')
        if any(step['config'].get('resize_size') is not None for step in resize):
            raise ValueError('SmolVLA must use its built-in resize, without an external image resize')
        result['encoder_size']=[side,side]
        result['resize_location']='model'
    elif len(resize)!=1 or resize[0]['config']['resize_size'] != [height,width]:
        raise ValueError(f'Checkpoint does not contain the requested {width}x{height} resize')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--width',type=int,default=256)
    parser.add_argument('--height',type=int,default=256)
    args=parser.parse_args()
    print(json.dumps(check(args.checkpoint,args.width,args.height),indent=2))
