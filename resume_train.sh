python -m scripts.train_smolvla \
  --config_path=outputs/smolvla_dual_so101_3_table/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=40000 \
  --batch_size=16 \
  --num_workers=4 \
  --log_freq=100 \
  --save_freq=2000

python -m scripts.train_smolvla \
  --config_path=outputs/smolvla_dual_so101_3_light/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=40000 \
  --batch_size=16 \
  --num_workers=4 \
  --log_freq=100 \
  --save_freq=2000

python -m scripts.train_smolvla \
  --config_path=outputs/smolvla_dual_so101_3_box/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=40000 \
  --batch_size=16 \
  --num_workers=4 \
  --log_freq=100 \
  --save_freq=2000
