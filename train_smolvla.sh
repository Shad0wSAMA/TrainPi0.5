python -m scripts.pipeline train-smolvla \
  --dataset datasets/recording_dual_so101_table \
  --output outputs/smolvla_dual_so101_3_table \
  --steps 10000 \
  --batch-size 32 \
  --workers 8 \
  --log-freq 100 \
  --save-freq 2000 \
  --chunk-size 30

python -m scripts.pipeline train-smolvla \
  --dataset datasets/recording_dual_so101_box \
  --output outputs/smolvla_dual_so101_3_box \
  --steps 10000 \
  --batch-size 32 \
  --workers 8 \
  --log-freq 100 \
  --save-freq 2000 \
  --chunk-size 30

python -m scripts.pipeline train-smolvla \
  --dataset datasets/recording_dual_so101_light \
  --output outputs/smolvla_dual_so101_3_light \
  --steps 10000 \
  --batch-size 32 \
  --workers 8 \
  --log-freq 100 \
  --save-freq 2000 \
  --chunk-size 30
