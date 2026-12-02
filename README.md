# H200：ACT / SmolVLA 四任务独立训练

本分支 `codex/h200-act-smolvla` 面向单卡 NVIDIA H200 的 Linux 服务器。使用 `datasets/data_1126` 中的 table、box、bin、light，分别训练四个 ACT 和四个 SmolVLA；任务之间、模型系列之间均不共享训练状态。Windows版本保留在另一个分支和工作目录。

## 已安装环境：更新并直接读取原数据

已有服务器环境不需要重新复制数据。先等待当前训练写完完整检查点，再在训练终端按Ctrl+C停止，然后在仓库根目录执行：

```bash
git pull --ff-only origin codex/h200-act-smolvla
source venv/bin/activate
# 更新后补齐依赖；满足版本要求的包会跳过
bash setup_h200.sh
# 只检查和缓存小型JSON；不会复制视频、Parquet或改写原meta/stats.json
venv/bin/python -m scripts.training audit
venv/bin/python -m scripts.training prepare
# 可选：检查实际读取路径，应该包含 datasets/data_1126/recording_dual_so101_bin
venv/bin/python -m scripts.training train --policy act --task bin --dry-run
# 四个任务分别训练；发现已有检查点会自动续训
bash train_h200.sh act all --image-width 256 --image-height 256
# 或者训练四个 SmolVLA
bash train_h200.sh smolvla all --image-width 256 --image-height 256
```

原数据放在其他磁盘时：

```bash
venv/bin/python -m scripts.training prepare --source /data/data_1126
bash train_h200.sh act all --source /data/data_1126 --image-width 256 --image-height 256
# 单个旧checkpoint恢复，自动把prepared路径改为上面这个原数据父目录
venv/bin/python -m scripts.training train --policy act --resume outputs/act_data1126/bin --source /data/data_1126 --steps 20000 --save-freq 5000
# 也可明确指定一个原任务目录
venv/bin/python -m scripts.training train --policy smolvla --task bin --dataset /data/data_1126/recording_dual_so101_bin
```

可用以下命令查看占用（不存在的旧目录可忽略）：

```bash
du -sh datasets/data_1126 datasets/prepared_data1126 .cache/dataset_metadata 2>/dev/null
```

更新后的训练不再依赖旧 `datasets/prepared_data1126`，但不会自动删除它。确认实际训练日志指向原任务目录后，可手动清理这份旧副本。模型、优化器检查点和日志仍正常保存，不属于数据集复制。

## 使用现有服务器环境

服务器已有 `TrainPi0.5/venv`，直接激活即可。在仓库父目录执行：

```bash
source TrainPi0.5/venv/bin/activate
cd TrainPi0.5
```

在仓库根目录也可以执行以下任一命令：

```bash
source venv/bin/activate
# 激活现有环境，并补齐依赖
source setup_h200.sh
# 仅激活，不检查或安装包
source setup_h200.sh --activate-only
```

`setup_h200.sh` 复用现有 `venv`，不创建 `.venv` / `.bootstrap`。默认检查并安装所需依赖：满足版本要求的包保持原样，缺失或版本不匹配的包才安装或调整；已安装的LeRobot不会重复执行editable安装，但会补齐training/smolvla扩展所需依赖。不会安装或更换PyTorch，保留服务器现有的 `2.15.0+cu132`（也支持保留其他已安装版本）；同时锁住已安装的torchvision、torchaudio、torchcodec版本，避免补装其他包时通过间接依赖降级。依赖发生冲突时会报错，不会替换这些已安装组件。最后执行 `pip check`，不自动下载Python、LeRobot源码或模型。环境或PyTorch缺失时直接报错。

需要激活当前终端时使用 `source setup_h200.sh`；`bash setup_h200.sh` 同样能安装依赖，但环境激活只在子进程生效。`train_h200.sh` 和 `smoke_h200.sh` 使用 `--activate-only`，训练启动时不会安装包。补依赖时需要访问对应包索引。

安装LeRobot及其他依赖时，pip命令前使用 `env -u PIP_CONSTRAINT -u PIP_BUILD_CONSTRAINT`，避免继承服务器的全局约束；脚本通过 `--constraint` 显式传入的现有PyTorch版本保护仍然生效。

已有LeRobot和模型继续使用；本分支预期LeRobot fork版本为：

```text
https://github.com/Shad0wSAMA/lerobot.git
8d1745b827e17ffd8cdd258b0f7ff62a41ed86f4
```

该commit包含自定义SO夹爪触发控制。依赖版本参考 `requirements-h200.txt`；LeRobot未安装时，需要先将此fork放在仓库的 `lerobot/` 目录，再执行setup。可手动检查环境：

```bash
venv/bin/python -m pip check
venv/bin/python -m scripts.training doctor
# 仅在对应模型缓存缺失时执行下载
venv/bin/python -m scripts.training download
venv/bin/python -m scripts.training download-act
```

如果 `models/smolvla_base` 已存在，但训练提示离线缓存缺失，通常还缺少它引用的SmolVLM配置、tokenizer或processor。这些文件使用同一个 `HF_HOME` 缓存，不是另一份SmolVLA权重。请在仓库根目录执行：

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 venv/bin/python -m scripts.training download
```

该命令复用已有SmolVLA文件，并缓存底层SmolVLM元数据，不下载另一套VLM权重。下载与训练必须使用相同的 `HF_HOME`；默认是仓库下 `.cache/huggingface`，如之前使用其他缓存目录，请在下载和训练前统一 `export HF_HOME=/实际缓存目录`。训练入口会提前检查这些文件。若之前失败启动已经创建输出目录但未保存检查点，请指定新的 `--output` 目录重试。

## 放置数据与检查

保持完整的LeRobot v3目录，不要只复制parquet或视频：

```text
datasets/data_1126/
  recording_dual_so101_table/{meta,data,videos}
  recording_dual_so101_bin/{meta,data,videos}
  recording_dual_so101_box/{meta,data,videos}
  recording_dual_so101_light/{meta,data,videos}
```

以下为旧批次的录制统计。新数据集的统计以 `audit` 输出为准。

| 任务 | episodes | 帧数 |
| --- | ---: | ---: |
| bin | 100 | 40,093 |
| box | 100 | 44,757 |
| light | 100 | 23,762 |

```bash
venv/bin/python -m scripts.training audit
venv/bin/python -m scripts.training prepare
venv/bin/python -m unittest discover -s tests -v
bash smoke_h200.sh
```

替换数据后，可从项目根目录运行 `bash train_command.txt`。该命令使用 `outputs/{act,smolvla}_four_tasks`，与旧批次检查点分开。

训练直接读取 `datasets/data_1126/recording_dual_so101_{table,box,bin,light}`，不再创建 `prepared_data1126`，不复制或重新编码视频，也不复制Parquet。`prepare` 现在只检查原数据，并在 `.cache/dataset_metadata/` 保存小型JSON（数据指纹、训练episode清单、状态/动作统计）；训练入口会自动完成这一步，所以也可以直接启动训练。源目录的文件、`meta/stats.json`、动作和夹爪标签均不修改。

检查包括全局连续index、episode范围、缺失文件、NaN/Inf、12维关节顺序、三路480×640视频及夹爪范围。每任务最后10个完整episode留作验证，前90个用于训练；统计只用训练集，并在LeRobot创建数据集后注入内存，随检查点处理器保存。源数据或验证划分变化时自动重算小型缓存。视频仍在加载时解码，256×256缩放仍由模型处理器完成。

自定义原数据父目录可用 `--source /data/data_1126`；单独指定某个任务原目录可用 `train --task bin --dataset /data/data_1126/recording_dual_so101_bin`。`--dataset` 始终是读取路径，不再是准备副本的输出路径。已有旧checkpoint若记录了 `prepared_data1126/bin`、`box` 或 `light`，续训会自动映射回对应的原任务目录，同时沿用checkpoint保存的归一化状态。确认更新后的启动命令指向原数据之后，可自行清理不再使用的旧副本；脚本不会自动删除数据目录。

`smoke_h200.sh` 对八个模型各跑4步GPU训练、验证和完整保存，再分别对两种模型验证4→8步续训和4样本离线推理。短测输出独立于正式训练，正式训练从各自初始模型开始。脚本失败即停止，不继续长跑。

## 正式训练

```bash
# 四个 SmolVLA，依次训练
bash train_h200.sh smolvla all
# 四个 ACT，依次训练
bash train_h200.sh act all
# 八模型完整队列：先SmolVLA，再ACT
bash train_h200.sh all all
# 只训练ACT bin
bash train_h200.sh act bin
```

推荐在tmux中执行，SSH断开后继续运行：

```bash
tmux new -s act-smol
bash train_h200.sh all all
# Ctrl+B，然后D退出会话；tmux attach -t act-smol重新连接。
```

| 参数 | SmolVLA | ACT |
| --- | --- | --- |
| 每任务总步数 | 20,000 | 20,000 |
| batch size | 64 | 64 |
| DataLoader workers | 8 | 8 |
| 梯度累积 | 1 | 1 |
| 精度 | BF16 | BF16 |
| 保存间隔 | 5,000步 | 5,000步 |
| 检查点保留 | 最新1个完整检查点 | 最新1个完整检查点 |
| 日志汇总 | 20步 | 20步 |
| 验证 | 每1,000步，最多96样本 | 每1,000步，最多96样本 |
| 优化器 / 学习率 | AdamW / 1e-4 | AdamW / 1e-5 |
| 学习率调度 | warmup1,000步，余弦衰减至2.5e-6 | 固定学习率 |
| 梯度裁剪 | 范数10 | 范数10 |
| chunk / 执行步数 | 40 / 10 | 100 / 10 |
| 随机种子 | 1126 | 1126 |
| 相机 | head、left_wrist、right_wrist | 同左 |
| 图像预处理 | 三路图像统一缩放256×256；编码器256×256；相机顺序固定 | 三路图像统一缩放256×256 |

这些是H200的起始配置，并非已在你的服务器测得的最优值。batch64显存或CPU吞吐不合适时可调整；首先完成短测，再长跑。H200显存充足不表示视频解码和CPU一定足够快。

环境变量可调整启动参数，也可在命令末尾追加Python入口参数（后出现的参数优先）：

```bash
BATCH_SIZE=32 WORKERS=8 SAVE_FREQ=2000 STEPS=30000 bash train_h200.sh smolvla all
# 两种模型默认256×256，缩放保存在模型原生处理器里，部署自动一致
bash train_h200.sh all all
# 显式指定两种模型的尺寸（也会应用于已有检查点的续训）
IMAGE_WIDTH=256 IMAGE_HEIGHT=256 bash train_h200.sh all all
# 原始分辨率对照
ACT_IMAGE_WIDTH=640 ACT_IMAGE_HEIGHT=480 bash train_h200.sh act bin
# CPU TorchCodec可选，默认PyAV作为已验证路径
VIDEO_BACKEND=torchcodec bash train_h200.sh act all
# SmolVLA全量微调，先用较小batch短测
BATCH_SIZE=16 bash train_h200.sh smolvla bin --full-finetune
```

SmolVLA默认加载基座全部权重、冻结VLM并训练action expert/状态投影。`load_vlm_weights=false` 是避免重复加载VLM基座，完整SmolVLA权重仍从 `models/smolvla_base/model.safetensors` 加载。ACT是独立初始化的transformer与ImageNet ResNet18，不加载SmolVLA。

ACT在归一化之前使用原生 `image_crop_resize_processor`，将三路图像直接缩放到256×256，配置随 `policy_preprocessor.json` 保存；SmolVLA使用模型原生的 `prepare_images` 缩放和补边，不额外经过通用缩放器，避免把数据集的 `*_is_pad` 图像填充标记误当作RGB图像。两种视觉编码器实际输入都为256×256，不用重新压缩视频。输入接口仍接受原始三路图像，训练和推理保持一致。ACT直接缩放，SmolVLA等比补边，两者均不裁切画面。低分辨率会减少模型计算和显存，但须验证小物体与抓取接触细节。

SmolVLA将 `policy.resize_imgs_with_padding` 保存为 `[256,256]`，不会放大回原基座的512×512。其视觉连接层要求方形patch网格且每边是64的倍数；建议保持宽高相等且为64的倍数，自定义尺寸时取宽高较大值向上对齐为编码器方形边长。共用环境变量为 `IMAGE_WIDTH` / `IMAGE_HEIGHT`；`ACT_IMAGE_WIDTH` / `ACT_IMAGE_HEIGHT` 和 `SMOLVLA_IMAGE_WIDTH` / `SMOLVLA_IMAGE_HEIGHT` 可分别覆盖对应模型。SmolVLA的处理器输出仍可显示原始480×640，模型内随后缩放到256×256，不代表视觉编码器仍在处理大图。

若服务器已经在训练旧分辨率，更新文件不会改变正在运行的进程。先等待完整检查点并停止训练，然后执行：

```bash
git pull --ff-only origin codex/h200-act-smolvla
# 末尾显式参数优先于环境变量，避免旧的尺寸变量覆盖新默认值
bash train_h200.sh act all --image-width 256 --image-height 256
bash train_h200.sh smolvla all --image-width 256 --image-height 256
```

旧检查点的权重和优化器可继续恢复；ACT缩放处理器会替换为256×256，SmolVLA会移除之前冗余的外部缩放、将内部编码尺寸覆盖为256×256，并保留填充标记。更新后新保存的检查点才包含新配置；旧模型不会因git pull自动改变。可检查保存结果：

```bash
venv/bin/python -m scripts.check_resolution --checkpoint outputs/act_data1126/bin/checkpoints/020000/pretrained_model
venv/bin/python -m scripts.check_resolution --checkpoint outputs/smolvla_data1126/bin/checkpoints/020000/pretrained_model
```

## 续训、保存和监控

```bash
# 完整队列重新启动：已达到目标步数的任务跳过，有检查点的任务自动恢复
bash train_h200.sh all all
# 单个ACT从最新完整检查点恢复；保留总目标20,000步
venv/bin/python -m scripts.training train --policy act --resume outputs/act_data1126/bin --steps 20000 --save-freq 5000
# 单个SmolVLA恢复
venv/bin/python -m scripts.training train --policy smolvla --resume outputs/smolvla_data1126/bin --steps 20000 --save-freq 5000
# 恢复时明确更改batch/加载进程；采样器按原checkpoint消耗量恢复位置
venv/bin/python -m scripts.training train --policy act --resume outputs/act_data1126/bin --steps 20000 --batch-size 32 --workers 8
venv/bin/python -m scripts.training status --policy act
venv/bin/python -m scripts.training status --policy smolvla
watch -n 1 nvidia-smi
```

`steps` 是结束时总micro-step，不是额外训练步数；从1,000恢复到20,000还有19,000步。accumulation=1时每步更新一次，设为4后每4个micro-step才更新一次。切换batch/累积会改变训练方案与精确重现性。显式指定的模型类型与checkpoint不一致时拒绝恢复，防止把SmolVLA误当ACT。

输出为 `outputs/{act,smolvla}_data1126/{table,box,bin,light}`。每次保存包含模型、原生预处理/反归一化、优化器、scheduler和RNG。`checkpoints/latest.json` 原子指向最新完整结果；新检查点完整保存后删除更旧结果，因此保存时会短暂占两份空间。save-freq数值越大，保存越少；最终步仍保存。

原始命令和逐步JSONL指标、完整终端日志保存在 `logs/{policy}/{task}`，不提前创建LeRobot输出目录。失败日志保留。中断恢复只能回到最后完整检查点；尚无检查点的失败输出目录请保留并改用新的 `--output`。离线训练不上传数据或模型，Trackio关闭，下载完成后设置HF离线模式运行。

ACT训练loss是L1+10×KL，验证采用推理模式，量级不可与训练总loss直接比较。SmolVLA验证目标也不能单独代表实机抓取成功率。

## 速度测试与离线评估

```bash
# 32/4、64/8、64/16三组batch/workers短测速，不保存模型
venv/bin/python -m scripts.training benchmark --policy act --task bin
venv/bin/python -m scripts.training benchmark --policy smolvla --task bin
# 物理单位关节MAE、夹爪触发准确率，使用留出episode
venv/bin/python -m scripts.evaluate --checkpoint outputs/act_data1126/bin/checkpoints/020000/pretrained_model --samples 64
venv/bin/python -m scripts.evaluate --checkpoint outputs/smolvla_data1126/bin/checkpoints/020000/pretrained_model --samples 64
# 老检查点评估时也可明确指定原始数据，避免依赖已删除的准备目录
venv/bin/python -m scripts.evaluate --checkpoint outputs/act_data1126/bin/checkpoints/005000/pretrained_model --dataset datasets/data_1126/recording_dual_so101_bin --samples 64
```

测速报告写入 `reports/benchmark_{policy}.json`；JSONL记录数据等待、预处理、GPU更新耗时和峰值显存。先判断瓶颈再增大workers或改视频编码，不以文件大小推断训练速度。

## 夹爪与部署契约

左右臂各六维，state/action都是12维，夹爪索引5和11，其余10维是绝对关节位置。录制action是leader触发指令，state是follower实际位置，两者不能互换，也不在训练时重复应用接触控制器。各任务连续动作标签保持原样，按任务训练集MEAN_STD归一化。

默认未反转夹爪：指令>=25打开；<25关闭；按位置递进闭合，负载超过位置基线+15连续3次后锁定当前位置，再次打开清除锁定。部署必须用保存的后处理器反归一化，再交给同一自定义SO follower控制器，保留限流/力矩设置。

旧批次的 bin、box、light 左夹爪均未跨25，light右夹爪也未跨25；这属于录制行为，不能由未包含开合变化的数据学到该变化。

## 验证范围与参考

本分支可在本机执行单元测试、原生处理器保存/加载和命令构造检查；没有连接你的H200服务器，因此不声称已测得H200吞吐量或完成H200 GPU训练。服务器的实际GPU训练、验证、保存、续训和推理由 `smoke_h200.sh` 验证，全部通过后再运行正式队列。

参考：[SmolVLA](https://huggingface.co/docs/lerobot/smolvla)、[LeRobot训练](https://huggingface.co/docs/lerobot/main/il_robots)、[TorchCodec兼容表](https://github.com/meta-pytorch/torchcodec#compatibility-with-torch-versions)。历史PI0.5脚本和文档保留，但本分支的服务器入口使用 `scripts.training`。

### ACT / SmolVLA 状态增强与视觉纠偏实验

ACT 与 SmolVLA 共用训练入口，默认在模型接收到的归一化 12 维 state 上做训练增强。50% 样本保持干净，其余样本加入标准差 0.1 的高斯噪声，其中 15% 将整条 state 置零。零代表归一化均值。动作标签保持原始监督值。增强仅覆盖训练 update 的模型 forward，验证和部署使用正常输入。H200 入口的 command JSON 会记录增强参数，训练日志也会输出参数。

环境变量可覆盖参数，概率均为 0 到 1。

- `SMOLVLA_STATE_NOISE_STD`，默认 `0.1`，单位为归一化标准差。
- `SMOLVLA_STATE_CLEAN_PROB`，默认 `0.5`。
- `SMOLVLA_STATE_DROPOUT_PROB`，默认 `0.15`，在待增强样本中抽取。
- `SMOLVLA_STATE_LEFT_DROPOUT_PROB`，默认 `0`，在待增强样本中将左臂前六维置零。

单臂任务可以先试 `SMOLVLA_STATE_LEFT_DROPOUT_PROB=0.5 bash train_h200.sh smolvla table`，light 同理。box 建议先使用默认值。左臂增强采用屏蔽，避免静止关节归一化后被大幅随机化。消融基线可设置 `SMOLVLA_STATE_CLEAN_PROB=1`。续训时需再次提供相同环境变量。

当前命令默认 `n_action_steps=10`。30 FPS 下连续执行十步约为 0.33 秒。可通过训练入口追加 `--policy.n_action_steps=3`，并在实际机器人推理配置中核对该值及队列长度。部署端的动作队列和相机时间戳需要同步检查。对固定 state、更换目标位置的图像比较预测动作，以及对固定图像、更换 state 比较动作，可帮助检验模型对两类输入的敏感程度。状态增强效果需通过真实机器人闭环测试确认。

### 本机已配置的八模型训练环境

本机使用项目 `venv`，Python 3.12、NVIDIA Torch 2.8.0a0 / CUDA 12.9 和 H200。虚拟环境隔离安装训练依赖，通过符号链接复用系统 Torch、torchvision 及 torchgen、functorch。NumPy 固定 1.26.4，PyArrow 固定 21.0.0，以适配该 Torch 的 NumPy ABI。当前依赖以 `requirements-h200.txt` 为准。

LeRobot 使用上述固定 commit，并应用了 `docs/h200-torch28-compat.patch`。补丁调整 NVIDIA torchvision、NumPy、OpenCV 和 TorchCodec 的依赖约束，并让 Praxis 模型按需导入，以支持本机 Torch。重建此环境时，在安装本地 LeRobot 前运行 `git -C lerobot apply ../docs/h200-torch28-compat.patch`。本机已应用。

SmolVLA 基座和 SmolVLM 配置、分词器已缓存到 `models/smolvla_base` 与 `.cache/huggingface`，ACT ResNet18 权重已缓存到 `.cache/torch`。

将四个 LeRobot v3 数据集放在以下目录，保留各自的 `meta/`、`data/` 和 `videos/`。

```text
datasets/data_1202/recording_dual_so101_table/
datasets/data_1202/recording_dual_so101_box/
datasets/data_1202/recording_dual_so101_bin/
datasets/data_1202/recording_dual_so101_light/
```

在项目根目录执行 `bash train_command.txt`，依次训练四个 SmolVLA 和四个 ACT。入口自动检查数据并计算训练集统计。启动配置使用状态增强、每模型 20000 步、batch size 16、PyAV，ACT 输入缩放为 256×256，SmolVLA 输入等比缩放并补边为 256×256。每次运行创建带时间戳的输出目录。batch size 16 的实际显存占用需要随真实数据训练确认。左臂额外屏蔽默认关闭。

### 独立训练脚本

`bash train_smolvla.sh` 依次训练四个 SmolVLA，`bash train_act.sh` 依次训练四个 ACT。`bash train_all.sh` 依次执行这两个脚本，共八个模型。各脚本显式列出训练参数和状态增强参数，读取 `datasets/data_1202`，实际计算输入为 256×256。总入口在 SmolVLA 队列成功结束后启动 ACT 队列。

三个脚本均支持追加 `--dry-run` 检查命令。默认输出目录含启动时间戳。续训时设置 `TRAIN_RUN_TAG=原时间戳`，入口会查找各任务的完整检查点恢复。需要修改训练参数时，可编辑对应模型的脚本。
