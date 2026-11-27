# H200 分支验证范围

本分支基于主分支创建，独立于本机Windows训练工作目录。提供Ubuntu/Linux单卡H200的安装、数据准备、ACT/SmolVLA三任务独立训练、短测、断点恢复、日志、检查点保留和离线评估。

提交前在当前Windows Python3.12环境进行了：

- 63项单元测试：原有数据/PI历史工具测试，加上关节顺序、两种模型256×256默认值、原生图像处理器缩放与序列化、SmolVLM方形patch连接层、拒绝SmolVLA隐藏放大回512、旧训练配置覆盖为256、夹爪触发控制器、完整检查点保留、ACT/SmolVLA恢复隔离及显式batch/workers覆盖；新增直接读取原数据、文件逐字节不变、仅缓存JSON、训练统计排除验证集、源数据变化使缓存失效、按任务留出episode、内存统计注入、损坏缓存重建、SmolVLA填充标记不变与旧prepared路径迁移检查，以及2项setup依赖规划测试和1项底层模型离线缓存检查测试。
- Python源文件编译检查。
- Git Bash对 `setup_h200.sh`、`train_h200.sh`、`smoke_h200.sh` 的 `bash -n` 语法检查。
- 现有 `venv` 激活入口的临时目录检查：`source setup_h200.sh --activate-only` 将激活结果保留在调用shell；环境缺失时返回非零；不创建 `.venv` 或 `.bootstrap`。训练与短测统一使用现有 `venv/bin/python`。依赖安装规划另有2项mock测试：保留现有torch 2.15.0+cu132和LeRobot，使用约束保护已安装的PyTorch配套组件；缺少PyTorch时报错而不安装。没有在本机实际安装H200依赖。
- 两种模型的服务器训练命令 dry-run，检查默认batch64、workers8、BF16、三任务路径与保存间隔。
- `git diff --check`。
- 本机RTX5070Ti Laptop的真实CUDA/BF16检查：ACT和SmolVLA均完成三路256×256编码图像的前向、反向及推理，loss/梯度/动作均有限；动作分别为100×12和40×12。ACT的处理器保存并重新加载后保持256×256；SmolVLA内部编码尺寸保存为256×256，由模型内置缩放保留数据集的图像填充标记。
- 直接读取真实 `data_1126` 的额外GPU短跑：ACT和SmolVLA各完成2步，读取90个训练episode并使用36,343帧的训练统计；前后原数据指纹一致，没有生成 `prepared_data1126`，三个任务的JSON统计/元数据缓存合计约21KB。检查点保存关闭，避免测试占用模型副本空间。

没有连接实际H200服务器，没有在本机执行Linux安装脚本，也没有声称已测得H200吞吐或通过H200 GPU训练。CPU/GPU wheel安装、服务器FFmpeg动态库、驱动、服务器数据、实际训练/保存/恢复/推理，必须在目标服务器运行 `bash smoke_h200.sh` 验证。

上述本机GPU短测使用PyTorch2.10；服务器当前使用的PyTorch2.15.0+cu132尚未做实际GPU验证。setup保留服务器已有PyTorch及配套组件，不再安装旧版CUDA wheel。默认显式使用PyAV；TorchCodec是可选对照路径，使用前需自行确认与服务器PyTorch的兼容性。
