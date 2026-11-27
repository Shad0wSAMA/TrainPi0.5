# H200 分支验证范围

本分支基于主分支创建，独立于本机Windows训练工作目录。提供Ubuntu/Linux单卡H200的安装、数据准备、ACT/SmolVLA三任务独立训练、短测、断点恢复、日志、检查点保留和离线评估。

提交前在当前Windows Python3.12环境进行了：

- 47项单元测试：原有数据/PI历史工具测试，加上关节顺序、原生图像处理器缩放与序列化、夹爪触发控制器、完整检查点保留、H200参数默认值、ACT/SmolVLA恢复隔离及显式batch/workers覆盖。
- Python源文件编译检查。
- Git Bash对 `setup_h200.sh`、`train_h200.sh`、`smoke_h200.sh` 的 `bash -n` 语法检查。
- 两种模型的服务器训练命令 dry-run，检查默认batch64、workers8、BF16、三任务路径与保存间隔。
- `git diff --check`。

没有连接实际H200服务器，没有在本机执行Linux安装脚本，也没有声称已测得H200吞吐或通过H200 GPU训练。CPU/GPU wheel安装、服务器FFmpeg动态库、驱动、服务器数据、实际训练/保存/恢复/推理，必须在目标服务器运行 `bash smoke_h200.sh` 验证。

PyTorch2.10与TorchCodec0.10的版本组合来自[官方兼容表](https://github.com/meta-pytorch/torchcodec#compatibility-with-torch-versions)。默认显式使用PyAV；CPU TorchCodec是可选对照路径，不启用CUDA视频解码。
