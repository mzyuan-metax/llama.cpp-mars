# ENV — 真机环境快照 — llama.cpp-mars

> 真卡机环境事实口径（无 IP/凭据）。复现对照此文件；约束与过程见根目录
> AGENTS.md「Mars HTHPCC port notes」。

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（HPCC0/HPCC1 双后端门禁 + 多卡 tensor/layer split；本活动 GPU1 起 GPU 腿） |
| SDK | HTHPCC SDK 3.10.2.6（`/opt/hpcc`，`source /etc/profile.d/hpcc.sh`） |
| 驱动 | Mars GPU 驱动（`/opt/htdriver`，`ht-smi` 验证；运行时 `/dev/htcd` 字符设备） |
| 编译器 | cu-bridge 链（nvcc→cucc→htcc）+ g++（主机）；虚拟工具包由 build_cmake.sh 物化 |
| cmake / ninja | pip venv 提供（如 fa-venv/bin） |
| torch 环境（转换/量化） | mars torch venv（如 omni035-venv，torch 2.13+mars）；`export HPCC_PATH=/opt/hpcc` 必须（torch._inductor.config.hpcc 门控）；`LD_LIBRARY_PATH` 含 ompi/htgpu_llvm/lib（libmpi.so.40） |
| GPU 锁 | `flock -w 14400 ~/.gpu-test.lock`（runner 内置） |
| 资源纪律 | 编译限核降优先级（taskset/nice、-j 调低）；测毕 ht-smi 复核 Process 段无遗留；共享机争用下排队不抢卡 |

## 关键环境变量

```bash
source /etc/profile.d/hpcc.sh
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc/htgpu_llvm/lib
# 转换/量化附加：PYTHONPATH=<repo>/gguf-py（覆盖 site-packages 旧 gguf）
```
