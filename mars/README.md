# mars/ 目录说明 — llama.cpp-mars

移植新增文件总目录（上游源码树结构不动，只增不改；llama 库 266 源文件 0 修改）。
维护本目录所依赖的技能：`mars-hpcc-github`（目录/测试/发布规范）、
`mars-hpcc-llamacpp`（本仓专属：shim/构建/门禁/坑的权威记录）、
`mars-hpcc-offline-build`（离线真机构建运行方法论）。（技能仅名字，不随仓推送。）

| 路径 | 用途 |
|---|---|
| `README.md` | 本文件（目录总说明） |
| `QUICK_START.md` | 详细构建/验证/运行/部署步骤（根 README 三节只留代码块） |
| `ENV.md` | 真机环境快照（无 IP/凭据） |
| `DEPS.md` | 依赖单一事实源（C++ 项目口径） |
| `llama.cpp-hpcc-shim.patch` | 双宏 vendor shim 补丁原件（**单一事实源**；ggml-mars 仓为其去 `ggml/` 前缀副本） |
| `build.sh` / `build_llama.sh` / `build_cmake.sh` | 手工 htcc 路径与 CMake 全量构建脚本 |
| `package.sh` / `pack.sh` / `install.sh` | tar.gz 打包 / .run 自安装包 / 目标机一键安装 |
| `reports/` | 五类覆盖清单（ops / cli / service-api，四态口径） |
| `tests/` | 功能测试代码（runner：`run_all.sh`） |
| `MULTI_GPU.md` / `VMM_RESEARCH.md` / `ROW_SPLIT_ANALYSIS.md` / `UNSUPPORTED.md` | 专项分析（多卡/VMM/row split/不支持清单） |
| `cmake/FindNCCL.cmake` | NCCL→HCCL shim 解析模块 |

与仓库根目录的分工：根 `README.md` / `README_CN.md` = 对外门面（十节）；
根 `AGENTS.md` = 约束/踩坑/验证数据全载体（含上游 llama.cpp 贡献规则——本 fork
豁免上游规则，见「Mars HTHPCC port notes」起）；本目录 = 可复现测试 + 覆盖率
清单 + 构建/打包/安装脚本 + 专项分析。
