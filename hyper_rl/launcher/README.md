# 多机启动四文件（可合入版）

本目录是把 v41-flash 实验中的多机启动代码，按 `hyper_rl` 仓库的打包约定整理后的
可合入文件树。原始版本保留在 `_originals/` 下（行为等价，含本环境硬编码）。

## 目录结构

```
hyper_rl/launcher/
├── __init__.py            # 子包说明
├── launch_multinode.py    # 启动器：Ray 逐节点起 torchrun 端点
├── multinode_entry.py     # torchrun 入口：install() 后调 hyper_rl.cli.main
├── multinode_patch.py     # 运行时适配层（校验/拓扑/屏障/服务启动细节）
└── tcp_proxy.py           # relay 拓扑的 loopback TCP 中继
```

放在 `hyper_rl/launcher/` 而不是仓库根/`scripts/`：`pyproject.toml` 只打包
`hyper_rl` 与 `hyper_rl.*`，只有放进包内才能随 wheel 安装到每个节点；torchrun
`--module hyper_rl.launcher.multinode_entry` 因此无需 repo checkout 或 PYTHONPATH 注入。

## 相对原始版本的改动

1. **`multinode_entry.py`**：去掉 `REPO_ROOT=/home/hyper-rl-v41/...` 硬编码与
   `runpy` 调用，改为 `install()` 后直接 `from hyper_rl.cli import main; main()`
   （上游 `scripts/train_rl.py` 同款语义：sys.argv 里的 config + overrides 原样透传）。
2. **`launch_multinode.py`** 参数化：
   - 新增 `--workdir`（torchrun cwd、`runs/`、日志的根目录，默认 cwd）；
   - 新增 `--master-addr`（缺省取 `HYPER_RL_MASTER_ADDR`，再缺省取本机首 IP），
     移除 `/home/rl/masterip-ray.bin` 硬编码；
   - 新增 `--resource-prefix`（默认 `rl_node_`），placement 校验与资源申请跟随；
   - `--config` 改为必填（去掉 `config_8x8.yaml` 环境相关默认）；
   - 默认 `--module hyper_rl.launcher.multinode_entry`；
   - tcp_proxy 改为 `python -m hyper_rl.launcher.tcp_proxy` 启动；
   - cleanup 模式改为模块名（`hyper_rl.launcher.*`），移除实验目录绝对路径与
     vLLM serve 路径模式（cluster 模式的服务是外部所有，trainer 清理不应动它）；
   - 不再注入 PYTHONPATH（wheel 安装即可导入包）；
   - CANN `set_env.sh` 变为存在才 source（非 Ascend 环境直接 exec）。
3. **`multinode_patch.py`**：
   - barrier 目录由 `/home/rl/v41-flash/runs/.barrier` 改为
     `HX_BARRIER_DIR` → `HYPER_RL_FAILURE_DIR/.barrier` → 本地临时目录 三级回退；
   - 文件头 docstring 更新。
   - 其余补丁语义不变（含 cluster/disjoint 校验放行、拓扑解析、IPC 作用域、
     服务启动参数覆盖、Host Engram 接线与 optimizer 非有限安全闸）。
4. **`tcp_proxy.py`**：仅更新 docstring（模块调用方式），实现不变。

## 使用方式

```bash
# cluster 部署（外部 8 节点 vLLM 服务，直连，无 relay）
python -m hyper_rl.launcher.launch_multinode \
  --nodes 8 --nproc 8 --device-base 8 --no-relay \
  --config config.yaml --run-id <run-id> --train.max_steps=100

# colocated 单节点服务 + 多机 trainer（默认带 relay）
python -m hyper_rl.launcher.launch_multinode \
  --nodes 8 --nproc 8 --config config.yaml --run-id <run-id>
```

环境契约（合入前请确认/文档化）：
- 每个节点需在 Ray 中注册 `<resource-prefix><rank>` 自定义资源，且本 launcher
  以 `ray.init(address="auto")` 连接现有集群；
- 各节点共享一个可写文件系统目录（run 日志 + barrier rendezvous）；
- 每节点 NPU 数 ≥ `--nproc`，trainer 使用 `--device-base..--device-base+nproc-1`；
- `HX_*` 环境变量语义保持不变（`HX_MULTINODE`/`HX_BARRIER_TOKEN` 由 launcher 注入，
  `HX_FREEZE_PATTERNS`、`HX_MODEL_INIT_DTYPE` 等由用户按需设置，launcher 转发）。
