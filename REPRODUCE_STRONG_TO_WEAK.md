# 复现笔记：G-OPD Strong-to-Weak（Qwen3-32B → Qwen3-8B, Math）

本笔记记录将论文 §4.2.2（默认 strong-to-weak 蒸馏）复现到本地 primus 环境的全部改动。
目标实验：用 **Qwen3-32B** 当教师，对 **Qwen3-8B** 学生在 DeepMath-57K 上做 ExOPD，
在 AIME2024 / AIME2025 上跑在线评测；训练曲线写入 SwanLab + WandB。

对应运行脚本：[verl/examples/g_opd/run_qwen3-32b-8b-opd.sh](verl/examples/g_opd/run_qwen3-32b-8b-opd.sh)

---

## 1. 实验设置与论文对应关系

| 项目 | 选择 | 论文依据 |
|---|---|---|
| 蒸馏范式 | ExOPD（λ=1.25） | §4.1.2 找出 λ=1.25 后全篇固定不再调；§4.2 同样使用 |
| 教师 π* | Qwen3-32B (instruct) | §4.2.1 选择"更强教师"作为 strong-to-weak 教师 |
| 学生 π_θ | Qwen3-8B | 论文用 1.7B / 4B，这里换成 8B 同 setting |
| 参考模型 π_ref | Student base（= 8B 自身初始权重） | §4.2.2 **默认设置**：无 teacher pre-RL 时用 student base |
| 训练数据 | DeepMath-103K filtered_level6（57K） | §4.1.1：filter ≥ 6 难度得到 57K |
| 评测 | AIME2024 + AIME2025（n=32 采样） | §4.1.1：4 个数学竞赛集中的 2 个 |
| 优化步数 | ~110 步 = 2 epochs × 56 step/epoch | §B：strong-to-weak 用 100 步 |
| LR | 1e-5 | §B Table 6 |
| KL coef | 0（只靠 reverse-KL advantage） | 既有脚本/§B 一致 |
| rollout n | 1（训练）/ 32（验证） | §B + §4.1.1 |
| Rollout correction | token-level IS，threshold=5.0，bypass=false | §4.1.1 |

---

## 2. 与原 `run_qwen3-32b-8b-opd.sh` 的差异

原文件其实是 1.7B/4B 脚本的副本，所有路径都是占位 (`Qwen/Qwen3-1.7B`)。本次改写为：

### 2.1 模型路径（按 qtc_cot 约定）
```bash
STUDENT_PATH="/primus_datasets/primus_data/qwen_3_8B_v5qtsc"
TEACHER_PATH="${PRIMUS_SOURCE_CHECKPOINT_DIR}_xpfs/${PRIMUS_SOURCE_CHECKPOINT_ITERATION_DIRNAME}"
```
- 沿用 `qtc_cot/32B_pairwise_pure_dapo_MT_1token_pairwise.sh` 的 PRIMUS 路径模式
- 启动前用 `config.json` 检查；若顶层缺失自动探测 `<path>/<basename>/config.json` 子目录（也是 qtc_cot 的容错模式）

### 2.2 数据路径
```bash
DATA_ROOT=/primus_datasets/primus_data/G-OPD-Training-Data_1AB0yA
TRAIN_FILE=${DATA_ROOT}/DeepMath-103K/train_filtered_level6.parquet
TEST_FILES=[ ${DATA_ROOT}/AIME2024/test.parquet, ${DATA_ROOT}/AIME2025/test.parquet ]
```

### 2.3 OPD/G-OPD 关键开关
```bash
actor_rollout_ref.model.path=${STUDENT_PATH}                 # π_θ
+actor_rollout_ref.model.base_model_path=${STUDENT_PATH}     # π_base for student
+actor_rollout_ref.ref.model.path=${TEACHER_PATH}            # π*  教师 32B
+actor_rollout_ref.ref.model.base_model_path=${STUDENT_PATH} # π_ref = student base（§4.2.2 默认）
actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True
actor_rollout_ref.actor.policy_loss.lambda_vals=1.25         # ExOPD
```
> 这四行同时打开后触发 [dp_actor.py:486-552](verl/verl/workers/actor/dp_actor.py#L486-L552) 的 G-OPD 分支：
> `A_t = π_θ − π_base − λ·(π* − π_base)`。改 λ=1.0 回到标准 OPD（脚本底部的对照块）。

### 2.4 SwanLab / WandB 接入
- API key **硬编码**了，与 qtc_cot 一致（团队内共用 key），便于上集群直接跑；如需替换设环境变量覆盖：
  ```bash
  export SWANLAB_API_KEY=<new-key>
  export WANDB_API_KEY=<new-key>
  ```
- `trainer.logger='["console","swanlab","wandb"]'` → 三处同时记录
- verl fork 已原生支持 swanlab（参考 [tracking.py:96-116](verl/verl/utils/tracking.py#L96-L116)），不需要额外的 eval 代码改写
- `trainer.log_val_generations=10` 把前 10 条 AIME 推理结果作为 `val/generations` 表格写到 swanlab

### 2.5 dp_actor.py 增量：显式记录 OPD 专用指标
verl 默认 **不打印 reverse_kl** —— 它只进 `advantages` 然后被 `critic/advantages/*` 间接捕获。
我在 [dp_actor.py:534-552](verl/verl/workers/actor/dp_actor.py#L534-L552) 增加了显式日志：

```python
# OPD-specific diagnostics (G-OPD / ExOPD)
with torch.no_grad():
    _rk = torch.masked_select(reverse_kl, response_mask.bool())
    micro_batch_metrics["actor/opd_reverse_kl/mean"]     = _rk.mean().item()
    micro_batch_metrics["actor/opd_reverse_kl/abs_mean"] = _rk.abs().mean().item()
    micro_batch_metrics["actor/opd_reverse_kl/std"]      = _rk.std().item()
    if "base_log_prob" in model_inputs and "base_ref_log_prob" in model_inputs:
        _rc = torch.masked_select(ref_log_prob − base_log_prob, response_mask)
        micro_batch_metrics["actor/opd_reward_correction/mean"]     = _rc.mean()
        micro_batch_metrics["actor/opd_reward_correction/abs_mean"] = _rc.abs().mean()
    micro_batch_metrics["actor/opd_lambda_vals"] = float(lambda_vals)
```
含义：
- `actor/opd_reverse_kl/mean` —— 学生 vs 教师/参考的 reverse-KL 当前均值，**等价于 OPD 的负 reward**。曲线应单调下降（学生在拟合教师）
- `actor/opd_reverse_kl/abs_mean` —— 衡量绝对偏离度，比 mean 更稳
- `actor/opd_reward_correction/mean` —— `log π* − log π_base` 的均值，衡量教师相对学生 base 的"额外信号强度"
- `actor/opd_lambda_vals` —— 把 λ 也写进去，多组实验对比时方便区分

### 2.6 容量参数（针对 16 × 80GB）
| 参数 | 值 | 理由 |
|---|---|---|
| `ROLLOUT_TP` | 4 | 8B 学生 TP=4 → 4 个 vLLM 实例 × 16k 响应有足够 KV cache |
| `GPU_MEM_UTIL` | 0.65 | 给 32B 教师 FSDP reload 留头空间 |
| `PPO_MICRO_BS` | 2 | 8B 学生用 grad checkpointing，micro=2 安全 |
| `ACTOR_LOGPROB_MICRO_BS` | 4 | 8B 学生 forward 较轻 |
| `REF_LOGPROB_MICRO_BS` | 2 | 32B 教师 forward 较重 |
| `PPO_MAX_TOK` | 32768 | 与论文/原脚本一致 |
| `optimizer_offload` | True | 8B Adam offload 到 CPU，省 ~5 GB/GPU 给 vLLM |
| `param_offload` (ref) | True | 32B 教师不算 ref logprob 时 offload 到 CPU |

### 2.7 训练步数 & qtc_cot 对齐
- qtc_cot 用 `TRAIN_FILES_EPOCHS=[5]` 是因为它配 `SequentialFileDataset` 多文件迭代
- 这里 DeepMath 只有 1 个 parquet → 用 `trainer.total_epochs=2` 是等价做法（更简单）
- 57K / bs 1024 ≈ 56 step/epoch；2 epochs ≈ 112 步 ≈ 论文 100 步预算
- `save_freq=25` / `test_freq=10` 与 qtc_cot 一致

同步从 qtc_cot 沿用的小细节：
- `data_loader_seed`、`actor.optim.warmup_style=constant`
- `actor_rollout_ref.nccl_timeout=7200`（防 32B forward 慢导致超时）
- NCCL_IB/P2P/SHM env vars

---

## 3. SwanLab 中能看到的指标（确认清单）

verl 框架本身（无须手改）会把以下指标分发到所有 logger（含 swanlab）：

### Actor / RL 训练
- `actor/pg_loss`、`actor/grad_norm`、`actor/entropy`
- `actor/ppo_kl`、`actor/pg_clipfrac`、`actor/pg_clipfrac_lower`
- `actor/kl_loss`、`actor/kl_coef`（KL 系数若开）
- `actor/lr/0`（学习率）

### 本次新增（OPD 专用）
- `actor/opd_reverse_kl/mean`、`.../abs_mean`、`.../std`
- `actor/opd_reward_correction/mean`、`.../abs_mean`
- `actor/opd_lambda_vals`

### Rollout / 数据统计
- `critic/score/{mean,max,min}` — 原始打分
- `critic/rewards/{mean,max,min}` — token-level 总 reward
- `critic/advantages/{mean,max,min}` — 这就是 −reverse_kl 的统计版
- `response_length/{mean,max,min,clip_ratio}` — 论文 Fig 5(b)
- `response_length_non_aborted/{mean,max,min}` — 排除空回复后的长度
- `prompt_length/{mean,max,min}`

### Rollout correction (IS) 诊断
- `rollout_corr/is_weight/{mean,max,min}`、ESS 等
- `rollout_corr/kl/*`、`rollout_corr/chi2/*`

### 验证（验证集 = AIME24 + AIME25）
- `val-core/aime24/reward/mean@32` — 论文 Table 3 第一列指标
- `val-core/aime25/reward/mean@32`
- `val/generations` — swanlab table，每次验证抽 10 条 AIME 题完整解题轨迹

### 时序 / 吞吐
- `timing_s/{rollout,old_log_prob,RefPolicy,base_log_probs,adv,update_actor,testing}`
- `perf/total_num_tokens`、`perf/throughput`、`perf/mfu`

---

## 4. 16 GPU 资源预估

假设 **16 × 80GB（H100/H200）**，要么 1×16 单机要么 2×8 双机。

| 部件 | 总 BF16 大小 | FSDP × 16 后 per-GPU | 备注 |
|---|---|---|---|
| 8B 学生 params | 16 GB | 1 GB | actor，要梯度 |
| 8B Adam optimizer | ~80 GB (fp32 master + 2 moments) | 5 GB（不 offload）/ ~0（offload True） | 默认开 `optimizer_offload=True` |
| 8B gradients (fp32) | 32 GB | 2 GB | |
| 32B 教师 params | 64 GB | 4 GB | 仅 forward，不要梯度，且 `param_offload=True` 闲时回 CPU |
| 8B activations（PPO_MICRO_BS=2 + 18k tok + grad ckpt） | — | ~6-10 GB | |
| vLLM rollout（8B + TP=4） | — | 8 GB params + 25-35 GB KV cache | `GPU_MEM_UTIL=0.65` |
| 32B ref forward activations（REF_BS=2 + grad ckpt） | — | ~5 GB | |

**峰值 per-GPU 估算**：
- 训练 actor 时：1 + 2 + 8（activations） + 35（vLLM cache 占用） ≈ **46 GB**
- 计算 32B ref logprob 时：1 + 4 + 5 + 35 ≈ **45 GB**
- 计算 8B base logprob 时（同 actor，但只前向）：1 + 6 + 35 ≈ **42 GB**

→ 80 GB × 0.65 = 52 GB 阈值内，有 ~5 GB 余量。**安全可跑**。

**如遇 OOM 的降级顺序**：
1. `GPU_MEM_UTIL=0.55`（减 vLLM cache）
2. `ROLLOUT_TP=8`（更窄 TP，每卡 KV cache 减半）
3. `REF_LOGPROB_MICRO_BS=1`
4. `PPO_MICRO_BS=1`
5. `actor_rollout_ref.actor.fsdp_config.param_offload=True`（最后手段，会拖慢训练）

**如显存有富余，可以更激进**：
- `GPU_MEM_UTIL=0.75`、`PPO_MICRO_BS=4`、`ACTOR_LOGPROB_MICRO_BS=8`

---

## 5. 启动方式

### 16 卡单机
```bash
cd /Users/schzickhim/G-OPD/verl
export NNODES=1 NGPUS_PER_NODE=16
bash examples/g_opd/run_qwen3-32b-8b-opd.sh
```

### 2 节点 × 8 卡（默认）
```bash
# 由 primus 调度自动注入 WORLD_SIZE/RANK/MASTER_ADDR
bash examples/g_opd/run_qwen3-32b-8b-opd.sh
```
脚本读取 `WORLD_SIZE` 作为 `NNODES` 默认值。若要套用 qtc_cot 的 master/worker Ray 启动模式（`ray start --head` + `ray job submit`），把 qtc_cot 脚本 233-528 行整段贴在 `python3 -m verl.trainer.main_ppo` 之前即可（这里没合并是因为单机模式 verl 内部已自动初始化 ray，不需要外层壳）。

### 常用 env 覆盖
- 路径：`STUDENT_PATH`、`TEACHER_PATH`、`DATA_ROOT`、`CKPT_ROOT`
- 容量：`ROLLOUT_TP`、`GPU_MEM_UTIL`、`PPO_MICRO_BS`、`PPO_MAX_TOK`、`REF_LOGPROB_MICRO_BS`、`ACTOR_LOGPROB_MICRO_BS`
- 训练：`TOTAL_EPOCHS`、`SAVE_FREQ`、`TEST_FREQ`、`ACTOR_LR`
- 集群：`NGPUS_PER_NODE`、`NNODES`
- 日志：`SWANLAB_API_KEY`、`WANDB_API_KEY`、`WANDB_MODE`

---

## 6. 期望结果（论文 Table 3 类比）

论文只跑了 1.7B / 4B 学生，8B 学生是新点；理论上效果会更高。预期 SwanLab 中的曲线趋势：

| 曲线 | 趋势 |
|---|---|
| `val-core/aime24/reward/mean@32` | 应明显高于 Base 8B；ExOPD 应高于 OPD ≥ 2 pp |
| `actor/opd_reverse_kl/mean` | 训练中单调下降（学生在向教师/参考靠拢） |
| `actor/opd_reward_correction/mean` | 维持稳定正值（教师相对学生 base 的"提升信号"） |
| `response_length/mean` | ExOPD 会让长度上升（论文 Fig 5(b)） |
| `actor/entropy` | ExOPD 比 OPD 略高（论文 Fig 5(c)） |
| `critic/rewards/mean` | 上升 |

---

## 7. 关键源码索引

| 文件 | 行号 | 作用 |
|---|---|---|
| [dp_actor.py](verl/verl/workers/actor/dp_actor.py) | 486–533 | G-OPD/ExOPD/多教师 advantage 公式 |
| [dp_actor.py](verl/verl/workers/actor/dp_actor.py) | **534–552** | **本次新增** — OPD 专用 metrics |
| [ray_trainer.py](verl/verl/trainer/ppo/ray_trainer.py) | 1186–1289 | 教师 logprob + base logprob 调度 |
| [ray_trainer.py](verl/verl/trainer/ppo/ray_trainer.py) | 350–359 | base_model_path 解析 |
| [actor.py](verl/verl/workers/config/actor.py) | 32–57 | `PolicyLossConfig` 三个新字段 |
| [tracking.py](verl/verl/utils/tracking.py) | 96–116 | swanlab logger 接入 |
| [metric_utils.py](verl/verl/trainer/ppo/metric_utils.py) | 80–200 | `compute_data_metrics` 输出列表 |
| [rollout_corr_helper.py](verl/verl/trainer/ppo/rollout_corr_helper.py) | 全文 | rollout correction（IS/RS） |
