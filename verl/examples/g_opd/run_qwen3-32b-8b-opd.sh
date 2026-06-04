#!/usr/bin/env bash
# =============================================================================
# G-OPD Strong-to-Weak Distillation (Paper §4.2.2)
#   Teacher : Qwen3-32B  (PRIMUS checkpoint, off-the-shelf instruct variant)
#   Student : Qwen3-8B   (primus local path)
#   Data    : DeepMath-103K filtered_level6 (57K samples)
#   Eval    : AIME2024 / AIME2025
#   Logger  : SwanLab + WandB
#   Hardware: 16 × 80GB GPUs (single node 16-GPU OR 2 × 8-GPU via WORLD_SIZE)
#
# Defaults to running ExOPD (lambda_vals=1.25). Standard OPD block at the
# bottom (commented) for direct comparison.
# =============================================================================

set -x
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

# -----------------------------------------------------------------------------
# Loggers (aligned with recipe/qtc_cot/32B_pairwise_pure_dapo_MT_1token_pairwise.sh)
# -----------------------------------------------------------------------------
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-frOBXmEbPrwe4xmsNzG8W}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-./swanlog}"
export WANDB_API_KEY="${WANDB_API_KEY:-9cf4dac09c017acebfe2eef4f9e3411adfd53e61}"
export WANDB_MODE="${WANDB_MODE:-online}"
export USED_MODEL="no_api"

# NCCL settings (from qtc_cot reference)
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
STUDENT_PATH="${STUDENT_PATH:-/primus_datasets/primus_data/qwen_3_8B_v5qtsc}"
TEACHER_PATH="${TEACHER_PATH:-${PRIMUS_SOURCE_CHECKPOINT_DIR}_xpfs/${PRIMUS_SOURCE_CHECKPOINT_ITERATION_DIRNAME}}"

# Auto-probe subdirectory if config.json missing at the top level (qtc_cot pattern)
for var in STUDENT_PATH TEACHER_PATH; do
  p="${!var}"
  if [ ! -f "${p}/config.json" ]; then
    _sub=$(basename "$p")
    if [ -f "${p}/${_sub}/config.json" ]; then
      eval "${var}=${p}/${_sub}"
      echo "✅ ${var} auto-resolved to ${p}/${_sub}"
    else
      echo "❌ ${var}=${p}/config.json missing (also tried ${p}/${_sub})"
      exit 1
    fi
  fi
done
echo "STUDENT_PATH = $STUDENT_PATH"
echo "TEACHER_PATH = $TEACHER_PATH"

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
DATA_ROOT="${DATA_ROOT:-/primus_datasets/primus_data/G-OPD-Training-Data_1AB0yA}"
TRAIN_FILE="${DATA_ROOT}/DeepMath-103K/train_filtered_level6.parquet"
AIME24_TEST="${DATA_ROOT}/AIME2024/test.parquet"
AIME25_TEST="${DATA_ROOT}/AIME2025/test.parquet"
TEST_FILES="['${AIME24_TEST}', '${AIME25_TEST}']"

for f in "$TRAIN_FILE" "$AIME24_TEST" "$AIME25_TEST"; do
  [ -f "$f" ] || { echo "❌ Missing data: $f"; exit 1; }
done

# -----------------------------------------------------------------------------
# Cluster topology — 16 GPUs total
#   A) single node 16×80GB → NNODES=1, NGPUS_PER_NODE=16
#   B) 2 nodes × 8×80GB    → NNODES=2 (or WORLD_SIZE=2), NGPUS_PER_NODE=8
# -----------------------------------------------------------------------------
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
NNODES="${NNODES:-${WORLD_SIZE:-2}}"
TOTAL_GPUS=$((NGPUS_PER_NODE * NNODES))
echo "TOTAL_GPUS = $TOTAL_GPUS  (NNODES=$NNODES × NGPUS_PER_NODE=$NGPUS_PER_NODE)"

# -----------------------------------------------------------------------------
# Capacity knobs — tuned for 16 × 80GB
# -----------------------------------------------------------------------------
# Student rollout: TP=4 → 4 vLLM replicas, enough KV cache for 16k responses
ROLLOUT_TP="${ROLLOUT_TP:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"

# 32B teacher (ref) logprob micro batch — keep small, FSDP shards
REF_LOGPROB_MICRO_BS="${REF_LOGPROB_MICRO_BS:-2}"
# 8B student (actor) logprob recompute under FSDP
ACTOR_LOGPROB_MICRO_BS="${ACTOR_LOGPROB_MICRO_BS:-4}"

# Actor update
PPO_MICRO_BS="${PPO_MICRO_BS:-2}"
PPO_MAX_TOK="${PPO_MAX_TOK:-32768}"
PPO_MINI_BS="${PPO_MINI_BS:-1024}"

# -----------------------------------------------------------------------------
# Optimisation (paper §B Table 6 + qtc_cot conventions)
# -----------------------------------------------------------------------------
ACTOR_LR="${ACTOR_LR:-1e-5}"
LR_WARMUP_RATIO="${LR_WARMUP_RATIO:-0.0}"
WARMUP_STYLE="${WARMUP_STYLE:-constant}"
DATA_SEED="${DATA_SEED:-42}"

# Training budget — paper §B uses ~100 steps for strong-to-weak.
# 57K / bs 1024 ≈ 56 step/epoch; 2 epochs ≈ 112 steps ≈ paper's ~100.
# Note: qtc_cot uses TRAIN_FILES_EPOCHS=[5] (SequentialFileDataset for multi-file).
# DeepMath is a single parquet → use trainer.total_epochs which is equivalent.
TOTAL_EPOCHS="${TOTAL_EPOCHS:-2}"
SAVE_FREQ="${SAVE_FREQ:-25}"
TEST_FREQ="${TEST_FREQ:-10}"

# -----------------------------------------------------------------------------
# Experiment naming
# -----------------------------------------------------------------------------
PROJECT_NAME="${PROJECT_NAME:-g-opd-strong-to-weak}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
CKPT_ROOT="${CKPT_ROOT:-/primus_oss/save_checkpoint/g-opd}"

LOGGERS='["console","swanlab","wandb"]'

# =============================================================================
# (Recommended) ExOPD strong-to-weak — lambda = 1.25, ref = student base
# =============================================================================
EXP_TAG_EXOPD="qwen3-8b-student_qwen3-32b-teacher_exopd_deepmath_${TIMESTAMP}"
python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.rollout_correction.rollout_is=token \
        algorithm.rollout_correction.rollout_is_threshold=5.0 \
        algorithm.rollout_correction.rollout_rs=null \
        algorithm.rollout_correction.bypass_mode=false \
        actor_rollout_ref.rollout.calculate_log_probs=true \
        actor_rollout_ref.nccl_timeout=7200 \
        data.train_files="${TRAIN_FILE}" \
        data.val_files="${TEST_FILES}" \
        data.train_batch_size="${PPO_MINI_BS}" \
        data.max_prompt_length=2048 \
        data.max_response_length=16384 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.shuffle=True \
        data.seed="${DATA_SEED}" \
        data.return_raw_chat=True \
        +data.apply_chat_template_kwargs.enable_thinking=False \
        +actor_rollout_ref.actor.data_loader_seed="${DATA_SEED}" \
        actor_rollout_ref.model.path="${STUDENT_PATH}" \
        +actor_rollout_ref.model.base_model_path="${STUDENT_PATH}" \
        +actor_rollout_ref.ref.model.path="${TEACHER_PATH}" \
        +actor_rollout_ref.ref.model.base_model_path="${STUDENT_PATH}" \
        actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio="${LR_WARMUP_RATIO}" \
        actor_rollout_ref.actor.optim.warmup_style="${WARMUP_STYLE}" \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True \
        actor_rollout_ref.actor.policy_loss.lambda_vals=1.25 \
        actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BS}" \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BS}" \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOK}" \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${ACTOR_LOGPROB_MICRO_BS}" \
        actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
        actor_rollout_ref.rollout.n=1 \
        actor_rollout_ref.rollout.max_num_batched_tokens="${PPO_MAX_TOK}" \
        actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.top_p=1.0 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
        actor_rollout_ref.rollout.val_kwargs.n=32 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${REF_LOGPROB_MICRO_BS}" \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.use_kl_in_reward=False \
        reward_model.reward_manager=naive \
        trainer.critic_warmup=0 \
        trainer.val_before_train=True \
        trainer.logger="${LOGGERS}" \
        trainer.log_val_generations=10 \
        trainer.project_name="${PROJECT_NAME}" \
        trainer.experiment_name="${EXP_TAG_EXOPD}" \
        trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
        trainer.nnodes="${NNODES}" \
        trainer.save_freq="${SAVE_FREQ}" \
        trainer.default_local_dir="${CKPT_ROOT}/${EXP_TAG_EXOPD}" \
        trainer.test_freq="${TEST_FREQ}" \
        trainer.total_epochs="${TOTAL_EPOCHS}" $@


# =============================================================================
# (Baseline) Standard OPD — lambda = 1.0
# Uncomment to run the OPD baseline for direct comparison vs ExOPD.
# =============================================================================
# EXP_TAG_OPD="qwen3-8b-student_qwen3-32b-teacher_opd_deepmath_${TIMESTAMP}"
# python3 -m verl.trainer.main_ppo \
#         algorithm.adv_estimator=grpo \
#         algorithm.rollout_correction.rollout_is=token \
#         algorithm.rollout_correction.rollout_is_threshold=5.0 \
#         algorithm.rollout_correction.rollout_rs=null \
#         algorithm.rollout_correction.bypass_mode=false \
#         actor_rollout_ref.rollout.calculate_log_probs=true \
#         actor_rollout_ref.nccl_timeout=7200 \
#         data.train_files="${TRAIN_FILE}" \
#         data.val_files="${TEST_FILES}" \
#         data.train_batch_size="${PPO_MINI_BS}" \
#         data.max_prompt_length=2048 \
#         data.max_response_length=16384 \
#         data.filter_overlong_prompts=True \
#         data.truncation='error' \
#         data.shuffle=True \
#         data.seed="${DATA_SEED}" \
#         data.return_raw_chat=True \
#         +data.apply_chat_template_kwargs.enable_thinking=False \
#         +actor_rollout_ref.actor.data_loader_seed="${DATA_SEED}" \
#         actor_rollout_ref.model.path="${STUDENT_PATH}" \
#         +actor_rollout_ref.ref.model.path="${TEACHER_PATH}" \
#         actor_rollout_ref.actor.optim.lr=1e-6 \
#         actor_rollout_ref.actor.optim.warmup_style="${WARMUP_STYLE}" \
#         actor_rollout_ref.model.use_remove_padding=True \
#         actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True \
#         actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BS}" \
#         actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BS}" \
#         actor_rollout_ref.actor.use_kl_loss=True \
#         actor_rollout_ref.actor.kl_loss_coef=0 \
#         actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#         actor_rollout_ref.actor.entropy_coeff=0 \
#         actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOK}" \
#         actor_rollout_ref.model.enable_gradient_checkpointing=True \
#         actor_rollout_ref.actor.fsdp_config.param_offload=False \
#         actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#         actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${ACTOR_LOGPROB_MICRO_BS}" \
#         actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
#         actor_rollout_ref.rollout.name=vllm \
#         actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
#         actor_rollout_ref.rollout.n=1 \
#         actor_rollout_ref.rollout.max_num_batched_tokens="${PPO_MAX_TOK}" \
#         actor_rollout_ref.rollout.temperature=1.0 \
#         actor_rollout_ref.rollout.top_p=1.0 \
#         actor_rollout_ref.rollout.val_kwargs.do_sample=True \
#         actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
#         actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
#         actor_rollout_ref.rollout.val_kwargs.n=32 \
#         actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${REF_LOGPROB_MICRO_BS}" \
#         actor_rollout_ref.ref.fsdp_config.param_offload=True \
#         algorithm.use_kl_in_reward=False \
#         reward_model.reward_manager=naive \
#         trainer.critic_warmup=0 \
#         trainer.val_before_train=True \
#         trainer.logger="${LOGGERS}" \
#         trainer.log_val_generations=10 \
#         trainer.project_name="${PROJECT_NAME}" \
#         trainer.experiment_name="${EXP_TAG_OPD}" \
#         trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
#         trainer.nnodes="${NNODES}" \
#         trainer.save_freq="${SAVE_FREQ}" \
#         trainer.default_local_dir="${CKPT_ROOT}/${EXP_TAG_OPD}" \
#         trainer.test_freq="${TEST_FREQ}" \
#         trainer.total_epochs="${TOTAL_EPOCHS}" $@
