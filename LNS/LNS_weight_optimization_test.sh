#!/usr/bin/env bash

set -x

# =============================================================================
# 1. 환경 설정
# =============================================================================
# ASYNC_REWARD=1 -> 커스텀 리워드 함수 계산이 Ray로 비동기 실행
# ASYNC_REWARD=0 -> 리워드 함수 계산이 동기 실행
export ASYNC_REWARD="${ASYNC_REWARD:-1}"

pip install google-generativeai --break-system-packages > /dev/null 2>&1

if [ -f .env ]; then
    echo ">>> .env 파일 로드 중..."
    export $(grep -v '^#' .env | xargs)
fi

export PYTHONNOUSERSITE=1

export FROZEN_SOCKS5_PROXY=socks5://localhost:1055
frozen_generator_backend="local"  # local or external
export FROZEN_GENERATOR_BACKEND="$frozen_generator_backend"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
n_gpus=$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")

# Ray 임시 디렉토리 설정 (AF_UNIX 경로 길이 제한 107바이트 대응)
mkdir -p /tmp/ray_$USER
export TMPDIR=/tmp/ray_$USER
export RAY_TMPDIR=/tmp/ray_$USER

# WandB 설정
export WANDB_API_KEY=$WANDB_API_KEY
export WANDB_PROJECT='DDAI_revised'

export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=True
sglang_attention_backend="${SGLANG_ATTENTION_BACKEND:-triton}"
sglang_mm_attention_backend="${SGLANG_MM_ATTENTION_BACKEND:-triton_attn}"

# =============================================================================
# 2. 실험 설정
# =============================================================================
experiment_name="${EXPERIMENT_NAME:-weight_optimization_test1}"
project_name='new_dataset_LNS'
model_path="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"

# 초기 reward 가중치
export REWARD_W_FORMAT="${REWARD_W_FORMAT:-0.25}"
export REWARD_W_JUDGE="${REWARD_W_JUDGE:-0.25}"
export REWARD_W_NDCG="${REWARD_W_NDCG:-0.25}"
export REWARD_W_MEMORY="${REWARD_W_MEMORY:-0.25}"

# [수정 의도] 현재 코드에서 소비되지 않는 use_self_alignment_term 설정을 제거해 스크립트와 실제 동작을 일치시킴
#weight optimization
initial_weights="[${REWARD_W_FORMAT},${REWARD_W_JUDGE},${REWARD_W_NDCG},${REWARD_W_MEMORY}]" #시작 가중치
reward_names="${REWARD_NAMES:-['format_score','judge_score','ndcg','memory_reward']}"
alignment_reward_names="${ALIGNMENT_REWARD_NAMES:-['judge_score','ndcg']}"
weight_accumulation_steps="${WEIGHT_ACCUMULATION_STEPS:-2}" #alignment를 몇 번 계산한 후 가중치를 업데이트할지(평균내서 한번에)
alignment_compute_steps="${ALIGNMENT_COMPUTE_STEPS:-10}" #gradient 자체를 몇 step마다 계산할지
regularization_factor="${REGULARIZATION_FACTOR:-1e-5}"
target_layer_ids="${TARGET_LAYER_IDS:-[10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]}"
#format hard gating: format 실패 샘플을 weight optimization에서 제외
#True: format_score=0이면 모든 개별 reward를 0으로 마스킹, valid_ratio < min_valid_ratio이면 alignment 스킵
use_format_hard_gating="${USE_FORMAT_HARD_GATING:-True}"
#alignment 계산 최소 format 통과 비율 (이 비율 미만이면 alignment 스킵)
min_valid_ratio="${MIN_VALID_RATIO:-0.3}"




# 배치 크기 설정
# - train_batch_size: 원본 프롬프트 수
# - n_agent: 프롬프트당 생성할 응답 수
train_batch_size=64
ppo_mini_batch_size=16
ppo_micro_batch_size_per_gpu=8
log_prob_micro_batch_size_per_gpu=8
n_agent=8

# 기타 설정
tensor_model_parallel_size=1
max_turns=10

# Retriever 설정
search_url="${SEARCH_URL:-http://163.239.28.21:5002/search}"
allow_revisit_top_seen_page="${ALLOW_REVISIT_TOP_SEEN_PAGE:-true}"

# Total max response length
single_turn_max_response_length="${SINGLE_TURN_MAX_RESPONSE_LENGTH:-512}"
total_max_response_length=$((single_turn_max_response_length * max_turns))

# Frozen Generator 설정 (Phase 2)
frozen_model="${FROZEN_MODEL_NAME:-gpt-5-mini-2025-08-07}"
export FROZEN_MODEL_NAME="$frozen_model"
export FROZEN_API_KEY="${FROZEN_API_KEY:-$OPENAI_API_KEY}"
export FROZEN_BASE_URL="${FROZEN_BASE_URL:-$OPENAI_BASE_URL}"

# =============================================================================
# 3. 로그 디렉토리 생성
# =============================================================================
mkdir -p ./logs

# =============================================================================
# 4. Ray 메모리 설정
# =============================================================================
export RAY_memory_usage_threshold=0.995

ulimit -n 65535

PROJECT_DIR="$(pwd)"
CONFIG_PATH="$PROJECT_DIR/verl/experimental/agent_loop/config"
RUN_TS=$(date +%m%d_%H%M)

#base promt choice
export LNS_STATIC_MEM_BASE_PROMPT="${LNS_STATIC_MEM_BASE_PROMPT:-$PROJECT_DIR/verl/tools/LNS/prompt/static_mem_prompt_base_test5.txt}"

#데이터 설정
TRAIN_DATA="${TRAIN_DATA:-${PROJECT_DIR}/data/rag/lns_rag_mixed_train.parquet}"
VAL_DATA="${VAL_DATA:-${PROJECT_DIR}/data/rag/lns_MADQA_val.parquet}"

# checkpoint 저장
best_ckpt_top_k="${BEST_CKPT_TOP_K:-2}"

async_reward_overrides=()
if [ "${ASYNC_REWARD:-0}" -eq 1 ]; then
    async_reward_overrides=(
        reward_model.use_reward_loop=False
        reward_model.launch_reward_fn_async=True
    )
fi

# [수정 의도] optimization CLI 인자에서 사용되지 않는 use_self_alignment_term 전달을 제거해 실행 설정을 단순화함
python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='search_multiturn_grpo' \
    +train_strategy.method='optimization' \
    custom_reward_function.path="$PROJECT_DIR/verl/utils/reward_score/phase2_reward.py" \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_names="$reward_names" \
    +custom_reward_function.weights="$initial_weights" \
    +custom_reward_function.alignment_reward_names="$alignment_reward_names" \
    +custom_reward_function.use_format_hard_gating="$use_format_hard_gating" \
    +custom_reward_function.min_valid_ratio="$min_valid_ratio" \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=$train_batch_size \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=$total_max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.0003 \
    actor_rollout_ref.actor.clip_ratio_high=0.0004 \
    +actor_rollout_ref.actor.weight_accumulation_steps="$weight_accumulation_steps" \
    +actor_rollout_ref.actor.alignment_compute_steps="$alignment_compute_steps" \
    +actor_rollout_ref.actor.regularization_factor="$regularization_factor" \
    +actor_rollout_ref.actor.target_layer_ids="$target_layer_ids" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.n=$n_agent \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.phase="phase2" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_manager.name=multi_objective_optimization \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.logger='["console","wandb"]' \
    trainer.rollout_data_dir=./logs/dynamic_weight_test/${experiment_name}_rollout_${RUN_TS} \
    trainer.validation_data_dir=./logs/dynamic_weight_test/${experiment_name}_val_${RUN_TS} \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$n_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=20 \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    trainer.total_epochs=3 \
    data.image_key=images \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.rollout.max_model_len=16384 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=$sglang_attention_backend \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=$sglang_mm_attention_backend \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    retriever.url=$search_url \
    actor_rollout_ref.rollout.multi_turn.tool_settings.allow_revisit_top_seen_page=$allow_revisit_top_seen_page \
    "${async_reward_overrides[@]}" \
    "$@"
