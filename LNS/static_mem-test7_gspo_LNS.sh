set -x
#gspo, lns data, weight 0.25,0.25,0.25,0.25

# =============================================================================
# 1. 환경 설정
# =============================================================================
# .env 파일 로드 (루트 폴더)

# =============================================================================
# ASYNC_REWARD=1 -> 커스텀 리워드 함수 계산이 Ray로 비동기 실행
# ASYNC_REWARD=0 -> 리워드 함수 계산이 동기 실행
# =============================================================================
export ASYNC_REWARD=1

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

#phase 설정
experiment_name="${EXPERIMENT_NAME:-static_mem-test_gspo_balanced_test7}"
project_name='new_dataset_LNS'
# 모델 경로 (필요 시 환경변수/override로 변경)
model_path="Qwen/Qwen3-VL-8B-Instruct"

# Reward 가중치 (환경변수로 오버라이드 가능)
export REWARD_W_FORMAT="${REWARD_W_FORMAT:-0.25}"
export REWARD_W_JUDGE="${REWARD_W_JUDGE:-0.25}"
export REWARD_W_NDCG="${REWARD_W_NDCG:-0.25}"
export REWARD_W_MEMORY="${REWARD_W_MEMORY:-0.25}"
export MEMORY_DYNAMIC="${MEMORY_DYNAMIC:-FALSE}"
export LNS_MEMORY_TEST7="${LNS_MEMORY_TEST7:-true}"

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
search_url="http://163.239.28.21:5002/search"
allow_revisit_top_seen_page="${ALLOW_REVISIT_TOP_SEEN_PAGE:-true}"

#Total max response length
single_turn_max_response_length=512
total_max_response_length=$((single_turn_max_response_length * max_turns))

# Frozen Generator 설정 (Phase 2)
frozen_model="gpt-5-mini-2025-08-07"
export FROZEN_MODEL_NAME="${FROZEN_MODEL_NAME:-$frozen_model}"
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

default_tool_config_path="$PROJECT_DIR/verl/tools/LNS/config/LNS_tool_config.yaml"
static_mem_tool_config_path="${STATIC_MEM_TOOL_CONFIG_PATH:-$PROJECT_DIR/verl/tools/LNS/config/LNS_tool_config_static_mem.yaml}"
tool_config_path="$default_tool_config_path"
#static memory base promt choice
export LNS_STATIC_MEM_BASE_PROMPT="${LNS_STATIC_MEM_BASE_PROMPT:-$PROJECT_DIR/verl/tools/LNS/prompt/static_mem_prompt_base_test7.txt}"

#dynamic vs static
if [ "$MEMORY_DYNAMIC" = "FALSE" ]; then
    tool_config_path="$static_mem_tool_config_path"
fi


TRAIN_DATA="${TRAIN_DATA:-${PROJECT_DIR}/data/rag/lns_combined_train.parquet}"
VAL_DATA="${VAL_DATA:-${PROJECT_DIR}/data/rag/lns_MADQA_val.parquet}"

best_ckpt_top_k="${BEST_CKPT_TOP_K:-2}"

async_reward_overrides=()
if [ "${ASYNC_REWARD:-0}" -eq 1 ]; then
    async_reward_overrides=(
        reward_model.use_reward_loop=False
        reward_model.launch_reward_fn_async=True
    )
fi


python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='search_multiturn_grpo' \
    custom_reward_function.path="$PROJECT_DIR/verl/utils/reward_score/phase2_reward.py" \
    custom_reward_function.name=compute_score \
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
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.0003 \
    actor_rollout_ref.actor.clip_ratio_high=0.0004 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.n=$n_agent \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.phase="phase2" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.update_weights_bucket_megabytes=128 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.logger='["console","wandb"]' \
    trainer.rollout_data_dir=./logs/memory_test/${experiment_name}_rollout_${RUN_TS} \
    trainer.validation_data_dir=./logs/memory_test/${experiment_name}_val_${RUN_TS} \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$n_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.best_ckpt_top_k=$best_ckpt_top_k \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA"  \
    trainer.total_epochs=1 \
    \
    data.image_key=images \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.rollout.max_model_len=16384 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=$sglang_attention_backend \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=$sglang_mm_attention_backend \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$tool_config_path" \
    retriever.url=$search_url \
    actor_rollout_ref.rollout.multi_turn.tool_settings.allow_revisit_top_seen_page=$allow_revisit_top_seen_page \
    "${async_reward_overrides[@]}" \
    "$@"
