#!/usr/bin/env bash
set -x

# ========= 基本配置 =========

project_name="ucpo_example"

formatted_timestamp="$(date +%Y%m%d%H%M%S)"
exp_name="${project_name}_${formatted_timestamp}"

working_dir="$(pwd)"

tensorboard_dir="${working_dir}/logs/${exp_name}/tensorboards"
ckpts_dir="${working_dir}/ckpts/${exp_name}"

# ========= 环境变量（对应 get_env_cmd）=========
export PYTHONPATH="${working_dir}:$PYTHONPATH"
export TENSORBOARD_DIR="${tensorboard_dir}"

# ========= 训练相关配置 =========
adv_estimator="ucpo"

max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 24))

n_gpus_per_node=8

model_path="Qwen/Qwen3-8B"
# model_path="meta-llama__Llama-3.1-8B-Instruct"
reward_reward_script_path="${working_dir}/recipe/ucpo/reward_fn/uc_reward.py"

train_file="${working_dir}/../data/train/math_dapo_17k_processed_uc.parquet"
test_file="${train_file}" # update

# ========= 执行 =========
mkdir -p "${tensorboard_dir}"
mkdir -p "${ckpts_dir}"


python3 -m recipe.ucpo.main_ucpo \
  algorithm.adv_estimator="${adv_estimator}" \
  data.train_files="${train_file}" \
  data.val_files="${test_file}" \
  data.prompt_key=prompt \
  data.train_batch_size=64 \
  data.max_prompt_length=4096 \
  data.max_response_length="${max_response_length}" \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  actor_rollout_ref.model.path="${model_path}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size="${n_gpus_per_node}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${n_gpus_per_node}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
  actor_rollout_ref.rollout.n="${n_gpus_per_node}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  algorithm.use_kl_in_reward=False \
  trainer.critic_warmup=0 \
  trainer.logger='["console","tensorboard"]' \
  custom_reward_function.path="${reward_reward_script_path}" \
  +trainer.tensorboard_dir="${tensorboard_dir}" \
  trainer.project_name="${project_name}" \
  trainer.experiment_name="${exp_name}" \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node="${n_gpus_per_node}" \
  trainer.save_freq=50 \
  trainer.total_epochs=20 \
  trainer.test_freq=1000 \
  trainer.val_before_train=False \
  trainer.default_local_dir="${ckpts_dir}" \
  trainer.resume_mode=auto $@
