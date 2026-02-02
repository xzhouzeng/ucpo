#!/bin/bash

# Simple Qwen3 Evaluation Runner
# Usage: ./run.sh [model_path]

cd eval

MODEL_PATH="Qwen/Qwen3-8B"

echo "Running Qwen3 Evaluation with model: $MODEL_PATH"

# Run math evaluation
echo "=== Running Math Evaluation ==="
python3 eval_math.py --model_name "$MODEL_PATH"

# Run general evaluation  
echo "=== Running General Evaluation ==="
python3 eval_general.py --model_name "$MODEL_PATH"

echo "Evaluation completed!"