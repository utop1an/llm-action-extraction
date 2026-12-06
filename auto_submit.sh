#!/bin/bash
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

MAX_GPU=7
POLL_INTERVAL=180

# Context length limits (prevent Ollama 0.40 from auto-selecting 128K-256K ctx and spilling to CPU)
CTX_NL2P="OLLAMA_CONTEXT_LENGTH=4096,SINGULARITYENV_OLLAMA_CONTEXT_LENGTH=4096,APPTAINERENV_OLLAMA_CONTEXT_LENGTH=4096"
CTX_GPT2P="OLLAMA_CONTEXT_LENGTH=6144,SINGULARITYENV_OLLAMA_CONTEXT_LENGTH=6144,APPTAINERENV_OLLAMA_CONTEXT_LENGTH=6144"

# GPU partition node/GRES policies:
# - Always exclude gpusrv-10,gpusrv-11 (VRAM occupied by root vLLM services outside Slurm)
# - Exclude mlcv2 (11G 2080Ti) for models needing >=24G (gemma3-27b, llama3-70b)
# - Exclude gpusrv-6,gpusrv-7 (nvidia570 driver) for llama3-70b / gemma3-27b
GPU_LLAMA_FLAGS="--gres=gpu:2 --exclude=gpusrv-10,gpusrv-11,mlcv2,gpusrv-6,gpusrv-7"
GPU_GEMMA12_FLAGS="--gres=gpu:1 --exclude=gpusrv-10,gpusrv-11"
GPU_GEMMA27_FLAGS="--gres=gpu:1 --exclude=gpusrv-10,gpusrv-11,mlcv2,gpusrv-6,gpusrv-7"

# Remaining 14 batches (all routed to gpu partition; planopt disabled due to long queue)
# Already submitted/completed prior to this queue:
# - llama3-70b: nl2p1 risec_dev_train (r1-5), nl2p1 ricoreca_all (r1-4), gpt2p risec_all (r1-4), gpt2p ricoreca_all (r1-4)
# - gemma3-12b: gpt2p risec_dev_train (r1-4), gpt2p ricoreca_all (r1-4)
# - gemma3-27b: nl2p1 risec_dev_train (r1-4), nl2p1 ricoreca_all (r1-2)
GPU_QUEUE=(
    # Priority 1: finish all llama3-70b r5 (3 tasks)
    "1|sbatch --array=5 ${GPU_LLAMA_FLAGS} --export=ALL,DATASET=ricoreca_all,LLAMA_CAMPAIGN_ID=ricoreca_all,${CTX_NL2P} hpc/nl2p1_llama33_70.slurm"
    "1|sbatch --array=5 ${GPU_LLAMA_FLAGS} --export=ALL,DATASET=risec_all,LLAMA_CAMPAIGN_ID=risec_all,${CTX_GPT2P} hpc/gpt2p_llama33_70.slurm"
    "1|sbatch --array=5 ${GPU_LLAMA_FLAGS} --export=ALL,DATASET=ricoreca_all,LLAMA_CAMPAIGN_ID=ricoreca_all,${CTX_GPT2P} hpc/gpt2p_llama33_70.slurm"

    # Priority 2: finish all gemma3-12b r5 (2 tasks)
    "1|sbatch --array=5 ${GPU_GEMMA12_FLAGS} --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train,${CTX_GPT2P} hpc/gpt2p_gemma3_12.slurm"
    "1|sbatch --array=5 ${GPU_GEMMA12_FLAGS} --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all,${CTX_GPT2P} hpc/gpt2p_gemma3_12.slurm"

    # Priority 3: remaining gemma3-27b batches + r5 (9 batches / 14 tasks)
    "1|sbatch --array=5 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train,${CTX_NL2P} hpc/nl2p1_gemma3_27.slurm"
    "2|sbatch --array=3-4 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all,${CTX_NL2P} hpc/nl2p1_gemma3_27.slurm"
    "1|sbatch --array=5 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all,${CTX_NL2P} hpc/nl2p1_gemma3_27.slurm"
    "2|sbatch --array=1-2 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train,${CTX_GPT2P} hpc/gpt2p_gemma3_27.slurm"
    "2|sbatch --array=3-4 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train,${CTX_GPT2P} hpc/gpt2p_gemma3_27.slurm"
    "1|sbatch --array=5 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train,${CTX_GPT2P} hpc/gpt2p_gemma3_27.slurm"
    "2|sbatch --array=1-2 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all,${CTX_GPT2P} hpc/gpt2p_gemma3_27.slurm"
    "2|sbatch --array=3-4 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all,${CTX_GPT2P} hpc/gpt2p_gemma3_27.slurm"
    "1|sbatch --array=5 ${GPU_GEMMA27_FLAGS} --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all,${CTX_GPT2P} hpc/gpt2p_gemma3_27.slurm"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "=== GPU_QUEUE (${#GPU_QUEUE[@]} entries, MAX_GPU=${MAX_GPU}) ==="
    for i in "${!GPU_QUEUE[@]}"; do
        item="${GPU_QUEUE[$i]}"
        echo "$((i + 1)). [need=${item%%|*}] ${item#*|}"
    done
    exit 0
fi

count_jobs() {
    squeue -u "$USER" -p gpu -r -h | wc -l
}

gpu_idx=0

while (( gpu_idx < ${#GPU_QUEUE[@]} )); do
    submitted_any=0

    while (( gpu_idx < ${#GPU_QUEUE[@]} )); do
        item="${GPU_QUEUE[$gpu_idx]}"
        need="${item%%|*}"
        cmd="${item#*|}"
        used=$(count_jobs)
        if (( MAX_GPU - used >= need )); then
            if eval "$cmd"; then
                echo "[$(date '+%F %T')] [gpu] Submitted ($((gpu_idx + 1))/${#GPU_QUEUE[@]}): $cmd"
                gpu_idx=$((gpu_idx + 1))
                submitted_any=1
                sleep 5
            else
                echo "[$(date '+%F %T')] [gpu] Failed to submit, will retry: $cmd" >&2
                break
            fi
        else
            break
        fi
    done

    if (( gpu_idx >= ${#GPU_QUEUE[@]} )); then
        break
    fi

    if (( submitted_any == 0 )); then
        sleep "$POLL_INTERVAL"
    fi
done

echo "[$(date '+%F %T')] All remaining submissions completed."
