#!/bin/bash

MAX=7
QUEUE=(
    # llama3-70b
    "3|sbatch --array=1-3 --gres=gpu:6000b:1 --export=ALL,DATASET=ricoreca_all,LLAMA_CAMPAIGN_ID=ricoreca_all hpc/nl2p1_llama33_70.slurm"
    "2|sbatch --array=4-5 --gres=gpu:6000b:1 --export=ALL,DATASET=ricoreca_all,LLAMA_CAMPAIGN_ID=ricoreca_all hpc/nl2p1_llama33_70.slurm"
    "3|sbatch --array=1-3 --gres=gpu:6000b:1 --export=ALL,DATASET=risec_all,LLAMA_CAMPAIGN_ID=risec_all hpc/gpt2p_llama33_70.slurm"
    "2|sbatch --array=4-5 --gres=gpu:6000b:1 --export=ALL,DATASET=risec_all,LLAMA_CAMPAIGN_ID=risec_all hpc/gpt2p_llama33_70.slurm"
    "3|sbatch --array=1-3 --gres=gpu:6000b:1 --export=ALL,DATASET=ricoreca_all,LLAMA_CAMPAIGN_ID=ricoreca_all hpc/gpt2p_llama33_70.slurm"
    "2|sbatch --array=4-5 --gres=gpu:6000b:1 --export=ALL,DATASET=ricoreca_all,LLAMA_CAMPAIGN_ID=ricoreca_all hpc/gpt2p_llama33_70.slurm"

    # gemma3-12b
    # "5|sbatch --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train hpc/nl2p1_gemma3_12.slurm"
    # "5|sbatch --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all hpc/nl2p1_gemma3_12.slurm"
    "5|sbatch --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train hpc/gpt2p_gemma3_12.slurm"
    "5|sbatch --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all hpc/gpt2p_gemma3_12.slurm"

    # gemma3-27b
    "5|sbatch --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train hpc/nl2p1_gemma3_27.slurm"
    "5|sbatch --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all hpc/nl2p1_gemma3_27.slurm"
    "5|sbatch --export=ALL,DATASET=risec_dev_train,GEMMA_CAMPAIGN_ID=risec_dev_train hpc/gpt2p_gemma3_27.slurm"
    "5|sbatch --export=ALL,DATASET=ricoreca_all,GEMMA_CAMPAIGN_ID=ricoreca_all hpc/gpt2p_gemma3_27.slurm"
)

for item in "${QUEUE[@]}"; do
    need="${item%%|*}"
    cmd="${item#*|}"

    while true; do
        used=$(squeue -u "$USER" -r -h | wc -l)
        if [ $((MAX - used)) -ge "$need" ] && eval "$cmd"; then
            echo "Submitted: $cmd"
            sleep 10
            break
        fi
        sleep 600
    done
done
