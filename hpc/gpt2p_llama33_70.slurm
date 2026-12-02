#! /bin/bash
#SBATCH --job-name=act-llama3-70b
#SBATCH --array=1-5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --constraint="a100|a6000|l40s"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --mail-type=END
#SBATCH --mail-user=u7244650@anu.edu.au
#SBATCH --output=%x_%j.log

set -euo pipefail

pwd; hostname; date
echo "--- running ---"

BASE=$HOME/llm-action-extraction
MODEL_DIR=$HOME/ollama_models
SIF=$HOME/ollama.sif
OLLAMA_MODEL="llama3.3:70b"
MODEL_KEY="llama3-70b"
SOLVERS="${SOLVERS:-gpt3_to_plan gpt3_to_plan_random}"
DATASET="${DATASET:-}"
LIMIT="${LIMIT:-}"
SELECTION_SEED="${SELECTION_SEED:-}"
COREF="${COREF:-none}"
COREF_DIR="${COREF_DIR:-}"
RESUME="${RESUME:-1}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-1}"
JOB_ID_FOR_PORT="${SLURM_JOB_ID:-$$}"
OLLAMA_PORT="${OLLAMA_PORT:-$((20000 + JOB_ID_FOR_PORT % 20000))}"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:${OLLAMA_PORT}}"
export SINGULARITYENV_OLLAMA_HOST="$OLLAMA_HOST"
export APPTAINERENV_OLLAMA_HOST="$OLLAMA_HOST"

# A staged checkout already isolates its relative results and logs.
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "$BASE" != "${REPEAT_DIR:-}" ]]; then
    CAMPAIGN_ID="${LLAMA_CAMPAIGN_ID:-${SLURM_ARRAY_JOB_ID:?}}"
    REPEAT_ROOT="/work/results/${MODEL_KEY}-gpt2p-repeats/$CAMPAIGN_ID/r$SLURM_ARRAY_TASK_ID"
    export SINGULARITYENV_EXPERIMENT_RESULTS_DIR="$REPEAT_ROOT/results"
    export APPTAINERENV_EXPERIMENT_RESULTS_DIR="$SINGULARITYENV_EXPERIMENT_RESULTS_DIR"
    export SINGULARITYENV_EXPERIMENT_LOGS_DIR="$REPEAT_ROOT/logs"
    export APPTAINERENV_EXPERIMENT_LOGS_DIR="$SINGULARITYENV_EXPERIMENT_LOGS_DIR"
    echo "Repeat results: $SINGULARITYENV_EXPERIMENT_RESULTS_DIR"
fi

mkdir -p "$MODEL_DIR"

# 1. Start Ollama
echo "Starting Ollama on $OLLAMA_HOST"
singularity exec --nv \
  -B "$MODEL_DIR:/ollama" \
  "$SIF" \
  ollama serve &

OLLAMA_PID=$!
trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT

# 2. Wait for Ollama
echo "Waiting for Ollama..."
OLLAMA_STARTUP_DEADLINE=$((SECONDS + 120))
until curl -fs --max-time 2 "http://${OLLAMA_HOST}/api/tags" >/dev/null; do
    if ! kill -0 "$OLLAMA_PID" 2>/dev/null || (( SECONDS >= OLLAMA_STARTUP_DEADLINE )); then
        echo "Ollama did not become ready on $OLLAMA_HOST" >&2
        exit 1
    fi
    sleep 2
done

# 3. Pull model (cached after first run)
if ! singularity exec -B "$MODEL_DIR:/ollama" "$SIF" ollama show "$OLLAMA_MODEL" >/dev/null 2>&1; then
    singularity exec -B "$MODEL_DIR:/ollama" "$SIF" ollama pull "$OLLAMA_MODEL"
fi

# 4. Run experiments
for SOLVER in $SOLVERS; do
    SOLVER_COREF="$COREF"
    SOLVER_SELECTION_SEED=""
    case "$SOLVER" in
        nl2p_coref|nl2p_1_coref)
            SOLVER_COREF="llm"
            ;;
        gpt3_to_plan_random|gpt3toplan_random)
            if [ -n "$SELECTION_SEED" ]; then
                SOLVER_SELECTION_SEED="$SELECTION_SEED"
            elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
                SOLVER_SELECTION_SEED="$((SLURM_ARRAY_TASK_ID - 1))"
            else
                SOLVER_SELECTION_SEED="0"
            fi
            ;;
    esac

    echo "Running solver: $SOLVER model: $MODEL_KEY coref: $SOLVER_COREF${SOLVER_SELECTION_SEED:+ selection_seed: $SOLVER_SELECTION_SEED}"

    ARGS=(-s "$SOLVER" -m "$MODEL_KEY")
    if [ -n "$DATASET" ]; then
        ARGS+=(-d "$DATASET")
    fi
    if [ -n "$LIMIT" ]; then
        ARGS+=(-l "$LIMIT")
    fi
    if [ "$SOLVER_COREF" != "none" ]; then
        ARGS+=(--coref "$SOLVER_COREF")
    fi
    if [ -n "$COREF_DIR" ]; then
        ARGS+=(--coref-dir "$COREF_DIR")
    fi
    if [ -n "$SOLVER_SELECTION_SEED" ]; then
        ARGS+=(--selection-seed "$SOLVER_SELECTION_SEED")
    fi
    if [ "$RESUME" != "0" ]; then
        ARGS+=(--resume)
    fi
    if [ -n "$CHECKPOINT_EVERY" ]; then
        ARGS+=(--checkpoint-every "$CHECKPOINT_EVERY")
    fi

    singularity exec --nv \
        -B "$MODEL_DIR:/ollama" \
        -B "$BASE:/work" \
        "$SIF" \
        bash -lc 'cd /work && exec python3 -u experiment.py "$@"' bash "${ARGS[@]}"

    sacct -j "$SLURM_JOB_ID" \
      --format=JobID,JobName,MaxRSS,MaxVMSize,State,Elapsed \
      >> "${SOLVER}_${MODEL_KEY}_${SLURM_JOB_ID}.log"

    echo "Completed solver: $SOLVER"
done

echo "--- done ---"
date
