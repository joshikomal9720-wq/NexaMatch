
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(2)

CSV_FILE = "NexaMatch_evaluation.csv"
EXPERIMENTAL_PATH = "training/nexamatch_minilm_experiment"

def get_similarity(model, resume, job):
    embeddings = model.encode(
        [resume, job],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=2
    )
    return float(np.dot(embeddings[0], embeddings[1]))


def main():
    df = pd.read_csv(CSV_FILE)

    required = [
        "pair_id",
        "resume_text_anonymized",
        "job_description",
        "human_match_score_0_to_1"
    ]

    if df[required].isnull().any().any():
        raise ValueError("Missing values found in evaluation data.")

    reference = df["human_match_score_0_to_1"].astype(float).to_numpy()

    print("Loading original model...")
    original = SentenceTransformer(
        "all-MiniLM-L6-v2", device="cpu"
    )

    print("Loading experimental model...")
    experimental = SentenceTransformer(
        EXPERIMENTAL_PATH, device="cpu"
    )

    baseline_scores = []
    experimental_scores = []

    for i, row in df.iterrows():
        resume = str(row["resume_text_anonymized"])
        job = str(row["job_description"])

        baseline_scores.append(
            get_similarity(original, resume, job)
        )

        experimental_scores.append(
            get_similarity(experimental, resume, job)
        )

        print(f"Completed {i + 1}/{len(df)} pairs")

    baseline = np.array(baseline_scores)
    fine_tuned = np.array(experimental_scores)

    baseline_mae = np.mean(np.abs(baseline - reference))
    experimental_mae = np.mean(np.abs(fine_tuned - reference))

    baseline_corr = pd.Series(baseline).corr(
        pd.Series(reference), method="spearman"
    )

    experimental_corr = pd.Series(fine_tuned).corr(
        pd.Series(reference), method="spearman"
    )

    df["original_model_score"] = baseline
    df["experimental_model_score"] = fine_tuned

    df.to_csv(
        "model_comparison_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n--- MODEL COMPARISON ---")
    print(f"Evaluation pairs: {len(df)}")
    print(f"Original MAE: {baseline_mae:.4f}")
    print(f"Experimental MAE: {experimental_mae:.4f}")
    print(f"Original Spearman: {baseline_corr:.4f}")
    print(f"Experimental Spearman: {experimental_corr:.4f}")

    print("\nDetailed results saved to model_comparison_results.csv")
    print("These are preliminary synthetic-data results, not real-world validation.")


if __name__ == "__main__":
    main()
