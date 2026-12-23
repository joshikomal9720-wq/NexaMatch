"""
Low-memory experimental fine-tuning for NexaMatch.

Uses a direct PyTorch loop instead of SentenceTransformer.fit(), so the
optional Hugging Face `datasets` package is not required.
Does not modify app.py or the original model.
"""
import argparse
import csv
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer


def load_rows(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            resume = row["resume_text"].strip()
            job = row["job_description"].strip()
            label = float(row["similarity_label"])
            if resume and job and 0.0 <= label <= 1.0:
                rows.append((resume, job, label))
    if len(rows) < 10:
        raise ValueError("Need at least 10 valid resume/job pairs.")
    return rows


def cosine_score(model, resume, job, device):
    # Tokenize only one pair at a time to keep memory use low.
    # Use the underlying tokenizer directly. It returns tensor-only inputs,
    # avoiding text metadata returned by some Sentence Transformers versions.
    features = model.tokenizer(
        [resume, job],
        padding=True,
        truncation=True,
        max_length=model.max_seq_length,
        return_tensors="pt",
    )
    features = {key: value.to(device) for key, value in features.items()}
    output = model(features)
    embeddings = output["sentence_embedding"]
    return F.cosine_similarity(
        embeddings[0].unsqueeze(0),
        embeddings[1].unsqueeze(0),
        dim=1
    ).squeeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="synthetic_resume_job_pairs.csv")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", default="nexamatch_minilm_experiment")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    # Conservative CPU configuration.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    random.seed(42)
    torch.manual_seed(42)
    rows = load_rows(args.data)
    random.shuffle(rows)
    split_at = max(1, int(len(rows) * 0.8))
    train_rows, validation_rows = rows[:split_at], rows[split_at:]

    print(f"Pairs: {len(rows)} | train: {len(train_rows)} | validation: {len(validation_rows)}")
    print("Loading one model copy on CPU...")
    device = torch.device("cpu")
    model = SentenceTransformer(args.model, device=str(device))
    model.max_seq_length = 128

    # AdamW is created once; only one pair is processed in each step.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

    print("Starting low-memory CPU training (one pair per step)...")
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train_rows)
        running_loss = 0.0

        for step, (resume, job, target) in enumerate(train_rows, start=1):
            optimizer.zero_grad(set_to_none=True)
            predicted = cosine_score(model, resume, job, device)
            target_tensor = torch.tensor(target, dtype=predicted.dtype, device=device)
            loss = F.mse_loss(predicted, target_tensor)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach())

            if step % 10 == 0 or step == len(train_rows):
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | "
                    f"pair {step}/{len(train_rows)} | "
                    f"mean training loss: {running_loss / step:.4f}"
                )

    # Report validation loss without updating weights.
    model.eval()
    validation_loss = 0.0
    with torch.no_grad():
        for resume, job, target in validation_rows:
            predicted = cosine_score(model, resume, job, device)
            target_tensor = torch.tensor(target, dtype=predicted.dtype, device=device)
            validation_loss += float(F.mse_loss(predicted, target_tensor))

    if validation_rows:
        validation_loss /= len(validation_rows)
        print(f"Validation MSE on synthetic holdout: {validation_loss:.4f}")

    model.save(args.output)
    print(f"\nExperimental model saved to: {Path(args.output).resolve()}")
    print("The original NexaMatch model and app.py were not changed.")
    print("This synthetic-data run is only a pipeline experiment.")
    print("Do not use this model in the app unless it beats the baseline")
    print("on a separate, real, representative evaluation dataset.")


if __name__ == "__main__":
    main()
