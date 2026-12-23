NexaMatch low-memory fine-tuning starter — corrected v3

FILES
- synthetic_resume_job_pairs.csv: 100 illustrative resume/job-description pairs.
- train_low_memory.py: CPU-only experimental fine-tuning script.

SETUP
1. Extract these files into your existing NexaMatch `training` folder.
2. Replace the old `train_low_memory.py` and `README.txt`.
3. Keep the existing CSV file (the CSV in this package is identical in purpose and content).
4. In PowerShell opened in the `training` folder, run:

    ..\.venv\Scripts\python.exe train_low_memory.py --data synthetic_resume_job_pairs.csv --epochs 1

This version uses the underlying tokenizer to pass tensor-only inputs, avoiding a compatibility issue with Sentence Transformers 6.1.0.
No additional package is required.

RESOURCE SETTINGS
CPU only, two PyTorch threads, one resume/job pair per step, maximum sequence length 128, one epoch.

IMPORTANT
The data is synthetic and labels are illustrative. This run checks the training pipeline only; it cannot prove the model is better. Do not replace the original NexaMatch model or edit app.py. Evaluate any experimental model against the original using separate, real, representative, carefully labeled data before considering adoption.
