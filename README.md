# NexaMatch
### AI-Based Resume and Job Description Matching Platform

NexaMatch is an AI-powered resume analysis and job-matching platform developed using Python and Streamlit. It analyzes resumes against job descriptions, identifies relevant skills, evaluates textual similarity, and helps users discover relevant job opportunities.

The project combines Natural Language Processing (NLP), machine learning techniques, and job-search integration to make resume evaluation more informative.

## 1. Key Features

- **Resume Upload:** Upload resumes in PDF format.
- **Job Description Matching:** Compare a resume with a given job description.
- **TF-IDF Similarity:** Measure textual similarity using TF-IDF and cosine similarity.
- **Semantic Similarity:** Use Sentence Transformers to understand contextual similarity between resumes and job descriptions.
- **Skill Analysis:** Identify matched and missing skills using a predefined skill dictionary and aliases.
- **Qualification Analysis:** Examine education and qualification evidence.
- **Experience Analysis:** Identify relevant experience requirements and evidence.
- **Job Recommendations:** Search for relevant job opportunities using JobSpy through an MCP integration.
- **Downloadable Reports:** Generate and download resume analysis reports.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Scikit-learn | TF-IDF and cosine similarity |
| Sentence Transformers | Semantic similarity |
| all-MiniLM-L6-v2 | Pre-trained sentence embedding model |
| Pandas and NumPy | Data processing |
| JobSpy | Job listing discovery |
| MCP | Communication with the job-search integration |

## 3. System Workflow

1. User uploads a resume.
2. The system extracts text from the uploaded document.
3. The extracted text undergoes preprocessing.
4. The user provides a job description.
5. TF-IDF and semantic similarity techniques compare the two documents.
6. The system identifies matched and missing skills.
7. Education and experience evidence are analyzed.
8. Relevant job opportunities can be searched using resume-derived search terms.
9. Results are displayed through the Streamlit interface.
10. The user can download the analysis report.

## 4. Project Architecture

The major components are:

- **User Interface:** Handles resume uploads, job description input, and result presentation.
- **Document Processing:** Extracts and prepares resume text.
- **Similarity Analysis:** Calculates textual and semantic similarity.
- **Skill Analysis:** Compares recognized skills against job requirements.
- **Qualification and Experience Analysis:** Examines relevant evidence in the resume.
- **Job Discovery:** Retrieves relevant job listings through the JobSpy MCP integration.
- **Report Generation:** Produces downloadable analysis reports.

## 5. Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Visual Studio Code (recommended)
- Internet connection for downloading dependencies and accessing the semantic model and job-search integration.

### Clone the Repository

```bash
git clone https://github.com/joshikomal9720-wq/NexaMatch.git
cd NexaMatch
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

**Note:** The JobSpy MCP integration may require its configured MCP runtime and dependencies to be available separately.

## 6. Fine-Tuning Experiment and Model Evaluation

A fine-tuning experiment was conducted to explore whether adapting the pre-trained Sentence Transformer model could improve resume–job description matching.

### Experimental Setup

- Base model: all-MiniLM-L6-v2
- Dataset: 100 synthetic resume–job description pairs
- Training-validation split: 80:20
- Epochs: 1
- Learning rate: 0.00001
- Maximum sequence length: 128
- Training environment: CPU with limited memory resources

The experiment was designed to test the training pipeline under available hardware constraints.

### Model Comparison

| Evaluation Metric | Original Model | Experimental Model |
|---|---:|---:|
| Mean Absolute Error (MAE) | 0.0772 | 0.0908 |
| Spearman Correlation | 0.2548 | 0.3610 |

The experimental model achieved a higher Spearman correlation but a higher MAE. The original model also performed better on 17 of the 25 evaluation pairs.

Therefore, the original all-MiniLM-L6-v2 model was retained in the final application.

**Experiment limitation:** The dataset consisted of synthetic examples rather than a sufficiently large, real-world labeled recruitment dataset. The results should not be interpreted as evidence of real-world model performance.

## 7. Project Structure

```text
NexaMatch/
│
├── docs/
│   ├── architecture.md
│   └── testing.md
│
├── training/
│   ├── README.txt
│   ├── synthetic_resume_job_pairs.csv
│   └── train_low_memory.py
│
├── app.py
├── compare_models.py
├── model_comparison_results.csv
├── NexaMatch_evaluation.csv
├── requirements.txt
├── run_nexamatch.bat
├── test_jobspy.py
├── .gitignore
└── README.md
```

The experimental model checkpoint is not included in the repository.

## 8. Testing

The project was tested for its major application workflows, including:

- Resume upload and text extraction.
- Job description input.
- Similarity analysis.
- Skill comparison.
- Qualification and experience analysis.
- Job-search integration.
- Report generation.

The project owner confirmed that the application was working without errors after testing.

## 9. Limitations

- The fine-tuning experiment used a small synthetic dataset.
- Model evaluation does not establish real-world recruitment accuracy.
- Skill recognition depends on the available skill dictionary and aliases.
- Education and experience evidence may require manual interpretation.
- Job availability and search results depend on the external job-search integration.
- Similarity scores should not be interpreted as guaranteed hiring probabilities.

## 10. Future Enhancements

- Evaluate the model using a larger, real-world, appropriately anonymized dataset.
- Improve skill extraction and recognition.
- Expand job-search sources and filtering.
- Improve model calibration and evaluation.
- Add more detailed analytics and reporting.
- Explore further optimization for low-resource hardware.

## 11. Project Information

**Project Name:** NexaMatch  
**Project Type:** MCA Major Project  
**Domain:** Artificial Intelligence, Machine Learning, and Natural Language Processing  
**Primary Language:** Python  
**Interface:** Streamlit  



*Developed as an academic project to explore AI-based resume analysis and job description matching.*