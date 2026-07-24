# LangGraph Synthetic Data Distillation Pipeline

An end-to-end pipeline to distill advanced multi-agent orchestration reasoning from **Gemini 1.5 Pro** into a highly specialized **Llama-3 8B Instruct** model using **QLoRA fine-tuning** via **Unsloth** on free Kaggle GPUs.

By targeting **LangGraph** (a stateful multi-agent system framework), this project bridges the knowledge gap of standard base models regarding state graphs, custom reducer schemas, routing mechanisms, and the newly released **LangGraph Functional API**.

---

## Features

1. **Long-Context Synthetic Data Engine**: Combines the official LangGraph MDX/MD guides and documentation, prompting Gemini 1.5 Pro to extract, synthesize, and format complex QA pairs (SFT) and preference chosen/rejected pairs (DPO).
2. **PEFT QLoRA Fine-tuning**: Fine-tunes Llama-3 8B Instruct using Unsloth (which provides up to 5x training speedup and 60%+ VRAM savings). Fits comfortably on free Kaggle T4 GPUs (~12GB VRAM used vs. 16GB standard).
3. **85% Model Size Reduction**: Saves model weights as lightweight adapters (~20MB to ~100MB) instead of the full 16GB checkpoint, making deployment fast and cost-effective.
4. **Hugging Face Hub Integration**: Automation scripts to push datasets and trained adapter checkpoints directly to the Hugging Face Hub.

---

## Project Structure

```text
synthetic_data_distillation/
├── data/                         # Created at runtime (ignored by git)
│   ├── raw_docs/                 # Downloaded LangGraph MDX source documentation
│   ├── sft_dataset.jsonl         # Generated QA pairs
│   └── dpo_dataset.jsonl         # Generated preference pairs
├── .env.template                 # Template for environment keys
├── .gitignore                    # Ensures keys/datasets are not committed
├── download_docs.py              # Clones docs from GitHub
├── generate_synthetic_data.py    # Generates QA/DPO pairs via Gemini
├── kaggle_train_notebook.ipynb   # Jupyter Notebook for Kaggle GPU training
├── requirements.txt              # Local python requirements
├── upload_to_hf.py               # Packages and uploads dataset to Hugging Face
└── README.md                     # Documentation
```

---

## Setup Instructions

### 1. Prerequisites
- A Google Gemini API Key. Get one at [Google AI Studio](https://aistudio.google.com/).
- A Hugging Face account and a [Write Access Token](https://huggingface.co/settings/tokens).
- A Kaggle account (to access free GPU notebook time).

### 2. Local Installation
Clone or copy this project to your directory, navigate to `synthetic_data_distillation/`, and set up your python environment:
```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Keys
Copy the template `.env.template` to `.env`:
```bash
cp .env.template .env
```
Open `.env` and fill in your keys:
```env
GEMINI_API_KEY=AIzaSy...
HF_TOKEN=hf_...
```

---

## Step-by-Step Execution Workflow

### Step 1: Download Documentation Source Files
Run the downloader script to pull the official LangGraph conceptual guides, tutorials, and API files from GitHub:
```bash
python download_docs.py
```
This clones `langchain-ai/docs` and copies the files into `data/raw_docs/`.

### Step 2: Generate Synthetic Dataset
To perform a quick validation (dry-run) using a single document file:
```bash
python generate_synthetic_data.py --dry-run
```
To generate the full dataset (runs through all 34 source files, extracting ~5,000 QA and preference pairs):
```bash
python generate_synthetic_data.py
```
*Note: Depending on your Gemini API tier rate limits, this script automatically handles rate limiting using exponential backoff and saves progress incrementally.*

### Step 3: Upload Dataset to Hugging Face Hub
Upload your datasets (with `sft` and `dpo` splits under a single repo):
```bash
python upload_to_hf.py --repo-id "your-hf-username/langgraph-distillation-dataset"
```

### Step 4: Fine-tune on Kaggle GPUs
1. Open [Kaggle](https://www.kaggle.com/) and create a new Notebook.
2. In the right panel of the notebook editor, set **Accelerator** to **GPU T4 x2** or **GPU T4**.
3. Import the `kaggle_train_notebook.ipynb` file (File > Import Notebook).
4. Add your **Hugging Face Token** as a secret:
   - Go to Add-ons > Secrets in the Kaggle notebook menu.
   - Add a key named `HF_TOKEN` with your write token value.
5. In the notebook code cells, replace the placeholder dataset name (`HF_REPO_ID`) and output model name (`MODEL_REPO_ID`) with your own Hugging Face repo names.
6. Click **Run All** to install Unsloth, load the model in 4-bit, fine-tune using your uploaded synthetic dataset, and push the trained adapters back to your Hugging Face space.

---

## Inference with Fine-Tuned Model

Once the model adapter is uploaded to Hugging Face, you can run inference using the following snippet (requires a GPU environment):

```python
from unsloth import FastLanguageModel
import torch

# Load the model and the base 4-bit model automatically
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "your-hf-username/langgraph-llama3-adapter",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

# Design user prompt
messages = [
    {"role": "user", "content": "Write a LangGraph state graph that handles manual review interrupt inputs."}
]
inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")

# Generate
outputs = model.generate(input_ids=inputs, max_new_tokens=512, use_cache=True)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
