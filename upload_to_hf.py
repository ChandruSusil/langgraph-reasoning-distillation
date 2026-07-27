import os
import argparse
import sys
from dotenv import load_dotenv
from datasets import load_dataset, DatasetDict

# Load environment variables
load_dotenv()

def main():
    parser = argparse.ArgumentParser(description="Upload Synthetic Datasets to Hugging Face Hub")
    parser.add_argument("--repo-id", type=str, required=True, help="Hugging Face repo ID (e.g., 'your-username/langgraph-distillation-dataset')")
    parser.add_argument("--sft-file", type=str, default="data/sft_dataset.jsonl", help="Path to SFT JSONL file")
    parser.add_argument("--dpo-file", type=str, default="data/dpo_dataset.jsonl", help="Path to DPO JSONL file")
    args = parser.parse_args()

    # Verify HF Token
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("Error: HF_TOKEN environment variable not set in .env file.", file=sys.stderr)
        print("Please add HF_TOKEN=your_token to your .env file with write access.", file=sys.stderr)
        sys.exit(1)

    print("Checking dataset files...")
    sft_exists = os.path.exists(args.sft_file)
    dpo_exists = os.path.exists(args.dpo_file)

    if not sft_exists and not dpo_exists:
        print(f"Error: Neither {args.sft_file} nor {args.dpo_file} was found. Please generate the data first.", file=sys.stderr)
        sys.exit(1)

    dataset_dict = {}

    if sft_exists:
        print(f"Loading SFT dataset from {args.sft_file}...")
        try:
            # Load dataset from JSON
            sft_dataset = load_dataset("json", data_files=args.sft_file, split="train")
            dataset_dict["sft"] = sft_dataset
            print(f"Loaded SFT split with {len(sft_dataset)} rows.")
        except Exception as e:
            print(f"Error loading SFT dataset: {e}", file=sys.stderr)
    else:
        print(f"Warning: SFT file {args.sft_file} not found. Skipping SFT split.")

    if dpo_exists:
        print(f"Loading DPO dataset from {args.dpo_file}...")
        try:
            dpo_dataset = load_dataset("json", data_files=args.dpo_file, split="train")
            dataset_dict["dpo"] = dpo_dataset
            print(f"Loaded DPO split with {len(dpo_dataset)} rows.")
        except Exception as e:
            print(f"Error loading DPO dataset: {e}", file=sys.stderr)
    else:
        print(f"Warning: DPO file {args.dpo_file} not found. Skipping DPO split.")

    if not dataset_dict:
        print("Error: No datasets were successfully loaded.", file=sys.stderr)
        sys.exit(1)

    print(f"Pushing dataset to Hugging Face Hub: {args.repo_id}...")
    try:
        # Upload SFT split
        if "sft" in dataset_dict:
            print("Uploading SFT split...")
            dataset_dict["sft"].push_to_hub(args.repo_id, config_name="sft", split="train", token=hf_token, private=False)
            
        # Upload DPO split
        if "dpo" in dataset_dict:
            print("Uploading DPO split...")
            dataset_dict["dpo"].push_to_hub(args.repo_id, config_name="dpo", split="train", token=hf_token, private=False)

        print("\nDataset uploaded successfully! You can view it on Hugging Face Hub at:")
        print(f"https://huggingface.co/datasets/{args.repo_id}")
    except Exception as e:
        print(f"\nError uploading to Hugging Face: {e}", file=sys.stderr)
        print("Verify your HF_TOKEN has write permission and that your repo ID matches your Hugging Face username namespace.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
