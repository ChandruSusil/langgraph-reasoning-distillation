import os
import json
import argparse
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
import google.generativeai as genai
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Pydantic schemas for structured outputs
class SFTQuestionAnswer(BaseModel):
    instruction: str = Field(
        description="A technical prompt, question, or coding task about LangGraph based on the documentation."
    )
    response: str = Field(
        description="A comprehensive, detailed, correct, and idiomatic answer or Python code block using LangGraph."
    )

class DPOPreferencePair(BaseModel):
    prompt: str = Field(
        description="A coding challenge, state-graph design query, or bug-fixing task about LangGraph."
    )
    chosen: str = Field(
        description="The correct, optimal, and bug-free code or explanation implementing the LangGraph logic."
    )
    rejected: str = Field(
        description="A subtly incorrect, buggy, or outdated LangGraph implementation (e.g., in-place state mutation, wrong edge routing, using deprecated APIs)."
    )

class BatchOutput(BaseModel):
    sft_pairs: List[SFTQuestionAnswer] = Field(description="List of Supervised Fine-Tuning QA pairs.")
    dpo_pairs: List[DPOPreferencePair] = Field(description="List of Direct Preference Optimization pairs.")

def load_all_docs(docs_dir: str) -> List[Dict[str, str]]:
    """Recursively loads all markdown and mdx files from the docs folder."""
    docs = []
    for root, _, files in os.walk(docs_dir):
        for file in files:
            if file.endswith(('.md', '.mdx')):
                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, docs_dir)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    docs.append({
                        "filename": rel_path,
                        "content": content
                    })
                except Exception as e:
                    print(f"Warning: Could not read {file_path}: {e}")
    return docs

def generate_batch(
    model: genai.GenerativeModel,
    doc_content: str,
    filename: str,
    target_sft: int = 15,
    target_dpo: int = 10
) -> Dict[str, Any]:
    """Generates a batch of SFT and DPO pairs for a specific documentation file."""
    prompt = f"""
You are a world-class AI researcher and expert software engineer specialized in LangGraph (advanced multi-agent workflows).
Your task is to generate high-quality synthetic training data based on the official documentation provided below.

Source File: {filename}
---
{doc_content}
---

Please generate:
1. Exactly {target_sft} diverse, high-quality technical QA pairs (SFT style) covering the concepts, syntax, and coding patterns in the document.
2. Exactly {target_dpo} high-quality preference pairs (DPO style) highlighting best practices. The "rejected" code should contain common pitfalls described in the docs, such as:
   - Modifying state in-place instead of returning updates.
   - Forgetting to register reducers.
   - Incorrect routing or infinite loops in conditional edges.
   - Outdated API signatures (e.g., using old v0.1 paradigms when v0.2/v0.3 or the Functional API is standard).

Make sure the questions/prompts are realistic coding challenges or developer queries.
Make sure the answers are production-grade Python code or highly technical, precise explanations.
"""
    
    # Generation config with structured JSON output schema
    config = genai.types.GenerationConfig(
        response_mime_type="application/json",
        response_schema=BatchOutput,
        temperature=0.7,
    )
    
    # API request retry loop
    max_retries = 8
    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt, generation_config=config)
            # Parse the JSON response
            return json.loads(response.text)
        except Exception as e:
            error_str = str(e)
            if "429" in error_str:
                # Handle rate limit quota
                wait_time = 30 + (5 * attempt)
                print(f"Rate limit / Quota exceeded (429) on {filename}. Waiting {wait_time}s for quota window to reset...")
            else:
                wait_time = (2 ** attempt) + 5
                print(f"API Error encountered on {filename}: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
            
    raise RuntimeError(f"Failed to generate data for {filename} after {max_retries} attempts.")

def main():
    parser = argparse.ArgumentParser(description="Synthetic Data Generation Pipeline using Gemini 1.5 Pro")
    parser.add_argument("--docs-dir", type=str, default="data/raw_docs", help="Path to input documentation directory")
    parser.add_argument("--sft-out", type=str, default="data/sft_dataset.jsonl", help="Output path for SFT dataset")
    parser.add_argument("--dpo-out", type=str, default="data/dpo_dataset.jsonl", help="Output path for DPO dataset")
    parser.add_argument("--dry-run", action="store_true", help="Run a quick test on a single document file generating 3 QA/DPO pairs")
    args = parser.parse_args()

    # Verify API Key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set in .env file.", file=sys.stderr)
        sys.exit(1)
        
    genai.configure(api_key=api_key)
    
    # Initialize model (gemini-3.5-flash)
    model = genai.GenerativeModel("gemini-3.5-flash")

    print(f"Loading documentation from {args.docs_dir}...")
    docs = load_all_docs(args.docs_dir)
    print(f"Loaded {len(docs)} documentation files.")
    
    if len(docs) == 0:
        print("Error: No documentation files found. Please run download_docs.py first.", file=sys.stderr)
        sys.exit(1)

    # Output directories
    os.makedirs(os.path.dirname(args.sft_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.dpo_out), exist_ok=True)

    # Dry run config
    if args.dry_run:
        print("Running in DRY-RUN mode. Using only 1 file and generating small batch...")
        docs = docs[:1]
        target_sft = 3
        target_dpo = 2
    else:
        target_sft = 75
        target_dpo = 50

    # Check existing outputs to resume from checkpoint
    processed_files = set()
    sft_count = 0
    dpo_count = 0

    if os.path.exists(args.sft_out):
        try:
            with open(args.sft_out, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        sft_count += 1
        except Exception:
            pass

    if os.path.exists(args.dpo_out):
        try:
            with open(args.dpo_out, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        dpo_count += 1
        except Exception:
            pass

    processed_count = min(sft_count // target_sft, dpo_count // target_dpo)
    print(f"Resuming pipeline checkpoint. Already generated {sft_count} SFT and {dpo_count} DPO pairs (approx. {processed_count} files).")

    # Open files in append mode to resume
    with open(args.sft_out, "a", encoding="utf-8") as fsft, open(args.dpo_out, "a", encoding="utf-8") as fdpo:
        for idx, doc in enumerate(docs):
            # Skip already processed files
            if idx < processed_count:
                continue

            filename = doc["filename"]
            content = doc["content"]
            
            # Skip empty or negligible files
            if len(content.strip()) < 100:
                continue
                
            print(f"[{idx+1}/{len(docs)}] Processing {filename} ({len(content)} chars)...")
            
            try:
                batch_data = generate_batch(model, content, filename, target_sft, target_dpo)
                
                # Write SFT pairs
                sft_pairs = batch_data.get("sft_pairs", [])
                for pair in sft_pairs:
                    fsft.write(json.dumps(pair, ensure_ascii=False) + "\n")
                sft_count += len(sft_pairs)
                
                # Write DPO pairs
                dpo_pairs = batch_data.get("dpo_pairs", [])
                for pair in dpo_pairs:
                    fdpo.write(json.dumps(pair, ensure_ascii=False) + "\n")
                dpo_count += len(dpo_pairs)
                
                print(f"  -> Generated {len(sft_pairs)} SFT and {len(dpo_pairs)} DPO pairs. Total SFT: {sft_count}, Total DPO: {dpo_count}")
                
                # Delay to respect API rate limits (15 RPM)
                time.sleep(4.5)
                
            except Exception as e:
                print(f"Error processing {filename}: {e}. Skipping to next file...")
                continue

    print(f"\nData generation completed successfully!")
    print(f"SFT Dataset saved to: {args.sft_out} (Total: {sft_count} pairs)")
    print(f"DPO Dataset saved to: {args.dpo_out} (Total: {dpo_count} pairs)")

if __name__ == "__main__":
    main()
