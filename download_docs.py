import os
import shutil
import subprocess
import sys

def main():
    repo_url = "https://github.com/langchain-ai/docs.git"
    temp_dir = os.path.join("downloads", "docs-repo")
    target_docs_dir = os.path.join("downloads", "docs-repo", "src", "oss", "langgraph")
    dest_dir = os.path.join("data", "raw_docs")

    # Cleanup old downloads
    if os.path.exists("downloads"):
        print("Cleaning up old downloads folder...")
        shutil.rmtree("downloads", ignore_errors=True)
    if os.path.exists(dest_dir):
        print(f"Cleaning up old destination folder {dest_dir}...")
        shutil.rmtree(dest_dir, ignore_errors=True)

    os.makedirs("downloads", exist_ok=True)
    os.makedirs(dest_dir, exist_ok=True)

    print(f"Cloning {repo_url} (depth=1)...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, temp_dir],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        print("Clone successful!")
    except subprocess.CalledProcessError as e:
        print(f"Error cloning repository: {e.stderr.decode()}", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(target_docs_dir):
        print(f"Error: Target documentation directory not found at {target_docs_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Copying LangGraph documentation from {target_docs_dir} to {dest_dir}...")
    
    # Copy files recursively
    for root, dirs, files in os.walk(target_docs_dir):
        rel_path = os.path.relpath(root, target_docs_dir)
        if rel_path == ".":
            dest_root = dest_dir
        else:
            dest_root = os.path.join(dest_dir, rel_path)
        
        os.makedirs(dest_root, exist_ok=True)
        
        for file in files:
            # Copy only doc and configuration files
            if file.endswith(('.md', '.mdx', '.ipynb', '.json')):
                src_file = os.path.join(root, file)
                dest_file = os.path.join(dest_root, file)
                shutil.copy2(src_file, dest_file)

    # Cleanup temp folder
    print("Cleaning up temporary clone directory...")
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("Documentation download completed successfully!")

if __name__ == "__main__":
    main()
