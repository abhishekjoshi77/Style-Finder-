"""Helper script to setup and run the Style Finder app."""
import os
import sys
import subprocess

def main():
    print("--- Style Finder Setup ---")

    # 1. Configure API Key
    if not os.path.exists(".env"):
        print("\nNo .env file found.")
        key = input("Please paste your OpenAI API Key (sk-...): ").strip()
        if key:
            with open(".env", "w", encoding="utf-8") as f:
                f.write(f"OPENAI_API_KEY={key}\n")
            print("Key saved to .env")
        else:
            print("No key provided. The app may fail if the key is not set in environment variables.")

    # 2. Install Dependencies
    print("\nChecking dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        return

    # 3. Check/Create Dataset
    dataset_path = "swift-style-embeddings.pkl"
    if not os.path.exists(dataset_path):
        print(f"\nDataset {dataset_path} not found. Generating dummy dataset...")
        # Run generation in subprocess to ensure pandas is loaded
        gen_script = (
            "import pandas as pd; "
            "import numpy as np; "
            "data = [{'Embedding': np.random.rand(2048).astype(np.float32), "
            "'Image URL': 'http://example.com/img.jpg', "
            "'Item Name': f'Sample Item {i}', "
            "'Price': '$99.99', 'Link': '#'} for i in range(10)]; "
            "pd.DataFrame(data).to_pickle('swift-style-embeddings.pkl'); "
            "print('Dummy dataset created.')"
        )
        try:
            subprocess.check_call([sys.executable, "-c", gen_script])
        except subprocess.CalledProcessError as e:
            print(f"Error creating dataset: {e}")
            return

    # 4. Run Application
    print("\nStarting App...")
    subprocess.check_call([sys.executable, "app.py"])

if __name__ == "__main__":
    main()