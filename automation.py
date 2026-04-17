import subprocess
import time

def sync_data():
    print(f"[{time.ctime()}] Automated Sync: Fetching latest e-commerce transactions...")
    subprocess.run(["python", "sales_pipeline.py"])

if __name__ == "__main__":
    # Daily sync
    while True:
        sync_data()
        time.sleep(86400)