# Build data/mlenergy_b200.csv from ML.ENERGY's public leaderboard data.
# Run from the repo folder:  python data/build_dataset.py
import glob, json, os, subprocess
import pandas as pd

if not os.path.exists("leaderboard"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ml-energy/leaderboard.git"], check=True)

rows = []
for path in sorted(glob.glob("leaderboard/public/data/models/*.json")):
    d = json.load(open(path))
    if d["task"] not in ("lm-arena-chat", "gpqa"):   # chat = reasoning off, gpqa = reasoning on
        continue
    b200 = [c for c in d["configurations"] if c["gpu_model"] == "B200"]
    if not b200:
        continue
    best = min(b200, key=lambda c: c["energy_per_token_joules"])   # most efficient B200 setup
    rows.append({"model_id": d["model_id"], "task": d["task"],
                 "precision": d["weight_precision"],
                 "active_params_b": d["activated_params_billions"],
                 "total_params_b": d["total_params_billions"],
                 "num_gpus": best["num_gpus"],
                 "energy_per_token_j": best["energy_per_token_joules"]})

df = pd.DataFrame(rows)
df.to_csv("data/mlenergy_b200.csv", index=False)
print(f"Wrote {len(df)} rows to data/mlenergy_b200.csv")
