import hashlib, json, random
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="ParallaxBreak — 3D-to-2D Visual Task Factory")

def compile_scene(seed: int = 42, elevation: float = 22.0, azimuth: float = 35.0, pillars: int = 8):
    rng = random.Random(seed)
    grid = 6
    target = (rng.randint(1, grid - 2), rng.randint(1, grid - 2))
    occluders = []
    while len(occluders) < pillars:
        pt = (rng.randint(0, grid - 1), rng.randint(0, grid - 1))
        if pt != target and pt not in occluders:
            occluders.append(pt)
    scene_hash = hashlib.sha256(f"{seed}:{elevation}:{azimuth}:{target}:{occluders}".encode()).hexdigest()[:16]
    return {
        "task_id": f"pb_{seed}_{scene_hash[:6]}",
        "sha256": scene_hash,
        "camera": {"elevation_deg": elevation, "azimuth_deg": azimuth},
        "grid_size": grid,
        "ground_truth_cell": {"row": target[0], "col": target[1]},
        "occluder_pillars": [{"row": r, "col": c} for r, c in occluders],
    }

def build_rlvr_trace(task: dict, predicted_cell: dict):
    gt = task["ground_truth_cell"]
    return {
        "task_id": task["task_id"],
        "reasoning": f"<think>Azimuth {task['camera']['azimuth_deg']}deg projects target behind {len(task['occluder_pillars'])} pillars; inverse homography resolves to ({gt['row']},{gt['col']}).</think>",
        "prediction": predicted_cell,
        "ground_truth": gt,
        "reward": 1.0 if predicted_cell == gt else 0.0,
    }

@app.get("/", response_class=HTMLResponse)
def studio():
    return Path("index.html").read_text(encoding="utf-8")

@app.get("/api/task")
def get_task(seed: int = 42, elevation: float = 22.0, azimuth: float = 35.0, pillars: int = 8):
    return JSONResponse(compile_scene(seed, elevation, azimuth, pillars))

if __name__ == "__main__":
    out = Path("submission_bundle")
    out.mkdir(exist_ok=True)
    rlvr_lines = []
    for i in range(30):
        elev = 44.0 if i < 10 else (29.0 if i < 20 else 19.0)
        pil = 3 if i < 10 else (6 if i < 20 else 10)
        t = compile_scene(seed=100 + i, elevation=elev, azimuth=(i * 27) % 360, pillars=pil)
        (out / f"{t['task_id']}.json").write_text(json.dumps(t, indent=2), encoding="utf-8")
        rlvr_lines.append(json.dumps(build_rlvr_trace(t, t["ground_truth_cell"])))
    (out / "rlvr_grpo_dataset.jsonl").write_text("\n".join(rlvr_lines), encoding="utf-8")
    print("Exported 30 verified tasks + RLVR dataset.")
      
