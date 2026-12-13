import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STAGES = ("baseline", "p1", "p2", "p3", "p4")
THREADS = ("1", "8", "16", "default")
PIN = "46dc154d6946ee40"

def child():
    sys.path.insert(0, "D:/navette_rebench")
    import rebench_simulate as h
    from navette._smatrix import LmConfig
    layers, names, materials, targets, _ = h.problem()
    spec = h.build_merit_spec(targets)

    def fresh_stack():
        return h.stack_from_layers(layers, h.WL, materials, names=names)[0]

    stack = fresh_stack()
    ctx = h.SmatrixContext(spec, h.WL, angles_deg=h.ANGLES)
    sim = ctx.simulate(stack)
    merit = spec.merit(sim, 1e6)
    digest = hashlib.sha256(spec.residuals(sim).tobytes()).hexdigest()
    call = lambda: ctx.simulate(stack)
    for _ in range(3):
        h.block(call, 120)
    samples = [1e6 * h.block(call, 120) for _ in range(11)]

    lm = LmConfig(max_iterations=2)
    refine = h.SmatrixContext(spec, h.WL, lm=lm, angles_deg=h.ANGLES)
    refine.refine_thicknesses(fresh_stack())
    durations = []
    fingerprints = []
    thickness_hashes = []
    for _ in range(3):
        trial = fresh_stack()
        begin = time.perf_counter()
        mf = refine.refine_thicknesses(trial)
        durations.append(1e6 * (time.perf_counter() - begin))
        fingerprints.append(struct.pack("<d", mf).hex())
        thicknesses = [film["thickness"] for film in trial.films()]
        thickness_hashes.append(hashlib.sha256(struct.pack(f"<{len(thicknesses)}d", *thicknesses)).hexdigest())
    assert len(set(fingerprints)) == len(set(thickness_hashes)) == 1
    print(json.dumps(dict(profile=h.native.build_profile(), merit=merit,
                          merit_fingerprint=struct.pack("<d", merit).hex(),
                          residual_sha256=digest, refine_fingerprint=fingerprints[0],
                          refine_thickness_sha256=thickness_hashes[0],
                          simulate_us=statistics.median(samples), simulate_min_us=min(samples),
                          simulate_blocks_us=samples, refine_us=statistics.median(durations))))

def run(stages):
    output = ROOT / ("item5_trials.jsonl" if tuple(stages) == STAGES else "item5_trial_preview.jsonl")
    anchors = {}
    with output.open("w", encoding="utf-8") as log:
        for i in range(6):
            order = stages[i % len(stages):] + stages[:i % len(stages)]
            if i % 2:
                order = order[::-1]
            for threads in THREADS[i % len(THREADS):] + THREADS[:i % len(THREADS)]:
                for stage in order:
                    env = os.environ.copy()
                    env["NAVETTE_TREE"] = str(ROOT / stage)
                    env.pop("RAYON_NUM_THREADS", None)
                    env.pop("NAVETTE_LM_THREADS", None)
                    if threads != "default":
                        env["RAYON_NUM_THREADS"] = threads
                    p = subprocess.run([sys.executable, __file__, "--child"], env=env,
                                       check=True, capture_output=True, text=True)
                    data = json.loads(p.stdout)
                    data.update(stage=stage, threads=threads, round=i+1, exit=p.returncode)
                    print(json.dumps(data), file=log, flush=True)
                    assert data["profile"] == "release" and data["merit_fingerprint"] == PIN, data
                    for key in ("residual_sha256", "refine_fingerprint", "refine_thickness_sha256"):
                        assert data[key] == anchors.setdefault(key, data[key]), (key, data)
            print(f"round {i+1}: {len(THREADS)*len(stages)} processes, all fingerprints matched", flush=True)
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    print("threads stage       simulate median us [min,max]  refine median us  merit fingerprint")
    for threads in THREADS:
        for stage in stages:
            data = [x for x in records if (x["threads"], x["stage"]) == (threads, stage)]
            samples = [x["simulate_us"] for x in data]
            refine = [x["refine_us"] for x in data]
            print(f"{threads:7} {stage:8} {statistics.median(samples):8.3f} [{min(samples):.3f},{max(samples):.3f}]"
                  f" {statistics.median(refine):10.3f} {data[0]['merit_fingerprint']}")
    print(f"{len(records)} runs recorded in {output.as_posix()}")

if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        child()
    else:
        run(tuple(sys.argv[1:]) or STAGES)
