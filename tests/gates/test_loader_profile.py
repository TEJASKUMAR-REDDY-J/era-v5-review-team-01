"""Gate for tests/bench/profile_loader.py on a tiny CPU workload (a few seconds): the profile runs end to end in fresh processes, and
 (a) every resumed batch (with the share snapshot, without it, with check_repeats after the load, with prefetch) equals the uninterrupted batch;
 (b) a cold seek to the same position (fresh process, no checkpoint) gives the same batch;
 (c) the sequential stage reports the batch shape [B, T + extra] for tokens, doc_ids and mask, and [B] for prev_slot."""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B, T, EX, N = 16, 64, 4, 300


def run():
    cmd = [sys.executable, os.path.join(ROOT, "tests", "bench", "profile_loader.py"), f"--B={B}", f"--T={T}", f"--extra={EX}", "--per=2",
           "--shard_tokens=20000", "--seq=5", "--world=2", f"--seek=0,{N}", f"--resume_at={N}"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
    if p.returncode not in (0, 1):
        return {"error": p.stderr[-2000:]}, False
    r = json.loads(p.stdout[:p.stdout.rindex("PROFILE_LOADER_DONE")])
    res = {"resume_modes": [x["mode"] for x in r["resume"]], "a_resume_equal": r["resume_all_hashes_equal_uninterrupted"],
           "b_cold_seek_equal": r.get("resume_hash_equals_cold_seek"), "c_shape": r["sequential"]["batch"]}
    sh = res["c_shape"]
    ok = (len(res["resume_modes"]) == 4 and res["a_resume_equal"] is True and res["b_cold_seek_equal"] is True
          and sh["tokens"][0] == sh["doc_ids"][0] == sh["mask"][0] == [B, T + EX] and sh["prev_slot"][0] == [B] and p.returncode == 0)
    return res, ok


def test_gate():
    res, ok = run()
    assert ok, res


if __name__ == "__main__":
    res, ok = run()
    print(json.dumps(res, indent=1))
    print("LOADER_PROFILE_GATES_PASS" if ok else "LOADER_PROFILE_GATES_FAIL")
    sys.exit(0 if ok else 1)
