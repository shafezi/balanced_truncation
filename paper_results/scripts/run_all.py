"""Master script: run all experiments, compile tables, copy movies."""
import os, sys, subprocess, shutil, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

SCRIPTS = [
    'run_main_regime.py',
    'run_subset_enum.py',
    'run_projection.py',
    'run_small_r.py',
    'run_saturated.py',
    'run_fdm1.py',
    'run_rank_gap.py',
    'make_tables.py',
]

t0 = time.time()
for script in SCRIPTS:
    print("\n" + "#" * 80)
    print(f"# Running {script}")
    print("#" * 80)
    t_s = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, script)],
                         cwd=ROOT, capture_output=False)
    if r.returncode != 0:
        print(f"\nWARNING: {script} failed with code {r.returncode}")
    print(f"  [{time.time() - t_s:.1f}s]")

# Copy movies
print("\n" + "#" * 80)
print("# Copying movies")
print("#" * 80)
for src_name, dst_name in [
    ('notebooks/movie_1d_convdiff_output.gif', 'paper_results/movies/movie_1d_output.gif'),
    ('notebooks/movie_2d_convdiff.gif', 'paper_results/movies/movie_2d_field.gif'),
]:
    src = os.path.join(ROOT, src_name)
    dst = os.path.join(ROOT, dst_name)
    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"  copied {src_name} -> {dst_name}")
    else:
        print(f"  MISSING: {src_name}")

print(f"\n\n===== TOTAL TIME: {time.time() - t0:.1f}s =====")
