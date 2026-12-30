"""Process-tree termination helper for run_final_alpha.py."""
import os,subprocess,signal
def terminate_tree(p):
    if p.poll() is not None:return
    if os.name=='nt':subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    else:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:p.kill();p.wait()

