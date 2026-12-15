"""One Linux process-tree snapshot. Run as the service user or root."""
import argparse
from pathlib import Path
import subprocess


def kib(path):
    values = {}
    for line in path.read_text().splitlines():
        if line.endswith(" kB"):
            name, value = line.split(":", 1)
            values[name] = int(value.split()[0])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int, help="host PID of the vLLM server")
    pid = parser.parse_args().pid
    proc = Path("/proc")
    if pid <= 0 or not (proc / str(pid)).is_dir():
        parser.error("invalid server PID")
    children = {}
    for path in proc.glob("[0-9]*/stat"):
        try:
            parent = int(path.read_text().rsplit(")", 1)[1].split()[1])
            children.setdefault(parent, []).append(int(path.parent.name))
        except (OSError, ValueError, IndexError):
            continue
    pending = [pid]
    seen = set()
    pss = swap = 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        pending.extend(children.get(current, []))
        try:
            mem = kib(proc / str(current) / "smaps_rollup")
            pss += mem["Pss"]
            swap += mem.get("SwapPss", 0)
        except (OSError, KeyError):
            print(f"PID {current} unavailable, partial totals")
    system = kib(proc / "meminfo")
    print(f"tree processes={len(seen)} PSS={pss/1024:.1f} MiB SwapPss={swap/1024:.1f} MiB")
    print(f"host MemAvailable={system['MemAvailable']/1024:.1f} MiB")
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        print("GPU accounting unavailable")
        return
    for row in rows.splitlines():
        process, _, memory = row.partition(",")
        if process.strip().isdigit() and int(process) in seen:
            print(f"GPU PID {process.strip()} memory={memory.strip()} MiB")


if __name__ == "__main__":
    main()
