#!/usr/bin/env python
"""Remote helper: r.py run '<cmd>' [timeout] | r.py put <local> <remote> | r.py sync <relpath> [<relpath> ...]
relpath is relative to llama.cpp/ggml (e.g. src/ggml-cuda/mma.cuh) or llama.cpp/tests."""
import sys, os
sys.path.insert(0, r"D:\WorkSpace\session-2026-12-17-mars-skills")
import ssh_exec

LOCAL_GGML = r"D:\WorkSpace\session-2026-12-18-llamacpp-mars\llama.cpp\ggml"
REMOTE_GGML = "/home/test/llama/ggml"

def main():
    a = sys.argv[1:]
    c = ssh_exec.connect()
    try:
        if a[0] == "run":
            cmd = a[1]
            to = int(a[2]) if len(a) > 2 else 300
            stdin, stdout, stderr = c.exec_command(cmd, timeout=to, get_pty=False)
            out = stdout.read().decode("utf-8", "replace")
            err = stderr.read().decode("utf-8", "replace")
            rc = stdout.channel.recv_exit_status()
            sys.stdout.write(out)
            if err.strip():
                sys.stdout.write("\n[stderr]\n" + err)
            print(f"\n[exit={rc}]")
            return rc
        if a[0] == "put":
            sftp = c.open_sftp(); sftp.put(a[1], a[2]); sftp.close(); print("put ok"); return 0
        if a[0] == "get":
            sftp = c.open_sftp(); sftp.get(a[1], a[2]); sftp.close(); print("get ok"); return 0
        if a[0] == "sync":
            sftp = c.open_sftp()
            for rel in a[1:]:
                if os.path.isabs(rel):
                    local = rel
                else:
                    local = os.path.join(LOCAL_GGML, rel)
                    if not os.path.exists(local):
                        local = os.path.join(os.path.dirname(LOCAL_GGML), rel)
                if rel.startswith("tests/") or rel.startswith("include/"):
                    remote = "/home/test/llama/ggml/" + rel
                else:
                    remote = REMOTE_GGML + "/" + rel
                if not os.path.exists(local):
                    print("MISSING local", local); return 1
                sftp.put(local, remote)
                print("synced", rel)
            sftp.close(); return 0
    finally:
        c.close()

if __name__ == "__main__":
    sys.exit(main())
