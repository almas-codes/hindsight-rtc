"""Real-network trace collector: call-like UDP packets, 50 per second.

The client sends one small packet every 20 ms (like an Opus audio stream) to a
server, which stamps its receive time and echoes it straight back. Each echo
also repeats the server's receive times for the previous 4 packets, so a lost
echo does not hide whether the outgoing packet arrived. That separates upload
loss/delay from download loss/delay with a single server.

Clocks are not synchronised: one-way delays are only known up to a constant,
which is all a jitter buffer needs. trace_io.load_trace removes clock drift.

Server (on a cloud VM; open the UDP port in its firewall):
    py udp_probe.py server --port 9000 --key SECRET
Client (on the laptop/phone-tethered PC):
    py udp_probe.py client --server HOST --port 9000 --key SECRET --label home-wifi
    add --bind <local IP> to force a specific interface (e.g. Wi-Fi vs USB tether)
Self-test on this machine:
    py udp_probe.py selftest

The server only answers packets carrying the shared key and rate-limits each
sender, so it cannot be used as an open reflector. Standard library only.
"""
import argparse
import csv
import datetime
import hashlib
import os
import socket
import struct
import sys
import threading
import time
from collections import deque

MAGIC = b"NRP1"
REQ = struct.Struct("!4s8sIq")          # magic, key tag, seq, client_tx_ns
HIST = struct.Struct("!Iq")             # seq, server_rx_ns
REPLY = struct.Struct("!4s8sIqq")       # ... + server_rx_ns, followed by 4 HIST
N_HIST = 4
MAX_PPS = 300
now = time.perf_counter_ns
sys.setswitchinterval(0.0002)  # let the receive thread stamp packets promptly


def key_tag(key):
    return hashlib.sha256(key.encode()).digest()[:8]


def serve(host, port, key, stop=None, log_path=None):
    tag = key_tag(key)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    sock.settimeout(0.5)
    hist, bucket = {}, {}
    log = open(log_path, "a", newline="") if log_path else None
    print(f"server listening on {host}:{port}", flush=True)
    while stop is None or not stop.is_set():
        try:
            data, addr = sock.recvfrom(2048)
        except socket.timeout:
            continue
        t = now()
        if len(data) < REQ.size:
            continue
        magic, ktag, seq, ctx = REQ.unpack_from(data)
        if magic != MAGIC or ktag != tag:
            continue
        tokens, last = bucket.get(addr, (MAX_PPS, t))
        tokens = min(MAX_PPS, tokens + (t - last) / 1e9 * MAX_PPS)
        if tokens < 1:
            bucket[addr] = (tokens, t)
            continue
        bucket[addr] = (tokens - 1, t)
        h = hist.setdefault(addr, deque([(0, -1)] * N_HIST, maxlen=N_HIST))
        reply = REPLY.pack(MAGIC, tag, seq, ctx, t) + b"".join(HIST.pack(s, r) for s, r in h)
        sock.sendto(reply.ljust(len(data), b"\0"), addr)
        h.append((seq, t))
        if log:
            log.write(f"{addr[0]},{seq},{t}\n")
    sock.close()


def probe(server, port, key, seconds, rate, size, bind_ip, label, out_path):
    tag = key_tag(key)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((bind_ip or "0.0.0.0", 0))
    sock.settimeout(0.2)
    n = int(seconds * rate)
    interval = int(1e9 / rate)
    tx, srx, crx = [None] * n, [None] * n, [None] * n
    done = threading.Event()

    def receiver():
        while not done.is_set():
            try:
                data, _ = sock.recvfrom(2048)
            except (socket.timeout, ConnectionResetError):
                continue
            t = now()
            if len(data) < REPLY.size + N_HIST * HIST.size:
                continue
            magic, ktag, seq, _, s = REPLY.unpack_from(data)
            if magic != MAGIC or ktag != tag or seq >= n:
                continue
            crx[seq], srx[seq] = t, s
            for k in range(N_HIST):
                hs, hr = HIST.unpack_from(data, REPLY.size + k * HIST.size)
                if hr >= 0 and hs < n and srx[hs] is None:
                    srx[hs] = hr

    th = threading.Thread(target=receiver, daemon=True)
    th.start()
    pad = max(size, REQ.size)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"probing {server}:{port} for {seconds}s at {rate} pps ({label})", flush=True)
    t0, t0_wall = now(), time.time_ns()
    for i in range(n):
        target = t0 + i * interval
        wait = target - now()
        if wait > 0:
            time.sleep(wait / 1e9)  # actual send time is recorded, so pacing error is visible, not hidden
        tx[i] = now()
        try:
            sock.sendto(REQ.pack(MAGIC, tag, i, tx[i]).ljust(pad, b"\0"), (server, port))
        except OSError:
            pass  # interface down: counts as loss
    time.sleep(2.0)
    done.set()
    th.join()

    s0 = min((s for s in srx if s is not None), default=0)
    with open(out_path, "w", newline="") as f:
        f.write(f"# label={label} server={server}:{port} rate={rate} size={pad} bind={bind_ip} started={started} t0_wall_ns={t0_wall}\n")
        w = csv.writer(f)
        w.writerow(["seq", "client_tx_ms", "server_rx_ms", "client_rx_ms"])
        for i in range(n):
            w.writerow([i, f"{(tx[i] - t0) / 1e6:.3f}",
                        "" if srx[i] is None else f"{(srx[i] - s0) / 1e6:.3f}",
                        "" if crx[i] is None else f"{(crx[i] - t0) / 1e6:.3f}"])
    up = sum(s is not None for s in srx)
    both = sum(c is not None for c in crx)
    rtts = sorted((crx[i] - tx[i]) / 1e6 for i in range(n) if crx[i] is not None)
    pct = lambda q: rtts[min(len(rtts) - 1, int(q * len(rtts)))] if rtts else float("nan")
    print(f"sent {n}  upload loss {100 * (1 - up / n):.2f}%  round-trip loss {100 * (1 - both / n):.2f}%  "
          f"RTT p50 {pct(0.5):.1f} p95 {pct(0.95):.1f} p99 {pct(0.99):.1f} ms  -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=9000)
    s.add_argument("--key", required=True)
    s.add_argument("--log", default=None, help="optional CSV of every packet received")
    c = sub.add_parser("client")
    c.add_argument("--server", required=True)
    c.add_argument("--port", type=int, default=9000)
    c.add_argument("--key", required=True)
    c.add_argument("--seconds", type=float, default=180)
    c.add_argument("--rate", type=float, default=50)
    c.add_argument("--size", type=int, default=160, help="UDP payload bytes (Opus ~64 kb/s = 160)")
    c.add_argument("--bind", default=None, help="local IP of the interface to use")
    c.add_argument("--label", default="trace")
    c.add_argument("--out", default=None)
    t = sub.add_parser("selftest")
    t.add_argument("--seconds", type=float, default=10)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "traces"), exist_ok=True)
    if a.cmd == "server":
        serve(a.host, a.port, a.key, log_path=a.log)
    elif a.cmd == "client":
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out = a.out or os.path.join(here, "traces", f"{a.label}_{stamp}.csv")
        probe(a.server, a.port, a.key, a.seconds, a.rate, a.size, a.bind, a.label, out)
    else:
        stop = threading.Event()
        threading.Thread(target=serve, args=("127.0.0.1", 9099, "selftest", stop), daemon=True).start()
        time.sleep(0.3)
        probe("127.0.0.1", 9099, "selftest", a.seconds, 50, 160, None, "selftest",
              os.path.join(here, "traces", "selftest.csv"))
        stop.set()


if __name__ == "__main__":
    main()
