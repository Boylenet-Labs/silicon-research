# Diagnosing a `0.002 Gbps` MPTCP Livelock on Ubuntu `7.0.0-48` and Designing `usbc_blest_v2` for Asymmetric USB-C + Ethernet Interconnects

> **Pinned Receipts:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) · [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md) · [`receipts/`](./receipts/)

---

## 1. Leading With a Preserved Failure: The `0.002 Gbps` `CLOSE-WAIT` Stall

Pairing an in-kernel point-to-point USB-C `xhci_dbc` link (`MTU 16384`, asymmetric `~3.4 Gbps` target-to-host vs `~2.2 Gbps` host-to-target, `0.052 ms` min RTT) with onboard Ethernet (`1000Mb/s` full duplex, `MTU 9000`, `0.110 ms` min RTT) under Multipath TCP (RFC 8684) exposes severe edge cases when bursty active-active transmission collides with asymmetric RTTs, large MTUs, and kernel receive-buffer limits.

During our initial physical active-active (`nobackup`) evaluation (`receipts/physical_usbc_blest_active_active.json`, immutable SHA-256 `852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388`), our prototype BLEST-inspired scheduler (`usbc_blest` v1) sustained `3.426 Gbps` in the fast `node-a -> node-b` direction (`0.4 MiB` Ethernet TX), but **collapsed completely in the reverse `node-b -> node-a` direction to `0.002 Gbps` (`1.5 Mbps`)** over `15.019 s` before terminating in `CLOSE-WAIT` (`tx_usbc_mib = 0.5 MiB`, `tx_eth_mib = 0.4 MiB`, `bulk_mib = 2.8 MiB` preserved verbatim). Rather than discarding that failure, we froze the receipt as an immutable negative control and bisected the stall across both the distribution MPTCP core and our scheduler.

---

## 2. Separating Core Kernel Livelock From Scheduler & ABI Defects

Controlled ablation isolated **two independent root-cause layers** — one core Linux bug sufficient on its own to cause the `0.002 Gbps` stall, and seven scheduler/ABI defects governing active-active aggregation, forward progress, and cross-build safety:

### 2.1 Root Cause A: Ubuntu `7.0.0-48` Core `__mptcp_add_backlog()` Livelock
Under default sysctls (`tcp_rmem[1] = 131072` with `wmem_default = rmem_default = 16 MiB`), initiating a full-rate burst at `t = 0` before `MP_JOIN` and `MP_PRIO` converged saturated receive buffers on the secondary path and triggered a core livelock on our Ubuntu `7.0.0-48`-based kernel (`7.0.0-48-boylenet-dbcnet-v6`):

1. **`__mptcp_add_backlog()` lacked a memory cap**, continuously appending retransmitted segments until `Recv-Q` ballooned from `11.6 MB` to `909 MB`.
2. **`mptcp_can_spool_backlog()` refused to drain the backlog** whenever `sk_rmem_alloc_get(sk) > sk->sk_rcvbuf`, permanently freezing userspace delivery at `bytes_received = 44,620`.

Crucially, this livelock reproduced on the **in-kernel `default` scheduler** under both `bbr` (`0.006 Gbps`) and `cubic` (`0.004 Gbps`), as well as `usbc_blest` (`0.004 Gbps`), confirming the stall was a core MPTCP defect rather than a scheduler-exclusive bug. *(No separate unpatched stock-kernel receipt is bundled; source inspection confirmed both functions in the tested kernel are unmodified Ubuntu `7.0.0-48` core code.)* Mitigating receive-buffer pressure via **`SO_RCVBUF = 4 MiB`** (`3.371 Gbps`) or a `50 ms` initial settle delay (`3.292 Gbps`) eliminated the livelock immediately. Verification against upstream `multipath-tcp/mptcp_net-next` commit **`a7ba9265ff`** confirmed that upstream already closed both halves of the defect: `net/mptcp/protocol.c:773-780` caps `backlog_len` with `MPTCP_MIB_BACKLOGDROP`, and `2445-2455` removes the `sk_rmem_alloc_get > sk_rcvbuf` gate from `mptcp_can_spool_backlog()`.

### 2.2 Root Cause B: Six `usbc_blest` Scheduler Defects & BTF ABI Drift
Auditing `scheduler/mptcp_usbc_blest.c` and standalone module builds independently uncovered seven defects fixed in `usbc_blest_v2`:

1. **Bounded Forward-Progress Fallback Chain:** Returning `-EINVAL` when a USB-C leg existed but was buffer-full while Ethernet was writable violated liveness. `v2` enforces a strict four-tier fallback (`t1_ready_fast -> t2_spill -> any_ready_fallback -> bkup_best`), guaranteeing forward progress whenever any active subflow has `sk_stream_memory_free()`.
2. **Zero-Window Probe Preservation:** Excluding `snd_wnd == 0` subflows globally risks deadlocking recovery if a window-update ACK is lost; `v2` excludes `snd_wnd == 0` legs *only* from acting as the blocking BLEST `fast_ref`.
3. **BBR Startup Pacing Spike Rejection:** BBR startup probes inject `18–50 Gbps` `sk_pacing_rate` spikes on `1 Gbps` legs, corrupting BLEST head-of-line estimates. `v2` derives effective rate from exact measured `tp->rate_delivered * mss / tp->rate_interval_us`, falling back to an overflow-safe `avg_pacing_rate` EWMA and a capped rate prior.
4. **Short-RPC Unmeasured RTT Prior:** Freshly joined subflows with `srtt_us == 0` no longer beat measured paths; `v2` assigns a `500 µs` one-way prior and ranks short RPCs (`< 64 KiB`) by queue-aware `est_us = one_way_us + drain_us`.
5. **Burst Commit & Wrap-Safe Window Guard:** `usbc_blest_commit_pick()` always sets `msk->snd_burst` (up to `65,400 B`, `0` on closed windows) and updates `sf->avg_pacing_rate` EWMA, paired with wrap-safe 64-bit `after64()` DSN window checks.
6. **Stale Recovery, Idle-First `get_retrans()`, & 4 Runtime Objective Modes:** `v2` mirrors `mptcp_subflow_active()` stale recovery (`stale_rcv_tstamp != tp->rcv_tstamp`), honors `sf->request_bkup`, prioritizes idle non-backup legs in `get_retrans()`, and replaces hardcoded USB-C dominance with four `0644` runtime modes: `0 = agg` (maximum capacity-proportional aggregation), `1 = usbc_pref` (default, USB-C isolation with capped Ethernet spillover), `2 = low_lat` (`RTT/2 + 2× drain_us`, strict `λ = 1.0×` BLEST), and `3 = adaptive` (link-agnostic minimum `RTT/2 + drain_us`).
7. **Compile-Time BTF ABI Enforcement:** `gen_btf_abi.py` dumps target `vmlinux` BTF via `bpftool` to pin target kernel offsets (`backup=101.3`, `tcp_sock=224`) under fail-closed `BUILD_BUG_ON()` assertions, alongside fixing the `__mptcp_subflow_active()` initial `MP_CAPABLE` stub.

---

## 3. Experimental Validation: Physical `24/24` Recovery vs. Synthetic `netns`

**Honest Hardware Correction:** Direct `ethtool` inspection on both physical nodes proved the secondary Ethernet NIC negotiated **`1000Mb/s`, `Full` duplex, `MTU 9000`** (`eth0`), correcting earlier immutable v1 receipt headers that mislabeled it `2.5GbE` / `MTU 1500`. Accordingly, physical 2-node results (`receipts/physical_usbc_blest_v2_fixed.json`) test `USB-C (3.4/2.2G) + Eth (1G)`, while inverted asymmetry (`2.5G Eth > 2.2G USB-C`) and 3-path topologies are strictly isolated to synthetic Linux `netns` + `sch_tbf` + `sch_netem` receipts (`receipts/netns_asym_v2_receipt.json`, `receipts/netns_inverted_and_4modes_receipt.json`).

### 3.1 Physical 2-Node Matrix (`24/24` Zero-Stall Recovery at `SO_RCVBUF = 4 MiB`)
Across all `24` physical runs (`6` configs × `2` directions × `nobackup`/`backup`, `5.0 s` bulk + `100 × 4 KiB` RPCs):

- **Stall Elimination Attribution:** Setting `SO_RCVBUF = 4 MiB` alone allowed even unfixed `usbc_blest_v1` to complete `4/4` runs stall-free (`3.416 Gbps` `a->b`, `2.217 Gbps` `b->a` in `nobackup`, `0.18–0.19 MiB` Eth TX), cleanly separating the core livelock mitigation from scheduler improvements.
- **Active-Active Aggregation (`v2_agg`):** Reached **`4.322 Gbps`** (`a->b`: `2,048.92 MiB` USB-C + `537.03 MiB` Eth, **`+26.5%`** over `v1`, `0` MPTCP retransmits, `1.98%` sender CPU, RPC p50/p99 `0.253 / 0.500 ms`) and **`3.120 Gbps`** (`b->a`: `1,322.23 MiB` USB-C + `546.01 MiB` Eth, **`+40.7%`** over `v1`, `0` MPTCP retransmits, `0.96%` CPU), **matching** in-kernel `default` (`4.314` / `3.100 Gbps`; `+0.2%` / `+0.6%` at `n = 1`).
- **Policy Isolation (`v2_usbc_pref`):** Achieved `3.437 / 2.216 Gbps` while holding Ethernet TX to **`0.40–0.65 MiB`** (`826×–1,334×` less Ethernet traffic than `default`, `0` client MPTCP/TCP retransmits).

### 3.2 Synthetic `netns` Emulation (`sch_tbf` + `sch_netem`)
- **Inverted Asymmetry (`inverted_asym_joined`, `2.5G Eth > 2.2G USB-C`, `MPTcpExtMPJoinAckRx = 3`):** `usbc_blest_v1` starved the faster `2.5G` Ethernet leg (`2.187 Gbps`, `0.10 MiB` Eth TX). `v2_agg` (`4.538 Gbps`), `v2_low_lat` (`4.539 Gbps`), and `v2_adaptive` (`4.537 Gbps`) eliminated starvation completely, matching `default` (`4.538 Gbps`, `~1,124.5 MiB` Eth TX, `0` retransmits).
- **3-Path Aggregation (`mixed_3path_sym_delay`, `3.4G + 1.0G + 3.4G`, `MPTcpExtMPJoinAckRx = 4`):** `v2_adaptive` achieved **`7.700 Gbps`** and `v2_agg` **`7.695 Gbps`** (`0` retransmits) vs `default` `7.671 Gbps` and `v1` `6.293 Gbps`.
- **Official `netns_asym_bench.py` (`asym`):** Eliminated `v1`'s `28,345,064 B` Ethernet spillover (`55` retransmits), delivering `3,184.74 Mbps` with **`0 B` Ethernet TX** and `2` retransmits in `v2` (`mode=1`).

---

## 4. Disclosed Loss Cases & Upstreaming Path

Honest engineering requires highlighting four residual limitations:
1. **`v2_adaptive` Backup Spillover:** In physical `backup` `node-b -> node-a`, `v2_adaptive` spilled **`91.38 MiB`** onto Ethernet during initial `MP_PRIO` settle (`2.366 Gbps`), whereas all other `11` backup runs remained `<= 0.57 MiB`.
2. **`v2_low_lat` Reverse Retransmits:** In physical `nobackup` `node-b -> node-a`, `v2_low_lat` saw `4` client `MPTcpExtMPTCPRetrans` and `2` server `TcpRetransSegs` (`3.066 Gbps` vs `v2_agg` `3.120 Gbps`).
3. **Short-Duration (`5.0 s`, `n = 1`) Physical Runs:** Multi-hour MPTCP soak stability and multi-trial CIs remain future work.
4. **Kernel Upstreaming Strategy (`mptcp_net-next`):** Because stock kernels do not export the five `mptcp_*` scheduler hooks in patch `0003`, the preferred upstream path is porting `usbc_blest_v2` to **BPF `struct_ops` (`SEC("struct_ops/mptcp_sched_ops")`)** against `mptcp_net-next` `a7ba9265ff+` rather than proposing out-of-tree `EXPORT_SYMBOL_GPL` churn.
