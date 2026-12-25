# Bundle 03 — Reproducibility Guide: Ubuntu `7.0.0-48` Core MPTCP `__mptcp_add_backlog()` Livelock & `usbc_blest_v2`

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Companion Paper Section:** [`DRAFT_PAPER_SECTION.md`](./DRAFT_PAPER_SECTION.md)  
> **Strict Separation Law:** Physical 2-node hardware receipts (`receipts/physical_*.json`) are **strictly separated** from synthetic Linux `netns` + `sch_tbf` + `sch_netem` emulation receipts (`receipts/netns_*.json`).

---

## 1. Bundled Raw Receipts (Verbatim & Offline-Verifiable)

All five JSON receipts are bundled verbatim under [`receipts/`](./receipts/) with zero redactions required (all testbed endpoint addresses already use RFC 5737 `TEST-NET-1`/`TEST-NET-2` ranges):

| Bundled File | Bytes | Verified SHA-256 | Environment & Role |
|---|---:|---|---|
| `receipts/physical_usbc_blest_v2_fixed.json` | `31,010` | `d0a735314fd5f8b78afc5eae5a74e9c7553b321ed36de249fc0f2cddacd47c19` | **PHYSICAL:** `24/24` zero-stall recovery matrix (`default`, `v1`, 4 `v2` modes × 2 dirs × `nobackup`/`backup`, `SO_RCVBUF=4 MiB`) |
| `receipts/physical_usbc_blest_active_active.json` | `2,965` | `852c52839d1f616f8c6cd1414202ab1f18abb305e093a71621229e2314c4a388` | **PHYSICAL (Immutable Negative Control):** v1 `0.002 Gbps` `CLOSE-WAIT` reverse stall (`15.019 s`) |
| `receipts/physical_usbc_blest_backup.json` | `2,482` | `2c3f9771ed4cdd6dbfe36b86e8efbbec053ae9b488a3d419ef284f0af4c747b5` | **PHYSICAL (Historical v1 Backup):** `default` (`3.418`/`2.219 Gbps`) vs `v1` (`3.382`/`2.217 Gbps`) |
| `receipts/netns_asym_v2_receipt.json` | `4,817` | `38d80def574f430ff99c20aed489467320a508f5bb7219e7c81476f75cd011bd` | **SYNTHETIC `netns`:** Official `netns_asym_bench.py --execute` (`asym`, `flap`, `mixed-eth-usbc`) |
| `receipts/netns_inverted_and_4modes_receipt.json` | `62,932` | `941d4f963ac206a10604d42b4e3d6c20f695b560e820dc149602f5f6cf9427b0` | **SYNTHETIC `netns`:** `18` `MP_JOIN`-verified runs (`inverted_asym_joined`, `asym_rev_joined`, `mixed_3path_sym_delay`) + `36` preserved extended runs |

---

## 2. Hardware Reality & `eth1G` vs. `2.5GbE` Label Discrepancy Disclosure

> [!IMPORTANT]
> **Immutable v1 Receipt Header Discrepancy (`ethtool` Correction):**  
> Direct `ethtool` inspection on both lab nodes (`node-a`, `node-b`) proved the physical secondary Ethernet link negotiated **`Speed: 1000Mb/s`, `Duplex: Full`, `MTU 9000`** (`eth0`) — **NOT** `2.5GbE` / `MTU 1500` as originally recorded inside the frozen v1 receipts (`receipts/physical_usbc_blest_active_active.json` and `receipts/physical_usbc_blest_backup.json`). Those two v1 receipts are preserved byte-for-byte without mutation, and the correction is recorded verbatim in `receipts/physical_usbc_blest_v2_fixed.json` (`hardware.hardware_correction_note`). True inverted asymmetry (`2.5G Eth > 2.2G USB-C`) was evaluated **strictly in isolated synthetic `netns`** (`receipts/netns_inverted_and_4modes_receipt.json`), NOT on physical 2.5GbE hardware.

- **Kernel:** `7.0.0-48-boylenet-dbcnet-v6` (Ubuntu `7.0.0-48` base + patch `0003-mptcp-export-sched-ops-and-add-usbc-blest` exporting 5 `EXPORT_SYMBOL_GPL` hooks: `mptcp_subflow_active`, `mptcp_sched_find`, `mptcp_register_scheduler`, `mptcp_unregister_scheduler`, `mptcp_subflow_set_scheduled`). Stock Ubuntu/upstream kernels compile `net/mptcp/` built-in without these exports; upstreaming prefers a **BPF `struct_ops`** port. *(Note: All bundled receipts were recorded on this custom kernel build; no separate unpatched stock-kernel receipt is bundled, though source inspection confirmed `__mptcp_add_backlog()` and `mptcp_can_spool_backlog()` are unmodified Ubuntu `7.0.0-48` core code.)*
- **Primary Physical Link:** USB-C `xhci_dbc` point-to-point (`MTU 16384`, `~3.4 Gbps` `node-a -> node-b` T→H / `~2.2 Gbps` `node-b -> node-a` H→T, ping min `0.052 ms`).
- **Secondary Physical Link:** `1000Mb/s` Full-duplex Ethernet (`MTU 9000`, ping min `0.110 ms`).

---

## 3. Preserved Negative Control (`0.002 Gbps` Stall) & Root-Cause Attribution

### 3.1 Preserved Immutable Negative Control (`receipts/physical_usbc_blest_active_active.json`)
In active-active (`nobackup`) mode on the slower USB-C direction (`node-b -> node-a`), `usbc_blest` v1 stalled catastrophically:
- **Goodput:** **`0.002 Gbps`** (`1.5 Mbps`), **`wall_s = 15.019 s`**, **`CLOSE-WAIT`** (`subflows:1 add_addr_signal:2 add_addr_accepted:1`).
- **Counters preserved verbatim:** `tx_usbc_mib = 0.5 MiB`, `tx_eth_mib = 0.4 MiB`, `bulk_mib = 2.8 MiB` *(note: `bulk_mib` exceeds `tx_usbc_mib + tx_eth_mib = 0.9 MiB` inside the frozen v1 receipt and is preserved unaltered)*.

### 3.2 Root Cause Separation (Why `SO_RCVBUF = 4 MiB` Fixed the Stall While `v2` Unlocked Aggregation)
1. **Root Cause A — Ubuntu `7.0.0-48` Core MPTCP `backlog_list` Livelock (Sufficient Alone):** Under `tcp_rmem[1] = 131072` and `wmem_default = rmem_default = 16 MiB`, bursting at `t = 0` triggered uncapped `__mptcp_add_backlog()` growth (`Recv-Q` ballooned `11.6 MB -> 909 MB`) while `mptcp_can_spool_backlog()` refused to drain whenever `sk_rmem_alloc_get(sk) > sk->sk_rcvbuf`, permanently freezing `bytes_received = 44,620`. This reproduced on the **in-kernel `default` scheduler too** (`0.006 Gbps` `bbr`, `0.004 Gbps` `cubic`) as well as `usbc_blest` (`0.004 Gbps`), and vanished immediately with **`SO_RCVBUF = 4 MiB`** (`3.371 Gbps`) or a `50 ms` settle delay (`3.292 Gbps`). **Upstream status:** Fixed in `multipath-tcp/mptcp_net-next` commit `a7ba9265ff` (`net/mptcp/protocol.c:773-780` caps `backlog_len` via `MPTCP_MIB_BACKLOGDROP`; `2445-2455` removes the `sk_rmem_alloc_get > sk_rcvbuf` spool gate).
2. **Root Cause B — Six Scheduler Defects + Standalone BTF ABI Fix (`root_causes.scheduler_defects_fixed[1..7]`):**
   1. Bounded forward-progress fallback chain (`t1_ready_fast -> t2_spill -> any_ready_fallback -> bkup_best`; zero `-EINVAL` while any active leg has `sk_stream_memory_free`).
   2. Exclude `snd_wnd == 0` legs only from blocking BLEST `fast_ref` (preserve zero-window probes).
   3. Replace raw BBR startup `sk_pacing_rate` spikes (`18–50 Gbps`) with measured `tp->rate_delivered * mss / tp->rate_interval_us -> avg_pacing_rate` EWMA -> capped fallback.
   4. `500 µs` unmeasured `srtt_us == 0` prior and queue-aware `est_us` ranking for short RPCs (`< 64 KiB`).
   5. Always update `msk->snd_burst` (up to `65,400 B`) and overflow-safe `sf->avg_pacing_rate` EWMA in `usbc_blest_commit_pick()`.
   6. Mirror `mptcp_subflow_active()` stale recovery (`stale_rcv_tstamp != tp->rcv_tstamp`), honor `sf->request_bkup`, idle-first `get_retrans()`, and add **4 runtime objective modes (`mode = 0..3`)**: `0 = agg`, `1 = usbc_pref` (default), `2 = low_lat`, `3 = adaptive`.
   7. Generate target `vmlinux` BTF offsets (`backup=101.3`, `tcp_sock=224`, `BUILD_BUG_ON`-enforced) via `gen_btf_abi.py` and fix `__mptcp_subflow_active()` stub.

---

## 4. Verified Physical (`24/24`) & Synthetic (`netns`) Matrices

### 4.1 Physical `nobackup` Recovery Matrix (`receipts/physical_usbc_blest_v2_fixed.json`, `SO_RCVBUF = 4 MiB`, `5.0 s` bulk + `100 × 4 KiB` RPCs)

| Config | `node-a -> node-b` Bulk (Gbps) | USB-C / Eth TX (MiB) | RPC p50 / p99 (ms) | `node-b -> node-a` Bulk (Gbps) | USB-C / Eth TX (MiB) | RPC p50 / p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `default` | `4.314` | `2047.19 / 533.70` | `0.234 / 0.590` | `3.100` | `1319.82 / 536.81` | `0.254 / 1.451` |
| `usbc_blest_v1` *(unfixed + 4 MiB)* | `3.416` | `2040.94 / 0.18` | `0.253 / 0.526` | `2.217` | `1323.90 / 0.19` | `0.253 / 0.882` |
| **`v2_agg` (`mode=0`)** | **`4.322`** | **`2048.92 / 537.03`** | `0.253 / 0.500` | **`3.120`** | **`1322.23 / 546.01`** | `0.256 / 1.367` |
| `v2_usbc_pref` (`mode=1`) | `3.437` | `2052.28 / 0.40` | `0.253 / 0.559` | `2.216` | `1323.25 / 0.65` | `0.258 / 0.940` |
| `v2_low_lat` (`mode=2`) | `4.312` | `2045.89 / 534.67` | `0.254 / 0.549` | `3.066` | `1313.53 / 522.20` | `0.253 / 1.098` |
| `v2_adaptive` (`mode=3`) | `4.310` | `2045.18 / 534.08` | `0.253 / 0.571` | `3.118` | `1321.93 / 544.88` | `0.254 / 1.206` |

- **Causal Proof:** Unfixed `usbc_blest_v1` completed all `4/4` runs (`2` `nobackup` + `2` `backup`) with **zero stalls** once `SO_RCVBUF = 4 MiB` was applied, proving `SO_RCVBUF = 4 MiB` alone defeated the `7.0.0-48` livelock. The `v2` scheduler unlocked **`+26.5%`** (`4.322` vs `3.416 Gbps`) and **`+40.7%`** (`3.120` vs `2.217 Gbps`) active-active aggregation over `v1` while allowing `v2_usbc_pref` to isolate Ethernet (`0.40–0.65 MiB`, `826×–1,334×` less Eth TX than `default`).
- **Physical `backup` Runs (`12/12` zero-stall):** All 6 configs × 2 directions achieved `3.416–3.437 Gbps` (`a->b`) and `2.216–2.366 Gbps` (`b->a`), with `0` client MPTCP/TCP retransmits.

### 4.2 Synthetic Isolated `netns` Emulation (`receipts/netns_asym_v2_receipt.json` & `receipts/netns_inverted_and_4modes_receipt.json`)
- **Official `netns_asym_bench.py --execute` (`receipts/netns_asym_v2_receipt.json`):** In `asym`, `usbc_blest` v1 spilled `28,345,064 B` (`eth_bytes_sent`, `55` retransmits); `usbc_blest_v2` (`mode=1`) hit `3,184.74 Mbps` with **`0 B` Ethernet TX** and `2` retransmits (matching `default` `3,178.67 Mbps`, `0 B` Eth TX, `1` retransmit).
- **Inverted Asymmetry (`inverted_asym_joined`, `2.5G Eth > 2.2G USB-C`, `MPTcpExtMPJoinAckRx = 3`):** `v1` starved Ethernet (`2.187 Gbps`, `0.10 MiB` Eth TX); `v2_agg` (`4.538 Gbps`), `v2_low_lat` (`4.539 Gbps`), and `v2_adaptive` (`4.537 Gbps`) matched `default` (`4.538 Gbps`, `~1,124.5 MiB` Eth TX, `0` retransmits), while `v2_usbc_pref` intentionally held Eth TX to `0.13 MiB` (`2.189 Gbps`).
- **3-Path Aggregation (`mixed_3path_sym_delay`, `3.4G + 1.0G + 3.4G`, `MPTcpExtMPJoinAckRx = 4`):** `v2_adaptive` **`7.700 Gbps`** / `v2_agg` **`7.695 Gbps`** vs `default` `7.671 Gbps` and `v1` `6.293 Gbps` (`v2_usbc_pref` `6.758 Gbps` with `0.13 MiB` Eth TX).

---

## 5. Explicit Loss Cases, Anomalies & Caveats

1. **`v2_adaptive` Backup Spillover Anomaly:** In physical `backup` mode (`node-b -> node-a`), `v2_adaptive` spilled **`91.38 MiB`** onto Ethernet during initial `MP_PRIO` convergence (`2.366 Gbps`, `11,965` server OFO queue events), whereas all other 11 backup runs stayed `<= 0.57 MiB`.
2. **`v2_low_lat` Reverse Retransmit / Slight Throughput Dip:** In physical `nobackup` `node-b -> node-a`, `v2_low_lat` dropped slightly to `3.066 Gbps` (vs `default` `3.100` / `v2_agg` `3.120`) with `4` client `MPTcpExtMPTCPRetrans` and `2` server `TcpRetransSegs` (highest across v2 `nobackup`).
3. **Short Window & `n = 1` per Cell:** Physical v2 matrix runs `5.0 s` bulk per cell (`n = 1`); no multi-hour MPTCP soak or confidence intervals are bundled yet.
4. **Unswapped `extended_suite_runs` Disclosure:** Early `asym_rev` / `inverted_asym` rows in `receipts/netns_inverted_and_4modes_receipt.json` recorded `MPTcpExtMPJoinAckRx = 0` (secondary subflow never joined) and are retained verbatim as superseded by `joined_mp_join_verified_runs`.
5. **Out-of-Tree ABI Constraint:** Loading `usbc_blest` on stock Ubuntu `7.0.0-48` requires custom patch `0003` (`5× EXPORT_SYMBOL_GPL`) or a future BPF `struct_ops` port. Kernel source and patch files are not bundled in this receipts archive.

---

## 6. Offline Receipt Verification Command

Run from inside `03_usbc_blest_v2_mptcp_livelock/`:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
for r in m["raw_receipts"]:
    p = pathlib.Path(r["bundled_path"])
    assert p.stat().st_size == r["bytes"], f"size mismatch: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], f"sha256 mismatch: {p}"
print(f"OK: {len(m['raw_receipts'])}/{len(m['raw_receipts'])} physical + netns receipts verified byte-for-byte.")
EOF
```
