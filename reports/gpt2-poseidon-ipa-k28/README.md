# GPT-2 + Poseidon + IPA (Halo2, Pallas): why it is missing from Table 1

Report of the Nov 2026 attempt (27–30 Nov 2026, branch `sha256-commit`) to measure the Poseidon commitment baseline on
GPT-2 with IPA. Short version: the circuit needs **k = 28** (154.7M rows), and at k = 28 the prover needs an estimated
**~5.6 TiB** of RAM, more than the largest x2iedn instance (4 TB). The run was stopped by us during the prover's lookup
phase at 1.52 TiB; it did **not** run out of memory, so the total is an extrapolation from measured per-phase numbers.

All memory numbers are in binary units. `free -g` reports GiB; the 4 TB instance has 4015 GiB = 3.92 TiB.

## 1. Circuit size (measured locally)

`src/bin/row_count.rs` runs the real `ModelCircuit` configure + `SimpleFloorPlanner` synthesis against an `Assignment`
that only records the largest row used (no 2^k tables), so it gives the exact row count on a laptop.

| Setting | Max row used | Usable rows | Fits |
|---|---|---|---|
| k = 27, 20 advice cols | 154,682,157 | 134,217,722 | no |
| k = 27, 24 advice cols | 151,360,008 | 134,217,722 | no |
| k = 28, 20 advice cols | 154,682,157 | 268,435,450 | yes |

Why more columns do not help: the Poseidon `Pow5Chip` uses only 4 advice columns (3 state + 1 partial S-box), so the
single sponge over GPT-2's packed weights (81.3M weights, ~5.8M packed field elements) takes ~135M rows whatever the
column count. The model layers themselves need ~20M rows at 20 columns. A layout with several sponges on disjoint
columns would fit k = 26, but changes the Poseidon baseline, so it was not used.

Circuit at k = 28: 20 advice, 12 fixed, 1 instance column, 13 gates, **90 lookup arguments**, 25 permutation columns,
degree 6 (extended domain 2^31), 909.6M advice assignments.

Note: `examples/cifar/gpt2_p.msgpack` has `num_random = 1024`, but GPT-2's FC layers need 2304 random constants
(synthesis panicked in `fully_connected.rs:97`). `NUM_RANDOM=60001` (as in `gpt2.msgpack`) is set by `test.zsh`; the S3
model file is unchanged.

## 2. Measurement setup (`FAKE_SETUP=1`)

A real k = 28 IPA setup costs hours before the prover starts (hashing 2^28 generators to the curve, two keygen
syntheses, ~37 commitment MSMs of size 2^28, and a `MockProver` over the full table). Prover memory and time do not
depend on the values in the parameters or the keys, only on their sizes, so for this measurement:

- `ParamsIPA::new_fake(k)`: g_i = (i+1)·G, g_lagrange = g (distinct points, so MSM cost is unchanged), not cached.
- `keygen_fake`: one synthesis; the proving key is built exactly as `keygen_pk`; the verifying-key commitments are the
  identity.
- No `MockProver`, empty public inputs, no verification (the proof would not verify).
- `create_proof` is unchanged.

Validation against the real setup, Poseidon IPA, local Mac (`logs/local_val_*.txt`):

| Model | Peak RSS real / fake | Prover time real / fake | Proof size |
|---|---|---|---|
| mnist, k = 19 | 6.09 / 6.32 GiB | 51.5 / 53.2 s | 13,664 B both |
| dlrm, k = 21 | 12.6 / 12.1–13.3 GiB | 211.7 / 211.5–217.3 s | 11,232 B both |

(The first real dlrm run, 266 s, was right after generating fresh k = 21 params; a rerun with cached params gave
211.7 s.)

## 3. AWS run (x2iedn.32xlarge, 128 vCPU, 4015 GiB, eu-west-1)

Suite `poseidon-gpt-ipa-4tb-fake_1796039005`, instance `i-08836faa8a032ea39`, 30 Nov 2026 11:43–14:59 UTC, code
`f7b4b46`. Memory sampled every 2 min (`logs/monitor_i-08836faa8a032ea39.txt`; column `used_gb` = system GiB in use,
`tc_rss_kb` = prover RSS). Phases from `logs/stdout_trimmed.txt` and `gdb` stack samples.

| UTC | Prover RSS | Phase |
|---|---|---|
| 11:47 | — | `time_circuit` starts; fake params 32 s |
| 11:50 | 0.06 TiB | configure: non-linearity lookup maps (2^28 entries) |
| 11:52–11:54 | 0.11 → 0.25 TiB | `create_domain` (FFT data for 2^31), keygen tables allocated |
| 12:01–12:21 | 0.67 → 0.72 TiB | keygen synthesis (866 s), lookup tables loaded into fixed columns |
| 12:31 | **1.98 TiB (2057 GiB in use)** | keygen: permutation polynomials (`permutation::keygen::Assembly::build_pk`) — **keygen peak** |
| 12:33 | 1.00 TiB | temporaries freed |
| 12:41 | 1.46 TiB | keygen done (2724 s total) |
| 12:43–14:21 | 1.54 TiB, flat | prover witness synthesis, single-threaded (6033 s), dominated by Poseidon S-box `pow` |
| 14:23–14:29 | 1.55 → 1.71 TiB | `batch_invert_assigned` on the advice columns |
| 14:31 | 1.35 TiB | advice `Assigned` tables freed |
| 14:33 → 14:58 | 1.39 → 1.52 TiB | **lookup `commit_permuted`**, still running when stopped |

No OOM kill. Stopped by us at 14:58 UTC (3 h 15 min instance time) because reaching the OOM point would have taken
until ~22:00 UTC.

## 4. Projection of the prover peak

In this halo2 fork the prover computes `commit_permuted` for **all** lookups and keeps the results in one `Vec`
(`halo2/halo2_proofs/src/plonk/prover.rs:481`) before any `commit_product`. Each `lookup::prover::Permuted`
(`plonk/lookup/prover.rs:33`) holds six polynomials of 2^28 field elements (compressed / permuted Lagrange and permuted
coefficient form, for input and table): 6 × 2^28 × 32 B = **48 GiB per lookup**.

- Baseline at the start of the lookup phase: ~1.35 TiB (proving key + advice polynomials).
- 90 lookups × 48 GiB = 4.22 TiB.
- **≈ 5.6 TiB** at the end of `commit_permuted`, before the product and quotient (2^31 extended domain) phases.
- The 4 TB instance would fill after ≈ 50 lookups.

Measured growth in the lookup phase: 1.393 TiB (14:33) → 1.518 TiB (14:57), ~5.3 GiB/min, i.e. one 48 GiB lookup per
~9 min (the permutation step, `permute_expression_pair`, is single-threaded). At that rate the OOM on 4 TB would have
come at ~21:30–22:30 UTC, and the full 90 lookups would take ~13 h.

An independent estimate from three measured large IPA runs (peak RSS per 2^k × advice-column cell: Diffusion no_com
k = 24, GPT-2 no_com k = 25, Diffusion Poseidon k = 26, 960–1170 B/cell) gives 5.2–6.3 TB for k = 28, 20 columns —
consistent with the projection.

What is measured vs. extrapolated:

- **Measured:** 154.7M rows → k = 28; keygen peak 1.98 TiB; prover baseline 1.35–1.54 TiB; witness synthesis 100 min;
  lookup phase growth ~5.3 GiB/min.
- **Extrapolated:** ~5.6 TiB prover peak (code structure × measured baseline); OOM on 4 TB after ~50 of 90 lookups.
- **Not observed:** an actual OOM, the quotient phase, prover time, verifier time.

## 5. Bugs found and fixed on the way

- `gpt2_p.msgpack` `num_random = 1024` < 2304 needed → `NUM_RANDOM` override (`src/utils/loader.rs`, `test.zsh`).
- halo2 `EvaluationDomain::new` passed `(1 << extended_k) as usize` (an i32 shift) to `FFTData::new`; at extended_k = 31
  (k = 28, degree 6) it is `0xffffffff80000000` and the recursive FFT's `get_stages` loops forever. Fixed with
  `1usize << extended_k` (`f7b4b46`). Any earlier k = 28 run, real or fake setup, would have hung there.

## 6. Earlier attempts (instance time)

| Date (UTC) | Instance | Duration | Outcome |
|---|---|---|---|
| 29 Nov 20:00 | i-058a3cd27e7864122 | 57 min | real setup; stopped by us during k = 28 params generation |
| 30 Nov 09:41 | i-091337434426e6a68 | ~50 min | fake setup; terminated by doe-suite cleanup during a manual restart |
| 30 Nov 10:30 | i-0a605e439648f73e2 | ~60 min | fake setup; hung in `get_stages` (i32 overflow above) |
| 30 Nov 11:43 | i-08836faa8a032ea39 | 3 h 15 min | this report |

All x2iedn.32xlarge, all terminated (checked with `aws ec2 describe-instances`).

## 7. Reproducing

```bash
# row count (local, ~11 min / ~15 GB at k = 28)
NUM_RANDOM=60001 target/release/row_count examples/cifar/gpt2_p.msgpack examples/cifar/gpt2_input.msgpack 28 20
# AWS: design doe-suite-config/designs/poseidon-gpt-ipa-4tb-fake.yml (FAKE_SETUP=1, host type x4tb)
make run suite=poseidon-gpt-ipa-4tb-fake id=new
```

`row_count` with `EVAL_VALUES=1` also evaluates the advice values (witness-synthesis timing): dlrm k = 21 takes
33.2 s vs 1.9 s without.
