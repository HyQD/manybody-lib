"""Measure direct exact AO preparation and moving-orbital residual stages on water."""

import argparse
from functools import partial
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info

from dev.benchmark_closed_shell_cc_ao import (
    _amplitudes, _ao_integrals, _emit, _rotated_rhf, _water_molecule,
)
from dev.benchmark_closed_shell_cc_residual_baseline import (
    _check_blocks, _memory, _start_peak_measurement,
)
from manybody_lib.coupled_cluster.closed_shell import PreparedResidualIntegrals, ccd, ccsd


def _counter(path, name):
    with Path(path).open() as stream:
        for line in stream:
            fields = line.split(maxsplit=2)
            if fields and fields[0].rstrip(":") == name:
                return int(fields[1])
    raise RuntimeError(f"{name} is missing in {path}")


def _timed(call):
    _start_peak_measurement()
    start = perf_counter()
    value = call()
    seconds = perf_counter() - start
    return value, dict(
        seconds=seconds, peak_kib=_memory()["VmHWM"],
        swap_kib=_counter("/proc/self/status", "VmSwap"),
    )


def _storage(nao, nocc, tile_size):
    nvir = nao - nocc
    ao = 8 * nao**4
    mixed = 16 * (nao**4 - nvir**4)
    pair_sectors = 8 * (nvir**4 + nvir**2)
    slabs = 3 * 16 * tile_size * nao**3
    return dict(ao_bytes=ao, snapshot_bytes=mixed + pair_sectors, slab_estimate_bytes=slabs)


def _moved_orbitals(coefficients, nocc, stage):
    updated = coefficients.copy()
    theta = 0.025 * (stage + 1)
    c = np.cos(theta)
    s = np.sin(theta) * np.exp(0.45j)
    i, a = nocc - 1, nocc
    updated[:, i] = c * coefficients[:, i] + s * coefficients[:, a]
    updated[:, a] = c * coefficients[:, a] - s.conjugate() * coefficients[:, i]
    return updated


def _fock(ao_eri, hcore, coefficients, nocc):
    occupied = coefficients[:, :nocc]
    density = 2 * occupied @ occupied.conj().T
    # Split the density so the dense real AO integral input stays real.
    coulomb = np.einsum("pqrs,sr->pq", ao_eri, density.real)
    exchange = np.einsum("prsq,rs->pq", ao_eri, density.real) + 1j * np.einsum(
        "prsq,rs->pq", ao_eri, density.imag,
    )
    return coefficients.conj().T @ (hcore + coulomb - 0.5 * exchange) @ coefficients


def _moving_one_body(ao_eri, hcore, coefficients, nocc, stage):
    updated = _moved_orbitals(coefficients, nocc, stage)
    return updated, _fock(ao_eri, hcore, updated, nocc)


def _check_fock(fock, hcore, coefficients, prepared, nocc):
    expected = coefficients.conj().T @ hcore @ coefficients
    ranges = {"o": slice(0, nocc), "v": slice(nocc, coefficients.shape[1])}
    for p, rows in ranges.items():
        for q, cols in ranges.items():
            expected[rows, cols] += (
                2 * np.einsum("piqi->pq", prepared._blocks[f"{p}o{q}o"])
                - np.einsum("piiq->pq", prepared._blocks[f"{p}oo{q}"])
            )
    np.testing.assert_allclose(fock, expected, atol=2e-9, rtol=2e-10)
    return float(np.max(np.abs(fock - expected)))


def _pair_calls(fock, prepared, amplitudes):
    t1, t2, l1, l2 = amplitudes
    return {
        "rccd": partial(ccd.compute_rhs_pair, fock, prepared, t2, l2),
        "rccsd": partial(ccsd.compute_rhs_pair, fock, prepared, t1, t2, l1, l2),
    }


def _check_pair(pair, nocc, nvir):
    for side in pair:
        _check_blocks(side, nocc, nvir)


def _warm_pairs(calls, count, nocc, nvir):
    records = {method: [] for method in calls}
    for sample in range(count):
        for method, call in calls.items():
            pair, timing = _timed(call)
            _check_pair(pair, nocc, nvir)
            _emit(event="warm_pair", method=method, sample=sample + 1, **timing)
            records[method].append(timing)
    return records


def _moving_stages(ao_eri, coefficients, hcore, nocc, tile_size, repeats, warm_repeats):
    nvir = coefficients.shape[1] - nocc
    amplitudes = _amplitudes(nvir, nocc)
    stages = []
    for stage in range(repeats):
        (updated, fock), one_body = _timed(
            partial(_moving_one_body, ao_eri, hcore, coefficients, nocc, stage),
        )
        prepared, preparation = _timed(partial(
            PreparedResidualIntegrals.from_ao, ao_eri, updated, nocc, tile_size=tile_size,
        ))
        calls = _pair_calls(fock, prepared, amplitudes)
        pairs = {}
        for method, call in calls.items():
            pair, timing = _timed(call)
            _check_pair(pair, nocc, nvir)
            pairs[method] = timing
        fock_error = _check_fock(fock, hcore, updated, prepared, nocc)
        _emit(
            event="moving_stage", stage=stage + 1, one_body=one_body,
            preparation=preparation, pairs=pairs, fock_error=fock_error,
            prepared_bytes=prepared.nbytes,
        )
        stages.append((one_body, preparation, pairs))
        if stage == 0:
            warm = _warm_pairs(calls, warm_repeats, nocc, nvir)
        # The partial calls also own the prepared snapshot.
        del pair, calls, call, prepared
    return stages, warm


def _summarize(stages, warm, host_swap_start):
    one_body = [stage[0] for stage in stages]
    preparation = [stage[1] for stage in stages]
    paths = [*one_body, *preparation]
    for method, samples in warm.items():
        paths.extend(samples)
        paths.extend(stage[2][method] for stage in stages)
    _emit(
        event="summary",
        one_body_s=median(row["seconds"] for row in one_body),
        preparation_s=median(row["seconds"] for row in preparation),
        warm_pair_s={
            method: median(row["seconds"] for row in samples)
            for method, samples in warm.items()
        },
        moving_stage_s={
            method: median(one["seconds"] + prep["seconds"] + pairs[method]["seconds"]
                           for one, prep, pairs in stages)
            for method in warm
        },
        peak_kib=max(row["peak_kib"] for row in paths),
        swap_kib=max(row["swap_kib"] for row in paths),
        host_swap_delta_pages={
            key: _counter("/proc/vmstat", key) - value
            for key, value in host_swap_start.items()
        },
        available_after_kib=_counter("/proc/meminfo", "MemAvailable"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", default="aug-cc-pvtz")
    parser.add_argument("--oxygen-basis", help="override the oxygen basis")
    parser.add_argument("--tile-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warm-repeats", type=int, default=5)
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    if min(args.tile_size, args.repeats, args.warm_repeats) < 1:
        parser.error("tile size and repeat counts must be positive")
    cpus = sorted(os.sched_getaffinity(0))
    basis = args.basis
    if args.oxygen_basis:
        basis = {"O": args.oxygen_basis, "H": args.basis}
    molecule = _water_molecule(basis, len(cpus))
    nocc = molecule.nelectron // 2
    memory = _storage(molecule.nao, nocc, args.tile_size)
    available_kib = _counter("/proc/meminfo", "MemAvailable")
    host_swap_start = {key: _counter("/proc/vmstat", key) for key in ("pswpin", "pswpout")}
    _emit(
        event="setup", basis=basis, nao=molecule.nao, nocc=nocc, tile_size=args.tile_size,
        estimate_only=args.estimate_only, available_kib=available_kib, cpus=cpus,
        energy_preference=[
            Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/energy_performance_preference")
            .read_text().strip() for cpu in cpus
        ],
        blas=threadpool_info(), host_swap_start=host_swap_start, **memory,
    )
    if args.estimate_only:
        return
    if sum(memory.values()) + 2**30 > available_kib * 1024:
        parser.error("estimated working arrays plus 1 GiB reserve exceed available RAM")

    (coefficients, _, hcore), rhf = _timed(partial(_rotated_rhf, molecule))
    _emit(event="rhf", nmo=coefficients.shape[1], **rhf)
    ao_eri, ao = _timed(partial(_ao_integrals, molecule))
    _emit(event="ao_generation", **ao)
    stages, warm = _moving_stages(
        ao_eri, coefficients, hcore, nocc, args.tile_size, args.repeats, args.warm_repeats,
    )
    _summarize(stages, warm, host_swap_start)


if __name__ == "__main__":
    main()
