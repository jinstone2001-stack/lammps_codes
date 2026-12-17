"""10 GHz dielectric response of a neutral fixed-charge bulk insulator.
Run: python analyze10.py ac030.dat --skip 10 --block 5 --csv response.csv
Convention: exp(+i omega t), eps* = eps' - i eps''. Only the driven axis.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

PERIOD_FS = 100000.0
EPS0 = 8.8541878128e-12          # vacuum permittivity, F/m
EA = 1.602176634e-29            # 1 e Angstrom in C m


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_trace(path):
    a = np.loadtxt(path, ndmin=2)
    check(a.shape[1] == 10 and len(a) > 32, "expected the ten columns of ac10.in")
    check(np.isfinite(a).all(), "non-finite data")
    dt = a[1, 1] - a[0, 1]     # output spacing, not the MD timestep
    check(dt > 0 and np.allclose(np.diff(a[:, 1]), dt, rtol=1e-7, atol=1e-8),
          "time gaps or overlaps; use one uniformly sampled run per file")
    check(a[0, 2] > 0 and np.ptp(a[:, 2]) < 1e-7*a[0, 2],
          "volume is not constant and positive; use equilibrated NVT")
    spp = PERIOD_FS/dt
    n = round(spp)
    check(n >= 32 and abs(n-spp) <= 1e-6, "need an integer number of samples per 100 ps, >=32")
    axes = np.flatnonzero(np.any(a[:, 7:10] != 0., axis=0))
    check(len(axes) == 1, "expected one nonzero Cartesian component of E")
    return a, n, int(axes[0])


def estimate(path, base, skip, block):
    a, n, j = read_trace(path)
    ncycles = len(a)//n - skip
    check(ncycles >= 2, "need at least two full cycles after --skip")
    # The sample at the right endpoint of the last cycle is never counted twice.
    tail = len(a) % n
    if tail > 1:
        print(f"{path}: ignoring {tail} samples in an incomplete final cycle", file=sys.stderr)
    a = a[skip*n:(skip+ncycles)*n]
    theta = 2*np.pi*a[:, 1]/PERIOD_FS
    field = a[:, 7+j]          # V/Angstrom
    e_peak = 2*np.mean(field*np.cos(theta))
    check(e_peak > 0 and np.max(np.abs(field-e_peak*np.cos(theta))) < e_peak*1e-6,
          "E(t) does not match the 10 GHz cosine in ac10.in (check time units and phase)")
    E0 = e_peak*1e10            # V/m
    volume = a[:, 2].mean()    # Angstrom^3
    P = a[:, 4+j]*EA/(volume*1e-30)   # C/m^2
    P -= P.mean()              # remove constant offset
    def project(wave):
        return (2*P*wave).reshape(ncycles, n).mean(axis=1)
    A = project(np.cos(theta))
    B = project(np.sin(theta))
    scale = EPS0*E0
    real = base + A/scale
    loss = B/scale
    dk, epsloss = real.mean(), loss.mean()
    df = epsloss/dk if dk > 0 else np.nan
    third = np.hypot(project(np.cos(3*theta)).mean(), project(np.sin(3*theta)).mean())
    main = np.hypot(A.mean(), B.mean())
    blocks = ncycles//block
    # Diagnostic block errors; correlations between consecutive blocks bias them low.
    def se(x):
        if blocks < 2:
            return np.nan
        means = x[:blocks*block].reshape(blocks, block).mean(axis=1)
        return means.std(ddof=1)/np.sqrt(blocks)
    s_loss = se(loss)
    # Linearized uncertainty of the ratio including covariance between real and loss.
    s_df = se(loss-df*real)/dk if dk > 0 else np.nan
    name = str(path)
    if blocks < 4:
        print(f"{name}: fewer than four complete blocks; uncertainty is poorly resolved", file=sys.stderr)
    if dk <= 0 or epsloss <= 0 or (np.isfinite(s_loss) and epsloss < 2*s_loss):
        print(f"{name}: inspect signed loss, thermal noise, phase and convergence before interpretation",
              file=sys.stderr)
    row = dict(file=name, axis="xyz"[j], f_GHz=10, Epeak_V_A=e_peak, E0_V_m=E0,
               volume_A3=volume, T_K=a[:, 3].mean(), cycles=ncycles, samples_cycle=n,
               A_C_m2=A.mean(), B_C_m2=B.mean(), eps0E0_C_m2=scale, chi_real=A.mean()/scale,
               Dk_fixed=1+A.mean()/scale, eps_base=base, Dk=dk, eps_loss=epsloss, Df=df,
               H3_H1=third/main if main else np.nan, blocks=blocks,
               Dk_block_SE=se(real), loss_block_SE=s_loss, Df_block_SE=s_df)
    cycles = [dict(file=name, cycle=int(k+skip+1), A_C_m2=A[k], B_C_m2=B[k],
                   Dk=real[k], eps_loss=loss[k]) for k in range(ncycles)]
    return row, cycles


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--skip", type=int, default=10, help="discard this many initial AC cycles")
    p.add_argument("--block", type=int, default=5, help="cycles per time block for error diagnostics")
    b = p.add_mutually_exclusive_group()
    b.add_argument("--base", type=float, default=1., help="relative electronic baseline, default 1")
    b.add_argument("--n", type=float, help="optical refractive index; uses base = n^2")
    p.add_argument("--csv", type=Path, help="one result row per trace")
    p.add_argument("--per-cycle", type=Path, help="cycle-resolved data after --skip")
    args = p.parse_args()
    check(args.skip >= 0 and args.block > 0, "skip >=0 and block >=1 required")
    check(args.n is None or args.n > 0, "refractive index must be positive")
    base = args.base if args.n is None else args.n**2
    check(np.isfinite(base) and base > 0, "invalid baseline")
    targets = [x.resolve() for x in (args.csv, args.per_cycle) if x]
    check(len(set(targets)) == len(targets) and not set(targets).intersection(x.resolve() for x in args.files),
          "output filenames must be distinct from one another and from the inputs")
    print("Fixed-charge MD, baseline 1" if base == 1 else f"Additive electronic approximation, baseline {base:.8g}")
    results, periods = [], []
    for path in args.files:
        row, cycles = estimate(path, base, args.skip, args.block)
        results.append(row)
        periods.extend(cycles)
        print(f"\n{path}    10 GHz / {row['axis']} / {row['cycles']} cycles")
        print("  E0 = {E0_V_m:.8g} V/m, V = {volume_A3:.8g} A^3".format(**row))
        print("  A = {A_C_m2:.9g}, B = {B_C_m2:.9g}, eps0*E0 = {eps0E0_C_m2:.9g} C/m^2".format(**row))
        print("  Dk_fixed = {Dk_fixed:.9g}, Dk = {Dk:.9g}, eps_loss = {eps_loss:.9g}, Df = {Df:.9g}".format(**row))
        print("  Block SE: Dk {Dk_block_SE:.4g}, loss {loss_block_SE:.4g}, Df {Df_block_SE:.4g}, H3/H1 {H3_H1:.4g}".format(**row))
    if args.csv:
        save(args.csv, results)
    if args.per_cycle:
        save(args.per_cycle, periods)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
