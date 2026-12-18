"""10 GHz 벌크 PI의 10열 AC 출력 진단. Python 3 + NumPy.

    python diagnose_ac10.py ac10.dat
    python diagnose_ac10.py ac10.dat --skip 10 --block 5 --csv ac_cycles.csv

최초 버전 및 수정본의 한 축 사인/코사인 신호를 읽는다. t_fs와 M의 단위는 fs, eÅ.
원본 파일은 수정하지 않는다. --csv는 새 경로에 전 주기의 기록을 저장한다.
정상상태의 균일한 고정부피 벌크 절연체에만 쓰고, 단위와 경계는 원본 로그로 확인한다.
드리프트를 함께 맞춘 결과는 민감도 확인용이며 손실의 보정값이 아니다.
"""
import argparse
import csv
import sys
import re
from pathlib import Path

import numpy as np

PERIOD = 100000.0  # fs
EPS0 = 8.8541878128e-12
EA = 1.602176634e-29


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path, expected_dt):
    with path.open(encoding="utf-8-sig") as stream:
        first = stream.readline()
        require("GLASS_DIPOLE_ONLY" not in first, "슬래브용 파일은 이 벌크 분석에서 제외합니다.")
        stream.seek(0)
        a = np.loadtxt(stream, ndmin=2)
    meta = Path(str(path) + ".system")
    if meta.exists():
        s = meta.read_text(encoding="utf-8", errors="replace")
        require(re.search(r"(?m)^\s*Units\s*=\s*real\b", s), "PI용 units real 여부를 확인하세요.")
        require(re.search(r"(?m)^\s*Boundaries\s*=\s*p,p\s+p,p\s+p,p\s*$", s),
                "벌크용 p p p 경계를 확인하세요.")
    require(a.shape[1] == 10 and len(a) >= 64, "10열 파일이 필요합니다. step t_fs V T Mx My Mz Ex Ey Ez")
    require(np.isfinite(a).all(), "입력에 NaN 또는 무한대가 있습니다.")
    delta = np.diff(a[:, :2], axis=0)
    stride, dt = delta[0]
    require(stride > 0 and dt > 0 and np.allclose(delta, delta[0], rtol=1e-8, atol=1e-7),
            "시간 또는 스텝에 누락, 중복, 간격 변화가 있습니다.")
    if expected_dt is not None:
        require(np.isclose(dt/stride, expected_dt, rtol=1e-7, atol=1e-12),
                "기록 시각에서 얻은 스텝 간격과 --dt-fs가 다릅니다. restart 단위를 점검하세요.")
    require(a[0, 2] > 0 and np.ptp(a[:, 2]) < a[0, 2]*1e-7, "고정부피 측정 구간을 사용하세요.")
    n = round(PERIOD / dt)
    require(n >= 32 and abs(PERIOD / dt - n) < 1e-6, "100 ps당 32개 이상의 정수 개 표본이 필요합니다.")
    axes = np.flatnonzero(np.any(a[:, 7:10] != 0, axis=0))
    require(len(axes) == 1, "한 축에만 전기장을 인가한 파일이 필요합니다.")
    tail = len(a) % n
    if tail > 1:
        print(f"주의 · 마지막 불완전한 주기의 표본 {tail}개를 제외했습니다.")
    return a[:(len(a)//n)*n], n, int(axes[0]), dt/stride


def analyze(a, n, axis, skip, base):
    count = len(a)//n
    require(count-skip >= 2, f"총 {count}주기입니다. --skip 이후 2주기 이상 남기세요.")
    # Project onto the measured drive. For E = E0*cos(phase), a lag has +sin(phase).
    t = a[:, 1]/PERIOD
    w = 2*np.pi*t
    e = a[:, 7+axis]
    ec, es = 2*np.mean(e*np.cos(w)), 2*np.mean(e*np.sin(w))
    peak = np.hypot(ec, es)
    require(peak > 0, "10 GHz 성분이 없습니다.")
    angle = w + np.arctan2(-es, ec)
    co, si = np.cos(angle), np.sin(angle)
    err = np.max(np.abs(e-peak*co))/peak
    require(err < 1e-6, f"기록된 장이 연속된 단일 10 GHz 정현파와 다릅니다. 상대 잔차 {err:.3g}")
    m = a[:, 4+axis]
    def avg(x):
        return x.reshape(count, n).mean(axis=1)
    vol = np.mean(a[:, 2])
    unit = EA/(vol*1e-30*EPS0*peak*1e10)  # eÅ to dimensionless susceptibility
    centered = m-m.mean()
    basis = (co, si, np.cos(3*angle), np.sin(3*angle))
    h = np.column_stack([2*avg(centered*f)*unit for f in basis])
    # Estimate a common slope simultaneously with DC, fundamental and third harmonic.
    # Residualizing time against the basis avoids filtering out a real lag.
    start = skip*n
    x = t[start:]-t[start:].mean()
    links = np.array([2*np.mean(x*f[start:]) for f in basis])
    residual = x.copy()
    for b, f in zip(links, basis):
        residual -= b*f[start:]
    slope = np.mean(residual*(m[start:]-m[start:].mean())) / np.mean(residual**2)
    drift_loss = slope * links[1] * unit
    return dict(count=count, peak=peak, vol=vol, temp=avg(a[:, 3]), mean=avg(m),
                unit=unit, h=h, real=base+h[:, 0], loss=h[:, 1], slope=slope,
                drift_loss=drift_loss, residual=err, phase=np.degrees(np.arctan2(-es, ec)))


def stats(d, skip, block):
    x = np.column_stack((d["real"][skip:], d["loss"][skip:], d["h"][skip:, 2:]))
    dk, loss = x[:, :2].mean(axis=0)
    df = loss/dk if dk > 0 else np.nan
    k = len(x)//block
    se = np.full(4, np.nan)
    sedf = np.nan
    if k >= 2:
        q = x[:k*block].reshape(k, block, 4).mean(axis=1)
        se = np.std(q, axis=0, ddof=1)/np.sqrt(k)
        if dk > 0:
            sedf = np.std(q[:, 1]-df*q[:, 0], ddof=1)/(np.sqrt(k)*dk)
    return dk, loss, df, se, sedf, k


def report(d, args):
    s, b, total = args.skip, args.block, d["count"]
    dk, loss, df, se, sedf, k = stats(d, s, b)
    m1, m2, h3c, h3s = d["h"][s:].mean(axis=0)
    h1 = np.hypot(m1, m2)
    h3 = np.hypot(h3c, h3s)
    ratio = h3/h1 if h1 > 0 else np.nan
    print(f"E0={d['peak']:.9g} V/Å  V={d['vol']:.9g} Å³  장 위상={d['phase']:.4g}° (cos 기준)")
    print(f"전체 {total}주기, 제외 {s}주기, 분석 {total-s}주기. 주기당 100 ps")
    print(f"평균 온도 {d['temp'][s:].mean():.4f} K  기준 유전율 {args.base:g}")
    print(f"블록 크기 {b}주기, 완전한 블록 {k}개. ±는 블록 표준오차 1개")
    print(f"Dk       {dk:.9g} ± {se[0]:.5g}")
    print(f"eps_loss {loss:+.9g} ± {se[1]:.5g}")
    print(f"Df       {df:+.9g} ± {sedf:.5g}")
    print(f"M_lag    {m2/d['unit']:+.7g} ± {se[1]/d['unit']:.5g} eÅ")
    if se[1] > 0:
        print(f"|eps_loss| / SE = {abs(loss)/se[1]:.4g}")
    if k < 4:
        print("주의 · 블록 수가 적어 오차 추정이 불안정합니다.")
    if dk <= 0 or not np.isfinite(df):
        print("주의 · Dk가 양수인지 확인하세요. Df를 해석할 수 없습니다.")
    if not np.isfinite(se[1]) or se[1] <= 0:
        print("오차 검증 불가 · 독립적인 블록과 반복 결과를 확인하세요.")
    elif abs(loss) <= 2*se[1]:
        print("손실 분해 불충분 · ±2 SE 범위에 0이 있습니다. 절댓값으로 바꾸지 마세요.")
    elif loss < 0:
        print("음수 신호 · 시간 정렬, 비정상 구간, 단위와 시스템 설정을 우선 점검하세요.")
    else:
        print("양의 신호 · 블록 길이, 초기 제외 구간과 독립 반복에 대한 안정성을 확인하세요.")
    print("±2 SE는 진단용입니다. 독립 블록을 보장하거나 엄밀한 신뢰구간을 주지 않습니다.")
    print()
    print("초기 제외 구간 민감도    (블록 크기 고정)")
    print("제외   사용      Dk          eps_loss       SE(loss)     Df")
    for i in sorted({0, 5, 10, 15, 20, s, total//2}):
        if total-i < 2:
            continue
        a, l, f, e, _, _ = stats(d, i, b)
        print(f"{i:4d} {total-i:5d}   {a:10.6f}  {l:+12.6g}   {e[1]:10.4g}   {f:+.6g}")
    print()
    print("블록 길이 민감도    (초기 제외 구간 고정)")
    print("주기   블록   남은 주기*   SE(loss)      SE(Df)")
    for length in sorted({1, 2, 3, 5, 10, 15, 20, 25, 50, b}):
        _, _, _, e, sf, nb = stats(d, s, length)
        if nb >= 2 or length == b:
            print(f"{length:4d} {nb:5d} {((total-s)%length):9d}    {e[1]:10.5g}   {sf:10.5g}")
    print("* 남은 주기는 평균에 포함하고 SE 계산에서만 제외했습니다.")
    print()
    print("드리프트 민감도    (상수, 선형 추세, 기본파, 3차 고조파 동시 적합)")
    print(f"선형 추세 {d['slope']:+.6g} eÅ/주기  전체 변화량 추정 {d['slope']*(total-s):+.6g} eÅ")
    print(f"원래 eps_loss {loss:+.7g}  선형 추세와 함께 적합한 eps_loss {loss-d['drift_loss']:+.7g}")
    print("두 결과의 차이는 추세에 대한 민감도입니다. 자동 보정하거나 양수만 선택하지 마세요.")
    print()
    print(f"H3/H1={ratio:.5g}  3차 cos={h3c:+.5g} ± {se[2]:.4g}  3차 sin={h3s:+.5g} ± {se[3]:.4g}")
    print("3차 성분도 같은 ε0 E0로 정규화했습니다. 진폭비만으로 비선형성을 판정할 수 없습니다.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="최초 또는 수정 버전의 10열 .dat")
    ap.add_argument("--skip", type=int, default=10, help="제외할 초기 주기 수 (기본 10)")
    ap.add_argument("--block", type=int, default=5, help="표준오차용 블록 크기 (기본 5주기)")
    ap.add_argument("--base", type=float, default=1., help="최초 계산과 같은 실수부 기준값 (기본 1)")
    ap.add_argument("--dt-fs", type=float, help="원본 로그로 확인한 한 MD 스텝의 fs 값")
    ap.add_argument("--csv", type=Path, help="존재하지 않는 주기별 CSV 저장 경로")
    args = ap.parse_args()
    require(args.skip >= 0 and args.block >= 1, "--skip은 0 이상, --block은 1 이상이어야 합니다.")
    require(np.isfinite(args.base) and args.base > 0, "--base는 양수여야 합니다.")
    a, n, j, dt = load(args.path, args.dt_fs)
    d = analyze(a, n, j, args.skip, args.base)
    print(f"10 GHz / {'xyz'[j]}축 / {n}표본·주기⁻¹ / 기록상 dt={dt:.8g} fs")
    print("측정 파일의 t_fs 표기를 가정합니다. restart의 실제 단위와 벌크 조건은 별도 확인하세요.")
    report(d, args)
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cycle", "kept", "T_K", "M_mean_eA", "M_in_eA", "M_lag_eA", "Dk", "eps_loss",
                        "harmonic3_cos", "harmonic3_sin", "cumulative_loss_after_skip"])
            cumulative = np.cumsum(d["loss"][args.skip:])/np.arange(1, d["count"]-args.skip+1)
            for i, (h, temp, m) in enumerate(zip(d["h"], d["temp"], d["mean"])):
                keep = i >= args.skip
                w.writerow([i+1, int(keep), temp, m, h[0]/d["unit"], h[1]/d["unit"],
                            d["real"][i], h[1], h[2], h[3], cumulative[i-args.skip] if keep else ""])
        print(f"저장 완료 · {args.csv}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"확인 필요 · {exc}")
