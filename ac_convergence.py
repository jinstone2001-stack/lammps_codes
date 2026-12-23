"""PI 10 GHz AC 응답의 시간 안정성 점검. Python 3.8+ / NumPy. --plot 사용 시 Matplotlib.
실행 예시
    python ac_convergence.py ac10.dat --skip 10 --block 5 --window 10 --plot
    python ac_convergence.py p1/ac10.dat p2/ac10.dat p3/ac10.dat --plot --out rep_checks

입력은 ac10.in이 쓴 10열 데이터. 각 파일을 별도 계산으로 취급하며 이어 붙이지 않는다.
--out은 새 출력 폴더다. 기본 경로가 이미 있으면 자동으로 새 번호를 붙인다.
--base는 해당 분석의 기준 유전율(기본 1, 예를 들어 전자분극 근사라면 n²).
블록 SE는 시간적 안정성과 유효한 블록 길이가 전제인 진단 지표이다.
주기별 응답만으로 구조적 평형, 포획 여부, 힘장 정확성을 검증할 수는 없다.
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


def metrics(data):
    # Three columns: Dk, eps_loss, Df. Ratio of means, never mean of ratios.
    k, loss = data.mean(axis=0)
    return np.array([k, loss, loss/k if k > 0 else np.nan])


def block_se(data, size):
    count = len(data)//size
    if count < 2:
        return np.full(3, np.nan)
    b = data[:count*size].reshape(count, size, 2).mean(axis=1)
    k, _, f = metrics(data)
    v = (b[:, 1]-f*b[:, 0])/k if k > 0 else np.full(count, np.nan)
    return np.column_stack((b, v)).std(axis=0, ddof=1)/np.sqrt(count)


def acf(x):
    # Descriptive biased autocorrelation. Never use the raw sinusoidal response here.
    z = x-x.mean()
    nlag = min(100, len(x)//3)
    if np.ptp(x) <= 1e-13*max(1, abs(x.mean())):
        return np.full(nlag+1, np.nan)
    return np.array([np.dot(z[:len(z)-k], z[k:]) for k in range(nlag+1)])/np.dot(z,z)


def write_csv(p, names, rows):
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(names.split())
        w.writerows(rows)


def draw(path, number, d, args, x, run, scan, corr, se, wins):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 2, figsize=(12, 12), layout='constrained')
    fig.suptitle(f'Run {number}   |   10 GHz   /   {d["count"]} cycles   /   first {args.skip} excluded', size=16)
    t = np.arange(1, len(x)+1)
    s = args.skip
    col = ['#116981','#A34323']
    for j, label in enumerate(['Dk', 'Loss (epsilon double prime)']):
        a=ax[0,j]
        a.plot(t, x[:,j], lw=.9, color='#a7b4bf', label='One cycle')
        for i,(start,end,k,l) in enumerate(wins):
            a.hlines([k,l][j], start-.45, end+.45, color=col[j], lw=2.7,
                     label='Window mean' if i==0 else None)
        if j: a.axhline(0,lw=.8,color='#455365',ls=':')
        a.set_title(label+'  /  non-overlapping windows')
        a.legend(frameon=False, fontsize=8, ncol=2)
        a = ax[1,j]
        a.plot(t[s:], run[:,j], color=col[j],lw=1.8)
        if j: a.axhline(0,lw=.8,color='#455365',ls=':')
        a.set_title(label+'  /  cumulative after exclusion')
    for j,(key,title) in enumerate([('mean','Cycle mean dipole (e Angstrom)'),('temp','Cycle mean temperature (K)')]):
        ax[2,j].plot(t, d[key], lw=1.2,color=col[j])
        ax[2,j].set_title(title)
    for a in ax[:3].flat:
        a.set_xlabel('Cycle  (1 cycle = 100 ps)')
        a.set_xlim(.5, len(x)+.5)
        if s: a.axvspan(.5,s+.5,color='#e6e7eb',alpha=.65,zorder=0)
    kept = len(x)-s
    for j, lab in enumerate(['Dk','Loss']):
        ax[3,0].plot(np.arange(len(corr)), corr[:,j], color=col[j], lw=1.5, marker='.' if len(corr)<45 else '',label=lab)
        ax[3,1].plot(scan, se[:,j], color=col[j], lw=1.5, marker='o', ms=4,label=lab)
    ax[3,0].axhline(0,ls=':',lw=1,color='#454c5a')
    ax[3,0].set(xlabel='Lag (cycles)',title='Cycle autocorrelation after exclusion',ylim=(-1.05,1.1))
    ax[3,1].set(xlabel='Block length (cycles)', title='Block SE  /  shaded if fewer than 5 blocks')
    ax[3,1].set_ylim(bottom=0)
    if max(scan)>kept/5:
        ax[3,1].axvspan(kept/5,max(scan),color='#e6e7eb',alpha=.55,zorder=0)
    for a in ax[3]:
        a.legend(frameon=False, fontsize=9)
    for a in ax.flat:
        a.grid(axis='y',color='#dde5ed',lw=.6)
        a.set_axisbelow(True)
        for edge in ('top','right'):
            a.spines[edge].set_visible(False)
    fig.savefig(path/'convergence.png',dpi=155)
    plt.close(fig)


def process(fn, out, index, args):
    s, b, w = args.skip, args.block, args.window
    a,n,j,dt = load(fn,args.dt_fs)
    d=analyze(a,n,j,s,args.base)
    del a
    total=d['count']
    x=np.column_stack((d['real'], d['loss']))
    post=x[s:]
    size=len(post)
    require(size>=6,'초기 제외 후 6주기 이상 필요합니다. --skip 값을 확인하세요.')
    result=metrics(post)
    uncertainty=block_se(post,b)
    cum=np.cumsum(post,axis=0)/np.arange(1,size+1)[:,None]
    run_df=np.divide(cum[:,1],cum[:,0],out=np.full(size,np.nan),where=cum[:,0]>0)
    run=np.column_stack((cum,run_df))
    corr=np.column_stack([acf(post[:,0]),acf(post[:,1]),acf(d['mean'][s:])])
    scan=sorted({l for l in ([1,2,3,4,5,6,8,9,10,12,15,18,20,25,30,40,45,50,60,75,100,b]
                  +[size//u for u in (2,3,4,5,10,15,20)]) if 1<=l<=size//2})
    se=np.array([block_se(post,l) for l in scan])
    folder=out/f'run_{index:02d}'
    folder.mkdir()
    table=[]
    for i in range(total):
        table.append([i+1,int(i>=s),d['temp'][i],d['mean'][i],d['h'][i,1]/d['unit'],
                      *x[i],*(run[i-s] if i>=s else ['','',''])])
    write_csv(folder/'cycles.csv','cycle kept T_K mean_M_eA lag_M_eA Dk eps_loss cum_Dk cum_loss cum_Df',table)
    write_csv(folder/'acf.csv','lag_cycles acf_Dk acf_loss acf_mean_M',([i,*v] for i,v in enumerate(corr)))
    write_csv(folder/'blocks.csv','block_cycles nblocks unused_in_SE SE_Dk SE_loss SE_Df',
              ([l,size//l,size%l,*v] for l,v in zip(scan,se)))
    summary=[]
    wins=[]
    print(f"\n#{index}  {fn}   {'xyz'[j]}축  E0={d['peak']:.7g} V/Å  V={d['vol']:.8g} Å³  dt={dt:.6g} fs")
    print(f"분석 {s+1}~{total}주기, {size/10:.3g} ns. {b}주기씩 {size//b}개 블록, SE에서 {size%b}주기 제외.")
    print('구간             Dk          eps_loss      SE(loss)        Df')
    def part(name,lo,hi,show=False):
        v=metrics(x[lo:hi])
        err=block_se(x[lo:hi],b)
        summary.append([name,lo+1,hi,hi-lo,(hi-lo)//b,(hi-lo)%b,*v,*err,d['temp'][lo:hi].mean(),d['mean'][lo:hi].mean()])
        if show:
            lab=f'{lo+1}-{hi}'
            print(f'{lab:12} {v[0]:10.6f}   {v[1]:+12.6g}  {err[1]:11.5g}  {v[2]:+12.6g}')
        return v
    part('selected',s,total,True)
    print('시간순 3등분 (서로 겹치지 않음)')
    for q in range(3):
        part('third',s+q*size//3,s+(q+1)*size//3,True)
    for q in range(2):
        part('half',s+q*size//2,s+(q+1)*size//2)
    for lo in range(s,total,w):
        hi=min(lo+w,total)
        v=part('window',lo,hi)
        wins.append([lo+1,hi,*v[:2]])
    for k in sorted({0,5,10,15,20,30,40,total//2,s}):
        if total-k>=2:
            part('skip',k,total)
    for k in sorted({10,20,30,45,60,90,size//2,size}):
        if 2<=k<=size:
            part('prefix',s,s+k)
    write_csv(folder/'segments.csv','comparison first last cycles nblocks unused_in_SE Dk eps_loss Df SE_Dk SE_loss SE_Df mean_T_K mean_M_eA',summary)
    print(f'선형 추세 동시 적합 시 eps_loss {result[1]-d["drift_loss"]:+.6g} (민감도 확인용)')
    if size//b<5:
        print('주의 · 완전한 블록이 5개 미만입니다. SE를 안정적인 오차로 해석하기 어렵습니다.')
    if not np.isfinite(uncertainty[1]) or uncertainty[1]<1e-13:
        print('주의 · 손실 SE가 없거나 사실상 0입니다. 샘플링 충분성을 독립적으로 확인하세요.')
    else:
        if abs(result[1])<=2*uncertainty[1]:
            print('손실 ±2 SE에 0 포함. 현재 정밀도에서 부호를 구분하기 어렵습니다.')
        elif result[1]<0:
            print('음의 손실 추정치가 큽니다. 위상, 시간 단위, 비정상 변화와 표본 수를 점검하세요.')
        print(f'2 SE 참고 폭(±)  Dk {2*uncertainty[0]:.6g}, loss {2*uncertainty[1]:.6g}, Df {2*uncertainty[2]:.6g}')
    if args.plot:
        draw(folder,index,d,args,x,run,scan,corr,se,wins)
    return [index,str(fn),'xyz'[j],d['peak'],d['vol'],args.base,d['temp'][s:].mean(),s,size,b,size//b,*result,*uncertainty,
            d['slope'],result[1]-d['drift_loss']]


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files',type=Path,nargs='+')
    p.add_argument('--skip',type=int,default=10,help='초기 제외 주기 수')
    p.add_argument('--block',type=int,default=5,help='기본 SE 블록 길이 (주기)')
    p.add_argument('--window',type=int,default=10,help='겹치지 않는 평균 구간 (주기)')
    p.add_argument('--base',type=float,default=1.0,help='실수부 기준값. 이전 분석과 일치시키세요.')
    p.add_argument('--dt-fs',type=float,help='실제 MD 시간 간격을 알고 있을 때만 지정')
    p.add_argument('--out',type=Path,help='새 폴더 경로')
    p.add_argument('--plot',action='store_true',help='Matplotlib으로 파일별 PNG 생성')
    args=p.parse_args()
    require(args.skip>=0 and min(args.window,args.block)>0,'skip은 0 이상, window와 block은 1 이상이어야 합니다.')
    require(np.isfinite(args.base) and args.base>0,'--base는 양수여야 합니다.')
    require(len(set(f.resolve() for f in args.files))==len(args.files),'같은 파일이 중복 지정됐습니다.')
    for f in args.files:
        require(f.is_file(),f'입력 파일을 확인하세요. {f}')
    if args.plot:
        import importlib.util
        require(importlib.util.find_spec('matplotlib') is not None,'그래프는 matplotlib이 필요합니다. --plot 없이도 CSV는 생성됩니다.')
    out=args.out or Path("ac_check")
    i=1
    while not args.out and out.exists():
        i+=1
        out=Path(f'ac_check_{i}')
    out.mkdir(parents=True,exist_ok=False)
    rows=[process(f,out,i,args) for i,f in enumerate(args.files,1)]
    write_csv(out/'runs.csv','run file axis Epeak_V_per_A V_A3 base T_K skip used_cycles block_cycles nblocks Dk eps_loss Df SE_Dk SE_loss SE_Df slope_eA_per_cycle loss_linear_fit',rows)
    print(f'\n저장 폴더 {out.resolve()}')
    print('runs.csv에서 각 계산을 비교하세요. 축·전기장·온도·기준값과 준비 이력을 확인하세요.')
    print('SE는 완전한 블록만 사용합니다. nan은 계산 불가입니다. ±2 SE는 진단 폭이며 신뢰구간이 아닙니다.')
    print('주기 평균과 ACF만으로 장벽 통과·전체 평형을 판정할 수 없습니다. 독립 패킹 및 구조 분석이 필요합니다.')


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,ImportError) as e:
        sys.exit(f'확인 필요 · {e}')
