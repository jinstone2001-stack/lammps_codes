# PI 벌크의 AC 전기장 응답 · 10 GHz

먼저 PI_AC_10GHz_KO.pdf를 참고하세요. 2쪽에 전압 환산, 3쪽에 실제 PI 입력, 4~6쪽에 계산식과 기호, 7쪽에 전압별 비교 방법이 있습니다.

## 검산

LAMMPS 22 Jul 2025 Update 4에서 시험했습니다. compute dipole을 지원하는 빌드와 Python 3, NumPy가 필요합니다. 실행 파일 이름은 환경에 맞게 바꿀 수 있습니다. 압축을 푼 디렉터리에서 실행하세요.

```bash
python -m pip install numpy
lmp -in in.check
python analyze10.py check.dat --skip 2 --block 2 --base 2.4
```

결과는 Dk_fixed 1.6, Dk 3, eps_loss 0.009, Df 0.003입니다. in.check는 두 전하의 상대 운동을 수식으로 지정합니다. 예제의 2.4는 검산용 가정입니다. 실제 PI에 그대로 대입하지 마세요.

## 실제 PI 측정

평형화된 중성 고정전하 PI를 3차원 주기 경계, units real, 일정한 부피와 timestep에서 사용합니다. 힘장, 구조, 사슬 길이, 부분전하, 밀도와 이미지 플래그는 실험에 맞게 준비해야 합니다. 이동 이온, 진공층을 포함한 slab, 전극, 유도분극 모델에는 별도 처리가 필요합니다.

- 기존 계산을 이어갈 때는 NVT 적분기가 하나 작동 중인 기존 입력 맨 끝에 `include ac10.in`을 추가합니다. 아래 예에서 본인 입력 파일을 in.pi로 표시했습니다. LAMMPS 실행 디렉터리에 ac10.in을 함께 둡니다.
- restart에서 시작할 때는 in.pi10의 가정을 먼저 확인합니다. /coul/long과 PPPM, full 원자 스타일, 300 K, 1 fs 예제입니다. 기존 힘장에 필요한 계수와 장거리 계산, 구속 조건을 복원하세요. 발열과 감쇠시간 의존성, 평형화 상태를 확인하세요. 별도 restart 파일이나 PI 원자 모델은 포함되지 않습니다.
- 전압을 바꿀 때는 매번 동일한 무전기장 출발 조건에서 시작합니다. 여러 독립 패킹에 반복하고, 전압 조건별로 서로 다른 파일 이름이나 폴더를 사용합니다. 측정 도중 진폭을 변경하면 현재 분석식의 단일 주파수 조건이 깨집니다.

```bash
# 기존 NVT 입력에서 최대전압 0.30 V, 시료 두께 10 nm
lmp -in in.pi -var U 0.30 -var gap 10 -var axis z -var out z030.dat

# 위와 별개로, PPPM 사용 restart에서 최대전기장 0.003 V/Å를 직접 지정
lmp -in in.pi10 -var rst pi.restart -var Epeak 0.003 -var out direct.dat

# 각 run 결과를 분석
python analyze10.py z030.dat --skip 10 --block 5 --csv fixed.csv --per-cycle cycles.csv
```

| LAMMPS 옵션 | 단위 또는 값 | 기본 설정 |
|---|---|---|
| U, gap | 전압 V, 거리 nm | 전압 입력 시 둘 다 지정 |
| kind | peak, rms, pp | peak |
| Epeak | 최대전기장 V/Å | U, gap, kind를 생략할 때만 직접 입력 |
| axis | x, y, z 중 하나 | z |
| cycles | 인가 주기 수 | 60 |
| stride | 기록 간격(step) | 10 |
| out | 측정 파일 이름 | ac10.dat |
| rst, tempK, dtfs, dampfs, pre | in.pi10 전용 restart 경로, K, fs, fs, 무전기장 step 수 | pi_equilibrated.restart, 300, 1, 100, 100000 |

주기는 100000 fs입니다. 100000 / (dtfs × stride)가 32 이상의 정수가 되도록 설정합니다. 이 값은 분석 코드의 최소 조건이며 물리적 수렴은 별도입니다. 사용자 입력에 같은 이름의 변수가 있으면 중복을 정리하세요. 총전하 절댓값이 1e-5 e를 넘으면 측정을 중단하도록 설정했습니다. 이 값은 중성 모델을 확인하기 위한 코드상의 허용오차입니다.

## 분석 파일

여러 파일 이름을 공백으로 나열하면 입력 파일별로 한 행씩 CSV로 정리합니다. 여러 셀에 대한 독립 표본 통계는 별도로 계산하세요. --skip은 초기 제외 주기 수, --block은 시간 블록 한 개에 넣을 주기 수입니다. --per-cycle에는 과도구간을 제외한 주기별 계수가 저장됩니다.

- Epeak_V_A, E0_V_m은 같은 최대전기장을 각 단위로 표시합니다. A_C_m2, B_C_m2는 분극의 cos 및 sin 계수입니다.
- Dk_fixed는 원래 고정전하 MD 값입니다. Dk는 eps_base + chi_real입니다. 기본 eps_base는 1입니다. 별도의 실수부 기준값은 --base로, 굴절률은 --n으로 하나만 지정합니다.
- eps_loss는 부호를 보존한 손실, Df는 eps_loss/Dk입니다. Dk가 0 이하이면 Df를 nan으로 둡니다. 음수 손실을 절댓값으로 바꾸지 않습니다.
- H3_H1은 3차와 1차 분극 진폭의 비입니다. SE는 완전한 블록끼리의 표준오차입니다. Df_block_SE는 두 성분의 공분산을 포함한 일차 오차 전파 근사입니다. 2개 미만의 블록에서는 오차를 nan으로 표시합니다. 추정치에는 모든 완전한 주기를 쓰고, 오차에는 모든 완전한 블록만 사용합니다.
- 작은 손실일수록 신호가 잡음보다 충분히 큰지 확인합니다. 강한 장에서 얻은 기본파의 비는 그 진폭에서의 유효 응답입니다. 약한 장의 유전율로 채택하려면 전압을 바꿔도 값이 유지되는 선형 범위를 확인합니다.
