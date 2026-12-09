# WP3-M 측정 보고서: MuJoCo 메시 거리 vs 캡슐 모델

작성 2026-12-10. 대상: `docs/EXTENSION_SPEC.md` WP3 §2 (WP3-M), 판정표 G3-1~G3-5.
검증 수준: **호스트 검증만**(개발 PC, Python). 시뮬 재생·실기 미검증. 코어(`core/`, `cpp/`)·설정·모델·기존 테스트는 바꾸지 않았다.

> 경로 메모: 명세는 도구를 `tools/collision_probe/`, 보고서를 `docs/WP3_MEASUREMENT.md`로 적었다. 이번 작업 지시에 따라
> 도구는 `tools/collision/probe_mesh_distance.py`, 보고서는 이 파일이다. R3-1 제출 시 이름을 맞출지는 소유자 결정.

## 0. 결론 (go/no-go)

| 용도 | 판정 | 근거 (아래 표의 측정값) |
|---|---|---|
| 백스톱·지표 전용 (hybrid C의 메시 쪽) | **조건부 no-go** (현 상태 그대로는 불가) | 비용은 충분히 작다(G3-1, G3-2 통과). 그러나 ① MuJoCo 3.9.0 native CCD가 떨어져 있는 메시 쌍에 **정확히 0.0**을 돌려주는 경우가 질의의 0.11–1.5 %, ② 거리는 **볼록 껍질** 거리라 G1·T1·Apollo에서 실제 메시보다 수십 mm 가깝게 나온다(G1 random 구성의 per-config 최소 p50 −42 mm). Apollo는 어깨 하우징의 껍질이 rest·safe_pose에서 −8~−10 mm로 겹쳐 5 mm 허용치 백스톱이 시작부터 걸린다. 볼록 분해(설계 후보 B) + 0.0 반환 처리 없이 백스톱으로 쓰면 안 된다 |
| 회피 기울기 (메시 직접, 후보 A) | **no-go** | G3-3 원값 42–73 % (기준 95 %). 실패 표본은 **전부** FD 탐침이 native 0.0을 만난 경우다. 0.0 오염 표본을 빼면 100 %이므로 기울기 공식 자체는 맞지만, 회피기가 같은 0.0 점프를 그대로 맞는다 |
| 캡슐 없는 로봇 (TALOS) | **no-go** (G3-5 실패) | rest 최소 팔-몸 메시 거리 13.13 mm < 15 mm(arm_3↔torso_2). 어깨 롤 링크 arm_2를 넣으면 rest 8.65 mm, safe_pose 4.69 mm. 같은 0.0 결함(질의 0.17–0.18 %) |

명세 §2 판정 규칙을 기계적으로 적용하면: G3-1·G3-2 통과, G3-3 실패 → "hybrid C(메시는 백스톱만)". 다만 그 백스톱 자체가 위 ①②때문에 현 상태로는 신뢰할 수 없어서, 이 보고서의 권고는 **"메시 백엔드 착수 전 선결 2건"**이다:
(1) native CCD 0.0 반환의 원인 확인 또는 우회(재질의·libccd 대체·하한 검증) 후 G3-3 재측정, (2) 몸통·손·Apollo 어깨의 볼록 분해(후보 B) 후 G3-4 재측정.
캡슐 경로(하드웨어, 골든)는 이번 결과와 무관하게 그대로 둔다.

## 1. 판정표 (명세 임계값 대비)

모든 수치는 같은 호스트, 시드 0, 무작위 자세 N=1000(MJCF 관절 범위 안 균일), 평가 자세 300(아래 §3). 시간은 **다른 에이전트 3개가 돌던 부하 상태**에서 잰 값이고 같은 프로세스에서 2회 반복했다(rep1 / rep2).

| ID | 기준 | G1 | Booster T1 | Apollo | TALOS | 판정 |
|---|---|---|---|---|---|---|
| G3-1 질의 비용 | p50 ≤ 50 µs, p99 ≤ 200 µs | 1.8/1.8 µs, p99 15.7/16.7 µs | 1.2/1.2, p99 7.7/7.7 | 1.0/1.0, p99 5.2/5.4 | 0.9/1.0, p99 3.9/4.7 (arm_2 포함), 0.9/0.9, 3.4/3.5 (제외) | **통과** (확인함) |
| G3-2 프레임 비용 (양팔 1회 훑기, Python 루프, mj_kinematics 포함) | G1 p95 ≤ 3 ms, Apollo p95 ≤ 10 ms | p95 0.38/0.42 ms (96쌍) | p95 0.046/0.045 ms (20쌍) | p95 1.06/1.14 ms (672쌍) | p95 0.57/0.67 ms (416쌍) | **통과** (확인함) |
| G3-3 기울기 | 간격 0–50 mm 표본의 95 %에서 cos ≥ 0.95 | 70.1 % (n=184, argmin) / 61.0 % (n=300, separated) | 73.0 % (n=300) | argmin: 0–50 mm 표본 0개(최근접이 항상 침투 중인 어깨 껍질), separated: 42.3 % (n=300) | 72.3 % (n=296) / 68.3 % (n=268, arm_2 제외) | **실패** (확인함). native 0.0 오염 제외 시 전부 100 % |
| G3-4 G1 일치 | 표본 99.9 %에서 캡슐 ≤ 메시 + 1 mm, (메시 − 캡슐) p95 보고 | 몸-쌍 단위 97.52 % (random), 99.53 % (eval). p95 37.9 / 40.7 mm. 자세 최소 단위 50.0 % / 91.7 %, p95 26.9 / 29.8 mm | 99.60 % / 99.17 %, p95 47.3 / 41.6 mm | 95.24 % / 97.08 %, p95 42.1 / 44.0 mm | 캡슐 없음 | **실패** (확인함). 원인은 §4: G1·T1은 전부 껍질 인공물, Apollo는 문서화된 어깨 하우징 절단 |
| G3-5 TALOS 실용성 | rest와 safe_pose에서 팔-몸 최소 메시 거리 ≥ 15 mm | – | – | – | rest 13.13 mm, safe_pose 80.62 mm (arm_2 제외) / rest 8.65, safe_pose 4.69 mm (arm_2 포함) | **실패** (확인함) |
| 볼록 껍질 오차 (몸통·손) | 명세: 보고만 | 몸통 24 mm, logo_link 70 mm, 손 22–26 mm | Trunk 31 mm, hand link 32 mm | torso_link 83 mm, 손 ≤ 14 mm | torso_1 62 mm, 그리퍼 부품 23–40 mm | 보고 (§5) |

"rest"는 MJCF qpos0(모든 관절 0)이다. TALOS l/r_shoulder_roll의 범위가 0을 포함하지 않으므로(0.0087~2.87 rad) qpos0는 범위 밖 자세다(확인함: MJCF jnt_range). 명세의 "rest"가 다른 자세를 뜻하면 다시 재야 한다.

## 2. 측정 대상과 방법

### 2.1 모델과 geom (확인함)

| 로봇 | MJCF | 사용한 geom | 쌍 수 (geom / 몸-쌍) | 캡슐 쌍 |
|---|---|---|---|---|
| G1 | `models/g1/g1_upperbody.xml` | exporter와 같은 규칙: group 3 충돌 메시 + 고무 손(시각 메시, `extra_meshes`) + group 3 실린더 | 96 / 53 (팔-몸 48, 팔-팔 36, 같은 팔 12) | 17 696 |
| Booster T1 | `models/booster_t1/booster_t1_upperbody.xml` | **시각 메시** 8개(MJCF 충돌 geom은 상자·구·실린더 원형뿐, exporter도 시각 메시에 맞춤) | 20 / 20 | 43 483 |
| Apollo | `models/apollo/apollo_upperbody.xml` | **시각 메시** 48개(MJCF 충돌 geom 캡슐·상자는 contype 0이고 exporter가 안 씀) | 672 / 93 | 356 369 |
| TALOS | `models/talos/talos_upperbody.xml` | group 3 충돌 메시 35 + 실린더 4 (캡슐 모델 없음). arm_*_1(torso_2와 exclude된 어깨 피치 링크)은 제외. arm_*_2(어깨 롤 링크)는 포함/제외 두 변형 | 416 / 299 (포함), 375 / 264 (제외) | – |

- geom 선택은 `tools/models/export_collision_model.py`의 `SPECS`·label 규칙을 그대로 가져다 써서 캡슐이 덮는 부품과 같은 부품을 비교한다.
- 시각 전용 메시(contype=conaffinity=0)는 MuJoCo 컴파일러가 볼록 껍질 그래프를 만들지 않는다(확인함: `mesh_graphadr = -1`). 도구는 메모리 안 `MjSpec` 사본에서 선택된 geom에만 contype/conaffinity=1을 주고 다시 컴파일한다. 파일은 건드리지 않는다. geom id 불변과 모든 선택 메시의 껍질 존재를 실행 시 검사한다.
- 캡슐 FK와 MuJoCo FK 일치: 50자세 최대 몸체 위치 오차 G1 3.8e-16 m, T1 4.9e-16 m, Apollo 4.6e-16 m (확인함).
- 비교 단위: 몸-쌍(예: `right_elbow_link|torso_link`)마다 캡슐 최소 간격(`CollisionModel.pair_clearance`, broad phase 끔)과 메시 최소 거리를 비교. "자세 최소"는 공통 몸-쌍 전체의 최소끼리 비교.
- ubp·upperbody_sim은 도구가 거부한다(동결).

### 2.2 시간 측정
- 질의당: `mj_geomDistance(m, d, g1, g2, distmax=0.1, fromto)` 한 번을 `perf_counter_ns`로 감쌈(Python 호출 비용 포함, 타이머 자체 ≈0.1 µs).
- 프레임당: `mj_kinematics` + 쌍 전체 Python 루프(fromto 버퍼 포함). numpy 경계구 사전 필터(geom_rbound, distmax 안 쌍만 질의) 변형도 함께 쟀다: G1 p95 0.38→0.38 ms, Apollo 1.06→0.50 ms, TALOS 0.57→0.24 ms.
- 0.0 대체(libccd 재질의) 비용은 시간 측정에 들어 있지 않다.

### 2.3 기울기
fromto 최근접점 두 개에서 `mj_jac`(mj_comPos 후) 점 야코비안을 구해 `∂d/∂q = nᵀ(J_to − J_from)`, `n = (to − from)/d`. 이 부호 규약은 침투(d<0)에서도 성립함을 단위 테스트(구-구 해석해, 분리·침투 양쪽)로 확인했다. 기울기 측정 중에만 `ccd_tolerance=1e-10`, `ccd_iterations=500`, 중앙 차분 h=1e-4 rad.
팔마다 최근접 쌍(argmin) 또는 거리 ≥ 0 중 최근접 쌍(separated, Apollo용)을 고르고 같은 쌍의 거리로 FD를 낸다. 평가 자세 → 무작위 자세 순으로 최대 300개.

## 3. 실행 명령과 원시 출력

호스트: Windows 11 Home build 26300 (`platform` 문자열은 Windows-10-10.0.26300), Intel64 Family 6 Model 183, 논리 CPU 32, Python 3.11.9, mujoco 3.9.0, numpy 2.4.6, `OPENBLAS_NUM_THREADS=1`. 측정 시점 HEAD `9089d95`(작업 트리에 다른 에이전트 변경 있음). 모든 실행은 `heavy.lock` 뮤텍스 + 1500 MB 감시(`runwatch.py`) 아래에서 했다. 최대 작업 집합 Apollo 875 MB.

공통: `python tools/collision/probe_mesh_distance.py --robot <r> --n 1000 --seed 0 --out <dir> --eval-frames <A> <B> --eval-max 300`

| 출력 폴더 (스크래치패드 `wp3m/run/`) | 로봇 | 추가 인자 | 보고서에서 쓴 항목 |
|---|---|---|---|
| `g1_a` | g1 | `--parts timing,ccdcheck,agree,grad --repeats 2 --grad-max 300` | 시간, ccdcheck, 기울기(argmin) |
| `g1_b` | g1 | `--parts verify,hull --verify-max 150` | 검증, 껍질 |
| `g1_d` | g1 | `--parts agree` | 일치(distmax 10) |
| `g1_e` | g1 | `--parts grad --grad-max 300 --grad-mode separated` | 기울기(separated) |
| `t1` | booster_t1 | 전체 기본 parts, `--repeats 2 --grad-max 300 --verify-max 150` | 시간, ccdcheck, 검증, 기울기, 껍질 |
| `t1_b` | booster_t1 | `--parts agree` | 일치(distmax 10) |
| `apollo_a` | apollo | `--parts timing,ccdcheck,grad --repeats 2 --grad-max 300` | 시간, ccdcheck, 기울기(argmin) |
| `apollo_c` | apollo | `--parts agree` | 일치 |
| `apollo_f` | apollo | `--parts grad --grad-max 300 --grad-mode separated` | 기울기(separated) |
| `apollo_g` | apollo | `--parts verify --verify-max 30` | 검증 |
| `apollo_h` | apollo | `--n 10 --parts hull --hull-spacing 0.010,0.006` | 껍질(거친 해상도) |
| `talos` | talos | `--parts timing,ccdcheck,agree,grad,hull --repeats 2 --grad-max 300` | arm_2 포함: 시간, 기울기, 껍질 |
| `talos_b` | talos | 위와 같고 `--exclude-bodies arm_left_2_link arm_right_2_link`, hull 없음 | arm_2 제외: 시간, 기울기 |
| `talos_c` / `talos_d` | talos | `--parts agree` / `--parts agree,hull` + exclude | G3-5, 분포 |

평가 자세 A/B (스크래치패드 `eval4/out/<run>/frames.jsonl`, `numik.filtered`의 cmd 프레임, 균등 300개 추출. 손목은 Mode N에서 명령되지 않아 qpos0):
G1·T1은 **회피 끈** 실행(`*_noavoid_wt_sofie`, `*_noavoid_nsl_anthem`), Apollo·TALOS는 회피 켠 실행만 있음(`apollo_wt_sofie`, `apollo_nsl_anthem`, `talos_wt_sofie`, `talos_nsl_anthem`).
각 폴더에 `<robot>_summary.json`(호스트·모델 sha256·명령줄 포함)과 CSV(`_agree_random.csv`, `_agree_eval.csv`, `_grad.csv`)가 있다. 스크래치패드는 정리될 수 있으니 보존이 필요하면 옮겨야 한다.

`g1_a`·`t1`·`talos`·`talos_b`·`apollo_a`는 일치 계산 상한 distmax=1.0으로 돌았고, 그 상한이 1 m 넘게 떨어진 Apollo 손목 쌍을 1.0으로 잘라 가짜 불일치를 만들었다. 그래서 일치(G3-4) 수치는 distmax=10으로 다시 돈 `g1_d`·`t1_b`·`apollo_c`·`talos_c/d`만 쓴다. 0.1 m 이하 검증·기울기·시간 수치는 이 상한과 무관하다.

## 4. 결과 상세

### 4.1 native CCD의 0.0 반환 (명세에 없는 결함, 확인함)

`mj_geomDistance`(3.9.0 기본 native CCD)가 떨어져 있는 메시-메시 쌍에 정확히 0.0을 돌려준다.

| 로봇 | 무작위 1000자세 원시 0.0 (질의 수) | 전체 실행 0.0 비율 | 그중 libccd > 1 mm (분리 증명) |
|---|---|---|---|
| G1 | 399 / 96 000 (두 반복 동일, 결정적) | 0.71 % | 4333 / 4552 |
| T1 | 63 / 20 000 | 1.49 % | 1788 / 1816 |
| Apollo | 446 / 672 000 | 0.11 % | 4181 / 4329 |
| TALOS | 307 / 416 000 (arm_2 포함) | 0.18 % | 5297 / 5680 |

- 정확도 검사(ccdcheck, 50자세): 0이 아닌 native 값은 자기 fromto 방향의 지지 간격(인증된 하한)과 p99 1e-6 mm 이내로 같다 → native는 0.0이 아닐 때 정확하다. libccd(`mjDSBL_NATIVECCD`)는 같은 하한보다 p50 0.3–5.0 mm, 최대 50.7 mm **작게**(보수적으로) 나온다.
- 예: G1 qpos0 `torso_link`↔`right_elbow_link`: native 0.00 mm (distmax 0.05/0.1/1/10 모두), 인증 하한 25.37 mm, 정점 상한 48.55 mm. TALOS safe_pose `torso_2`↔`arm_left_2`: native 0.00 mm, 정점 상한 53.56 mm.
- 원인: **모름**. 강제 껍질 메시뿐 아니라 TALOS의 원래 충돌 메시에서도 나오므로 도구의 contype 변경 탓은 아니다(확인함). `ccd_iterations` 35→10000, `ccd_tolerance` 1e-6→1e-10으로도 같은 쌍이 0.0이다.
- 도구는 0.0을 세고 libccd 값으로 대체한다(일치·기울기·고정 자세). libccd 대체값은 distmax에 따라 달라졌다(G1 qpos0 위 쌍: distmax 1.0에서 35.49 mm, 10에서 20.54 mm — 후자는 인증 하한 25.37 mm 아래). 그래서 고정 자세 수치 일부는 ±수 mm 불확실하다(TALOS safe_pose arm_2 쌍 8.44 vs 4.69 mm가 그 예).
- 백스톱 영향(추정): 0.0은 −5 mm 허용치 위라 홀드를 만들지는 않지만, 회피 여유 15 mm 판단과 "새로 가까워짐" 판단에는 가짜 신호가 된다.

### 4.2 G3-3 기울기

| 로봇 (모드) | 0–50 mm 표본 | cos ≥ 0.95 | 실패 중 FD가 0.0을 만남 | 0.0 오염 제외 시 | 침투 0~−20 mm 표본 |
|---|---|---|---|---|---|
| G1 (argmin) | 184 | 70.1 % | 55 / 55 | 100 % | 116개, 99.1 % (실패 1개도 0.0 오염) |
| G1 (separated) | 300 | 61.0 % | 117 / 117 | 100 % | – |
| T1 (argmin) | 300 | 73.0 % | 81 / 81 | 100 % | 0개 |
| Apollo (argmin) | 0 | – | – | – | 300개, 100 % |
| Apollo (separated) | 300 | 42.3 % | 173 / 173 | 100 % | – |
| TALOS arm_2 포함 | 296 | 72.3 % | 82 / 82 | 100 % | 5개, 40 % (실패 3개 모두 0.0 오염) |
| TALOS arm_2 제외 | 268 | 68.3 % | 85 / 85 | 100 % | 32개, 90.6 % (실패 3개 모두 0.0 오염) |

- 0.0 오염이 없는 표본의 상대오차 p50은 1e-8~1e-7 수준이다. 면·모서리 전환, 비볼록 메시(어차피 껍질로 계산됨), 침투 쌍 자체로 깨진 표본은 **관측되지 않았다**. 깨지는 곳은 오직 0.0 반환이다.
- 근접 쌍일수록 0.0이 잦다: FD 24회 탐침 중 한 번 이상 0.0을 만난 표본이 G1 30 %, Apollo(separated) 58 %.
- Apollo argmin: 팔마다 최근접 쌍이 언제나 어깨 하우징 껍질↔몸통(−7~−14 mm 침투)이라 0–50 mm 분리 표본이 없다.

### 4.3 G3-4 일치와 위험 방향

| 로봇 / 집합 | 몸-쌍 표본 | 캡슐 ≤ 메시+1 mm | 메시−캡슐 p5 / p50 / p95 (mm) | 캡슐 통과(≥−5)·메시 침투(<−5) | 캡슐 ≥15·메시 <0 | 캡슐 홀드(<−5)·메시 ≥0 |
|---|---|---|---|---|---|---|
| G1 random | 53 000 | 97.52 % | 10.7 / 23.8 / 37.9 | 7 | 0 | 862 |
| G1 eval | 15 900 | 99.53 % | 13.8 / 25.2 / 40.7 | 3 | 0 | 310 |
| T1 random | 20 000 | 99.60 % | 7.9 / 19.6 / 47.3 | 4 | 0 | 108 |
| T1 eval | 6 000 | 99.17 % | 6.8 / 17.4 / 41.6 | 0 | 0 | 11 |
| Apollo random | 93 000 | 95.24 % | −0.1 / 16.8 / 42.1 | 1353 | 770 | 343 |
| Apollo eval | 27 900 | 97.08 % | 2.5 / 19.6 / 44.0 | 601 | 580 | 0 |

위반이 실제 캡슐 누락인지 확인하려고, 위반 몸-쌍에서 **원래 메시 정점** 사이 최소 거리(실제 표면 거리의 상한)를 구했다(위험 범주 먼저, 그다음 차이 큰 순):

| 로봇 | 검사 / 후보 | 껍질 인공물 (정점 거리 ≥ 캡슐 − 1 mm) | 확실한 캡슐 누락 (정점 거리 + 1 mm < 캡슐) |
|---|---|---|---|
| G1 random | 150 / 1306 (위험 범주 7개 전부 포함) | 150 | 0 |
| G1 eval | 63 / 63 | 63 | 0 |
| T1 random | 58 / 58 | 58 | 0 |
| T1 eval | 35 / 35 | 35 | 0 |
| Apollo random | 30 / 2199 | 1 | 29 |
| Apollo eval | 30 / 701 | 0 | 30 |

- G1·T1: 검사한 위반은 모두 껍질이 실제 메시보다 튀어나와 생긴 것이다(예: G1 rand#589 `right_elbow|torso` 캡슐 3.3 mm, 껍질 −27.4 mm, 정점 35.6 mm). 검사한 범위에서 캡슐은 실제 메시를 덮는다. G1 random은 1306개 중 150개만 검사했다.
- Apollo: 누락 59건은 모두 `{l,r}_shoulder_fe_link|torso_link`이다(예: eval `apollo_wt_sofie#1306` 캡슐 26.3 mm, 정점 2.1 mm). 이것은 `config/self_collision.yaml`(26–29행)과 exporter `crop_ball`에 적힌 **의도된 어깨 하우징 절단**(65 mm 공 안 미모델)이고, 메시가 그것을 그대로 드러낸 것이다. 새 결함은 아니지만, 평가 재생 300자세 모두에서 하우징이 몸통에서 약 2 mm 이내라는 정량값은 이번에 처음 쟀다.
- 고정 자세: G1 qpos0 메시 7.81 mm vs 캡슐 −5.31 mm, safe_pose 25.92 vs 15.17 mm. T1 79.26 vs 66.58, 33.90 vs 22.37 mm. Apollo qpos0 껍질 −8.34 mm vs 캡슐 12.85 mm, safe_pose −10.11 vs 22.34 mm → 메시 백스톱(허용 5 mm)은 Apollo에서 시작 거부/영구 홀드가 된다(추정, 백스톱 로직으로 돌려 보지는 않음).

### 4.4 TALOS (캡슐 없음)

| 항목 | arm_2 포함 | arm_2 제외 |
|---|---|---|
| rest(qpos0) 최소 | 8.65 mm (`arm_right_2|torso_2`) | 13.13 mm (`arm_{l,r}_3|torso_2`) |
| safe_pose 최소 | 4.69 mm (`arm_left_2|torso_2`, 0.0→libccd 대체값, ±수 mm) | 80.62 mm |
| random 1000 최소 p5 / p50 / p95 | −91.3 / 9.0 / 15.0 mm | −91.3 / 106.0 / 188.2 mm |
| eval 300 최소 p5 / p50 / p95 | −70.4 / 8.8 / 13.8 mm | −70.4 / 56.4 / 82.9 mm |
| 프레임 p95 | 0.57 / 0.67 ms | 0.50 / 0.53 ms |

- arm_2(어깨 롤 링크)는 모든 자세에서 torso_2와 약 8–16 mm라 포함하면 15 mm 여유를 영원히 못 맞춘다. 다른 로봇의 "몸통에 붙은 어깨 링크는 모델 안 함" 관례대로 빼면 rest만 13.13 mm로 기준에 1.9 mm 모자란다.
- TALOS 충돌 메시는 대부분 이미 볼록이다(팔 링크 껍질 오차 ≤ 1.6 mm, 측정 해상도 수준). 몸통 torso_1 62 mm, 그리퍼 motor 부품 40 mm는 비볼록.
- 평가 재생(회피 켬, 캡슐 없는 TALOS)에서도 자세 최소 p5 −70 mm로 실제 겹침이 있다 → 메시는 TALOS에서 적어도 "지표"로는 정보가 있다(0.0 처리 전제).

## 5. 볼록 껍질 오차 (offline, 상한)

껍질 표면 표본(기본 5 mm)에서 원 메시 표면 표본(기본 3 mm)까지 최근접 거리. 표본 간격 때문에 볼록 부품도 약 3–5 mm가 나오므로(G1 wrist_pitch 4.9 mm, TALOS 팔 1.5 mm) 그 아래는 해상도 이하다. Apollo는 10/6 mm 간격이라 해상도 약 6–10 mm.

| 로봇 | 부품 | 최대 / p95 (mm) |
|---|---|---|
| G1 | torso_link | 23.9 / 7.1 |
| G1 | logo_link (torso 라벨) | 69.9 / 58.9 |
| G1 | wrist_yaw_link, rubber_hand | 22.0 / 17.9, 26.3 / 18.5 |
| T1 | Trunk | 30.5 / 9.1 |
| T1 | hand_link (forearm 라벨) | 32.3 / 13.5 |
| Apollo | torso_link | 82.9 / 38.8 |
| Apollo | wrist_pitch_link, 손가락 등 | ≤ 14.2 / ≤ 4.0 |
| TALOS | torso_1 | 62.2 / 21.8 |
| TALOS | gripper motor_double / motor_single | 40.1 / 32.4, 40.0 / 32.5 |

## 6. 명세 WP3 가정과 다른 점

1. **"mj_geomDistance는 가장 작은 부호 거리를 돌려준다"** (§1 배경): 3.9.0 native CCD는 메시 쌍에서 0.11–1.5 % 확률로 떨어진 쌍에 0.0을 준다(§4.1). libccd 대체는 보수적이지만 수 mm–50 mm 부정확하다.
2. **G3-4 전제 "캡슐 간격 ≤ 메시 거리"**: 실제 메시에 대해서는 G1·T1에서 검사 범위 안 위반 0이었지만, MuJoCo가 재는 것은 껍질 거리라 이 기준은 볼록 분해 없이 통과할 수 없다(G1 몸-쌍 97.5 %). 명세가 "볼록 껍질 오차"를 별도 항목으로 둔 것과 맞지만, G3-4 판정 대상이 껍질인지 원 메시인지 명세에 정해야 한다.
3. **설계 후보 C의 "백스톱은 메시"**: Apollo는 rest·safe_pose에서 이미 껍질 침투 −8~−10 mm다. 백스톱 쪽에도 볼록 분해(후보 B) 또는 하우징 처리 결정이 먼저 필요하다.
4. **TALOS "메시로 즉시 가능"**(후보 A 장점): G3-5 실패. 어깨 롤 링크 처리(제외/포함) 결정과 rest 여유 1.9 mm 부족이 남는다.
5. 비용 쪽 가정(Python 호출 비용이 병목)은 맞지 않았다: Apollo 672쌍 전체 훑기 p95 ≈ 1.1 ms로 현재 캡슐 `avoid_arms` 평균 407 ms(명세 인용, 이번에 다시 재지 않음)와 비교도 안 되게 작다. 단 회피 1회는 여러 반복·FD 없는 행 계산을 포함하므로 회피 전체 비용은 측정하지 않았다.

## 7. 측정하지 않은 것

- 회피 전체(`avoid_arms` 상당) 비용과 A3-3: 메시 백엔드가 없어 측정 안 함.
- 벡터화/배치 경로: MuJoCo Python에 배치 `mj_geomDistance`가 없다(추정, 바인딩 목록 미확인). numpy 경계구 사전 필터만 쟀다(§2.2).
- 0.0 반환의 근본 원인과 MuJoCo 다른 버전 비교: 모름, 안 함.
- G1 random 위반 1306건 중 1156건은 정점 검사 안 함(시간 제한). Apollo는 2900건 중 60건만.
- 정점 검사는 원 메시 정점끼리 거리라 표면 사이 진짜 거리의 상한이다. 침투 여부(정점이 상대 메시 안에 있는지)는 판정하지 않았다.
- 볼록 분해(CoACD/V-HACD) 후 재측정: 범위 밖.
- 목표 PC 시간, 부하 없는 상태 시간: 측정 안 함. 위 시간은 부하 상태 2회 반복값이다.

## 8. 재현

- 도구: `tools/collision/probe_mesh_distance.py` (`--help`). 시험: `tests/test_probe_mesh_distance.py` (16개, 합성 구·캡슐·상자·큐브 메시, 로봇 모델 안 읽음).
  `python -m pytest -p no:cacheprovider tests/test_probe_mesh_distance.py` → 16 passed (2026-12-10 05:12, 확인함).
- 명령은 §3. 결정적 요소: 시드 0 표본, 평가 자세 균등 추출, native 0.0 위치(두 반복에서 같은 개수). 시간 값은 부하에 따라 변한다.
