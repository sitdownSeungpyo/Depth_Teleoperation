# 확장 개발 명세서 (EXTENSION_SPEC)

- 대상 저장소: `Depth_Teleoperation`, 브랜치 `develop`, 기준 커밋 `8394f14`
- 작성일: 2026-12-09, 개정: 2026-12-10(소유자 결정 반영, 아래 변경 이력)
- 상태: **소유자가 나머지 내용을 "작업하면서 개선"하는 조건으로 수용함(2026-12-10).** 코드 변경 없음. 이 문서의 모든 임계값은 **제안값**이며 측정으로 확정한다.
- 표기 규칙
  - **확인함**: 이 문서를 쓰면서 해당 파일을 열어 읽었다. 경로와 줄 번호를 단다.
  - **추정**: 읽지 않았거나 간접 근거만 있다.
  - **미확인**: 확인을 시도했지만 실패했거나 근거가 없다.
  - **제안값**: 측정 전에 정한 임계값이나 설정값이다.
- 검증 수준 원칙: 이 문서에 나오는 모든 결과는 "호스트/시뮬 검증"까지만 계획한다. 실모터·실로봇 검증은 별도 게이트(§6, WP5-S4)를 거치고, 메인 세션에서 소유자 승인으로만 진행한다.

## 변경 이력

### 2026-12-10 소유자 결정 반영

1. **카메라는 RealSense에 고정하지 않는다.** 일반 웹캠(RGB만, 깊이 없음)도 동작해야 한다. 현재 저장소 지원 상태를 §2.7에 적었고, 신규 작업 항목 **WP6 카메라 소스 추상화(RealSense / 웹캠 / 영상 파일)**를 P0 앞쪽에 넣었다(§4 WP6, §5). WP1 녹화기는 깊이를 선택 항목으로 바꿨다.
2. **ubp는 동결한다.** 소유자가 다음 요청 전까지 ubp 작업은 없다(소유자 사유: URDF가 불완전하고 로봇이 제대로 제어된 적이 없다). ubp 작업이 필요한 항목은 삭제하거나 "보류 (소유자 지시)"로 표시했고, 어느 ubp 배선이 맞는지의 질문(옛 Q12)도 보류로 옮겼다. 하드웨어 핀·ID 사실은 현재 상태 설명으로만 남겼다. 그래서 **실하드웨어 시험은 ubp가 아닌 경로(DrLabs + Dynamixel 벤치 모터)가 필요하다.**
3. **DrLabs_Framework는 이제 수정할 수 있다.** WP5를 목표·순서·합격 확인 수준으로 다시 썼다: (a) 이 Windows PC에서 프레임워크(시뮬 모터 + DDS)로 시뮬 제어가 되는지 먼저 확인하고 안 되면 디버그·수정, (b) 프레임워크 개선(통신 안전, 제어 안전, 실시간성, 제어 정확도, 토크·전류 제어 같은 새 제어 모드), (c) 실하드웨어는 당분간 Dynamixel만, 시뮬은 가능한 한 많은 참조 로봇, (d) 실모터 단계는 메인 세션에서 소유자 승인과 함께 단계적으로.
4. 나머지 명세는 소유자가 "작업하면서 개선"하기로 수용했다. §5 작업 순서와 §7 미해결 질문을 위 결정과 맞췄다(답이 난 질문 삭제, 번호 재부여).
5. 프로젝트 이름이 바뀔 예정이다(이름 미정). 이 문서에서는 아무것도 바꾸지 않았다(§7 마지막 줄).

---

## 1. 목적, 범위, 비범위

### 1.1 제품 포지셔닝

이 저장소는 지금 "카메라 한 대로 휴머노이드 상체를 원격 조작하고, 자기충돌·안전 로직을 제어 경로 안에 넣은 스택"이다(현재 라이브 입력은 RealSense D435i뿐이다. 목표는 일반 웹캠도 쓰는 것이다, §2.7, WP6). 다음 단계는 **조작 결과를 학습 데이터와 비교 가능한 수치로 남기는 도구**로 넓히는 것이다.

- 같은 조작 입력으로 여러 로봇의 리타게팅 품질을 비교하는 벤치마크를 만든다.
- 조작 세션을 표준 형식(LeRobot)의 시연 데이터로 내보낸다.
- 실기 구동은 별도 Rust 모터 프레임워크(DrLabs)에 맡긴다. DrLabs는 이제 수정 대상이다(WP5).
- 이 저장소의 강점은 안전 로직을 끝까지 유지하는 것이다. 확장은 그 강점을 깎지 않는 방향으로만 한다.

### 1.2 범위 (이번 명세가 다루는 것)

| WP | 내용 | 결과물 |
|---|---|---|
| WP0 | 로봇 레지스트리와 등록 검사 도구(전제 작업) | 레지스트리 파일, 검사 스크립트 |
| WP6 | 카메라 소스 추상화(RealSense / 웹캠 / 영상 파일). 순서상 WP1·WP2보다 앞 | 카메라 소스 인터페이스, 웹캠·영상 파일 소스 |
| WP1 | 시연 데이터 녹화기와 LeRobot 내보내기(깊이는 선택) | 원시 에피소드 저장소, 오프라인 변환기 |
| WP2 | 로봇 간 리타게팅 벤치마크 | 지표 추가, 교차 로봇 결과표 생성기 |
| WP3 | 충돌 모델 병목 해소(측정 → 판정 → 설계) | 측정 도구와 보고서, 조건부 백엔드 추상화 |
| WP4 | 그리퍼(단계 a), 손가락 리타게팅(단계 b, 선택) | 그리퍼 채널, 시뮬 그리퍼 모델 |
| WP5 | DrLabs 연동과 프레임워크 개선(시뮬 제어 확인 → 개선 → 퍼블리셔 → 단계적 실모터) | 시뮬 제어 확인 기록, 프레임워크 개선, `drlabs` 퍼블리셔 |

### 1.3 비범위 (하지 않는 것)

- 학습 자체(정책 학습, 추론 배포). 데이터 형식과 품질까지만 다룬다.
- **ubp 관련 모든 작업: 보류 (소유자 지시, 2026-12-10).** 소유자가 다시 요청하기 전까지 ubp 작업은 하지 않는다. 이유(소유자): URDF가 불완전하고 로봇이 제대로 제어된 적이 없다. 보류 대상: ubp 캡슐 재적합, ubp 여유 거리 튜닝, ubp 기준 벤치마크, ubp 모델·URDF 변경, ubp 관절 매핑과 ID·보율 정리, ubp 실기 기동.
- 실모터는 메인 세션에서 소유자 승인으로, 단계적으로만 구동한다(WP5-S4). 실하드웨어 시험은 ubp가 아닌 경로(DrLabs + Dynamixel 벤치 모터)로 한다.
- 하체, 이동, 강화학습.
- 하드웨어 고정 해제(`HARDWARE_ROBOT_MODEL = "ubp"`, `core/teleop_step.py:68`). ubp 동결 중이므로 이 상수는 **그대로 둔다.** 대신 DrLabs 경유 벤치 시험이 이 고정과 어떻게 만나는지는 WP5 열린 항목이다(§4 WP5 6절). 어떤 WP도 이 고정을 설정으로 풀 수 있게 만들지 않는다.

---

## 2. 현재 상태 요약 (확인함)

### 2.1 파이프라인과 런타임

| 항목 | 사실 | 근거 |
|---|---|---|
| 단계 순서 | align → retarget(Mode A) 또는 수치 IK(Mode N) → 비유한값 검사 → 자기충돌 회피 → 필터 → `SafetyLayer.update` | `README.md:91-94`, `core/teleop_step.py:5,17` |
| 프레임 처리 결과 | `StepResult(stage, raw_targets, filtered, mean_confidence, smoothed, aligned, calibration_done)`. stage는 `align_err, no_body, calib, retarget_err, cmd, source_lost, nan_hold, no_arms` 중 하나 | `core/teleop_step.py:400-416` |
| 명령 형식 | `JointCommand(timestamp, positions: dict[str,float], velocities, source_frame_ts)`. 이름 키 방식이라 관절을 더 넣어도 형식이 깨지지 않는다 | `core/types.py:86-93` |
| 표준 관절 | `JOINT_NAMES_BY_PAPER_ID`(15개, torso_yaw 포함), `ARM_GROUPS`는 팔당 4관절 | `core/types.py:32-64` |
| 메인 루프 | 60 Hz 기본(`main.loop_rate_hz`). 트래커는 1슬롯 drop-oldest 큐를 거친다. `step.on_frame`이 `safety.update`를 부른다 | `app/main.py:481,530-580`, `config/default.yaml:117` |
| SafetyLayer 송신 | `_send_locked`가 **안전 잠금을 쥔 채로** `publisher.set_target`을 호출한다 | `core/safety.py:537-547,1425-1444` |
| 송신 자세 조회 | `sent_pose()`, `status()`(estopped, estop_reason, hold_latched, collision_held, arm_refused), `debug_state()`, `deadman_held()`, `hold_latched()` | `core/safety.py:729-799` |
| 피드백 계약 | SafetyLayer는 퍼블리셔의 `current_joint_state`, `on_estop`, `faulted`를 duck typing으로 찾는다 | `core/safety.py:875,1006,1455` |
| 퍼블리셔 기반 | `InterpolatingPublisherBase`. 100 Hz 선형 보간. `_emit` 예외 시 `faulted`, 워커 종료 | `publisher/base.py:46-220`, `config/publisher.yaml:4` |
| MuJoCo 상태 | `MuJoCoPublisher.current_joint_state()`는 `_sim_lock`을 잡고 qpos를 읽는다 | `publisher/mujoco_publisher.py:120-134` |
| Dynamixel 상태 | `current_joint_state()`는 Present Position을 **버스에서 읽는다**. 연속 실패는 `faulted`를 래치한다 | `publisher/dynamixel_publisher.py:215-233,662` |
| 하드웨어 고정 | `HARDWARE_ROBOT_MODEL = "ubp"`. mock 외의 비시뮬 종류는 모두 ubp로 해석한다. `SIM_PUBLISHERS = {"mock","mujoco","pybullet"}` | `core/teleop_step.py:68,320-360` |
| 충돌 모델 필수 규칙 | 비시뮬 퍼블리셔는 충돌 모델, `gate.tolerance_m ≤ 0.02`, 회피 활성, `max_iters ∈ [1,20]`을 요구한다(시작 거부) | `core/teleop_step.py:183-237`, `core/self_collision.py:77,82` |
| 시간 기준 | `SkeletonFrame.timestamp`는 호스트 `perf_counter`다. RealSense 하드웨어 타임스탬프는 쓰지 않는다 | `tracker/realsense_tracker.py:344-348` |
| 영상 접근 | `latest_color()`는 마지막 BGR 프레임을 주지만 해당 SkeletonFrame과 짝지어 주지 않는다. 깊이 프레임은 외부로 노출하지 않는다 | `tracker/realsense_tracker.py:265-267,339-342` |
| 하드웨어 고정과 ubp 동결 | `HARDWARE_ROBOT_MODEL = "ubp"` 고정은 코드에 남아 있다. 소유자 지시로 ubp 작업은 보류이므로 이 줄은 현재 상태 설명일 뿐 작업 대상이 아니다 | `core/teleop_step.py:68`, 변경 이력 |
| 카메라 설정 | 640×480 컬러·깊이, 30 fps. 라이브 카메라는 RealSense 한 종류뿐이다(상세 §2.7) | `config/tracker.yaml:5-7` |

### 2.2 녹화와 평가

| 항목 | 사실 | 근거 |
|---|---|---|
| `app/record.py` | SkeletonFrame(키포인트·신뢰도)만 JSONL로 쓴다 | `app/record.py:28-33,93-95` |
| `MockPublisher` | 보간 출력(timestamp, source_frame_ts, positions)을 JSONL로 쓴다 | `publisher/mock_publisher.py:31-44` |
| 평가 출력 | `run_eval.py`가 `metrics.json`, `report.md`, `frames.jsonl`을 쓴다 | `tools/eval_video/run_eval.py:1292-1295` |
| 게이트 | A1–A11(A8 INFO, A8b 포함). 자기충돌 지표는 게이트에 없다 | `tools/eval_video/metrics.py:34-63`, `tools/eval_video/CRITERIA.md:431-442` |
| 클립 | nsl_anthem(CC BY-SA 4.0), gsl_bicycle(CC0), wt_sofie(CC BY-SA 4.0), TUM 2종(CC BY 4.0). **sha256 필드는 없다** | `tools/eval_video/clips.json` |
| 로봇별 평가 설정 | `eval_g1/apollo/booster_t1/talos.yaml`. TALOS 등은 Mode N만 쓴다 | `tools/eval_video/eval_talos.yaml:3-8` |
| 의존성 | parquet·pyarrow·h5py·av 없음. Python `>=3.11,<3.12` | `pyproject.toml:9-41` |
| ffmpeg | 개발 PC의 PATH에 ffmpeg 없음 | 이번 세션 `Get-Command ffmpeg` 결과 |

### 2.3 자기충돌

| 항목 | 사실 | 근거 |
|---|---|---|
| 구현 | `core/self_collision.py`. 순수 numpy, 캡슐 전용(`CollisionModel`, `pair_clearance`, `body_point_jacobian`, `_ArmClearance`, `track_arm_clear`, `avoid_arms`, `gate_check`) | `core/self_collision.py` 정의 목록 |
| C++ 대응 | 같은 API(`gate_check`, `track_arm_clear`, `avoid_arms`)와 골든 생성기 `cpp/tools/golden/gen_golden.py`가 있다 | `cpp/include/itu/self_collision.hpp:59-264`, `cpp/README.md:56-71` |
| 등록 모델 | ubp, upperbody_sim, g1_upperbody, apollo_upperbody, booster_t1_upperbody. TALOS는 없음 | `config/self_collision.yaml:46-51` |
| 캡슐 수 | ubp 24, upperbody_sim 31, g1 266, booster_t1 425, apollo 1052 | 이번 세션에 JSON 직접 집계 |
| Apollo 비용 | `avoid_arms` 평균 407 ms(G1 48 ms), 충돌 목표, 호스트 Python 기준 | `models/apollo/README.md:108-110`, `README.md:319` |
| TALOS | 캡슐 적합 시제 p1–p8이 모두 기준 미달 | `models/talos/README.md:118-182` |
| 그룹 규칙 | `joint_group()`는 `r_`→right, `l_`→left, neck_yaw/head_pitch→head로 접두사만 보고 나눈다 | `core/self_collision.py:105-113` |
| ubp 형상 | 어깨 하우징은 35 mm 자리표시자 구다. 실기에서는 아무것도 보호하지 않는다고 명시되어 있다 | `config/self_collision.yaml:30-35` |
| 하드웨어 모델 출처 검사 | 하드웨어 퍼블리셔는 robot이 ubp가 아니거나 `source.sha256_lf`가 `models/ubp.xml`과 다르면 거부한다 | `config/self_collision.yaml:106-107` |

### 2.4 손

| 항목 | 사실 | 근거 |
|---|---|---|
| 손 백엔드 | MediaPipe HandLandmarker는 21점을 넘기지만 표준 키포인트 접미사는 4개(0 wrist, 5 index_mcp, 9 middle_mcp, 17 pinky_mcp)뿐이다 | `tracker/hand_backend.py:10-40` |
| 좌표 | 손목 기준 미터 단위 벡터, 이미지 정렬 축 | `tracker/hand_backend.py:44-47` |
| 그리퍼 | 명령 경로에 그리퍼나 손가락은 없다. TALOS 생성기는 그리퍼 관절을 제거했다("Mode N does not command the grippers") | `models/talos/README.md:44-45` |

### 2.5 DrLabs_Framework (2026-12-10부터 수정 가능. 아래 사실은 2026-12-09 읽기 시점, HEAD `8981284`)

| 항목 | 사실 | 근거 |
|---|---|---|
| 외부 접점 | CycloneDDS 토픽 `rt/<prefix>/lowcmd`, `lowstate`, `describe`. 기본 domain 0, prefix `drlabs` | `docs/RT.md:260-287` |
| QoS | lowcmd best effort keep last 4, lowstate best effort keep last 1, describe reliable transient local | `docs/RT.md:267-271` |
| LowCmd | `seq, flags(QUICK_STOP=1, FAULT_RESET=2), t_ns, n, MotorCmd[64]` | `tools/ros2/drlabs_msgs/msg/LowCmd.msg` |
| MotorCmd | `mode`(OFF 0, DRIVE 1, VELOCITY 2, TORQUE 3, HOLD 4, STAY_WITHIN 5, ZERO 6), `q`(rad), `dq`, `kp`, `kd`, `tau`. kp/kd는 이 버전에서 적용되지 않는다. Dynamixel은 DRIVE에서 dq와 tau를 적용하지 않는다 | `MotorCmd.msg`, `docs/RT.md:26-60` |
| LowState | `seq, cmd_seq, tick, t_ns, period_ns, deadline_miss, estop_code, estop, n, MotorState[64]`. MotorState는 `q, dq, tau, current, voltage, temp, fault, status, blocked`이고 미보고 값은 NaN | `LowState.msg`, `MotorState.msg`, `docs/RT.md:43-52` |
| 명령 타임아웃 | `api.cmd_timeout_ms` 기본 100. `on_cmd_timeout` 기본 `hold` | `README.md:458-464`, `docs/RT.md:154-157` |
| E-stop 정책 | `rt.on_estop` 기본 **`release`**(즉시 토크 OFF, 중력 부하 관절 낙하). 대안은 `hold`, `stop_then_release` | `docs/RT.md:137-153` |
| 링크 끊김 | 버스 끊김 시 stop 래치, 재연결 시 Dynamixel 전 서보 토크 OFF. 이후 FAULT_RESET과 명령이 와야 구동한다 | `docs/RT.md:90-108` |
| 추종 오차 트립 | 기본 0.5 rad, 0.25 s. **그리퍼는 0으로 꺼야 한다** | `docs/RT.md:120-135` |
| ubp 기술(보류, 현재 상태 설명만) | `configs/ubp.json`: 16관절(`l_sh_p … r_wrist_p, l_gripper, r_gripper, head_p, head_y`), Dynamixel, 3 Mbaud, `rate_hz` **10**, `api`·`rt` 절 없음(기본값 사용), 관절 속도 한계 1.5 rad/s, 그리퍼 XL330 | `configs/ubp.json` |
| 시뮬 | `driver: "sim"`, `transport: "sim"`. 2 kHz 물리, 중력 부하 모델 없음(추정: README에 점성 마찰·토크 제한만 있음) | `README.md:366-379`, `configs/sim26.json` |
| Python 클라이언트 | `tools/drlabs_client`. `cyclonedds` 패키지가 필요하다. README는 "Client keeps the last command fresh"라고 하지만 `client.py`에 백그라운드 keepalive 스레드는 없다. 갱신은 `motion.py`의 `move_to` 루프에서만 한다 | `tools/drlabs_client/README.md`, `client.py:100-131`, `motion.py:132-136` |
| Windows DDS | README 측정 절에는 "CycloneDDS does not build on the Windows bench PC"라고 되어 있고, 요구사항 절(2026-11-08)에는 Windows 빌드 절차가 있다. 서로 어긋난다. Python `cyclonedds` 설치도 "could not be installed"로 미검증 | `README.md:505-508,288-290,591-602` |
| Dynamixel 드라이버 | DrLabs README 기준 모드는 stop, query, position(extended), velocity, torque, hold. 프로필에 `xl330`, `xl430` 등이 있다. `current_limit_ma`(Goal Current)와 `pwm_limit`은 선택 옵션이다. 토크 상수는 없어서 Nm 값은 만들지 않는다. 단, 위 MotorCmd 줄("Dynamixel은 DRIVE에서 dq와 tau를 적용하지 않는다")과 README의 torque 모드가 `drlabs rt` 경로에서 어떻게 이어지는지는 미확인 | `C:\drlabs_framework\DrLabs_Framework\README.md:312-329` |
| 벤치 모터(소유자 진술) | XL430과 XL330 6개가 PC에 연결되어 있다. XL430 개수는 아직 모른다. DrLabs 쪽 벤치 기술 파일 후보: `configs/single_xl330.json`, `bench_u2d2_14.json`(내용은 열지 않음, 미확인) | 소유자 지시, `configs/` 목록 |

### 2.6 조사 결과 중 바로잡은 것

| 조사 결과 | 실제 | 근거 |
|---|---|---|
| "Apollo 0.3–0.65 s/frame" | 저장소 기록은 `avoid_arms` **평균 407 ms**(충돌 목표)다. 0.3–0.65 범위는 저장소 문서에서 찾지 못했다(미확인) | `models/apollo/README.md:108-110` |
| "mesh backend has no analytic gradient" | 형상에 대한 해석적 미분은 없다. 다만 `mj_geomDistance`가 주는 최근접점 쌍(`fromto`)과 점 야코비안으로 1차 기울기를 만드는 표준 방법은 쓸 수 있다. 품질은 측정해야 한다(WP3-M) | MuJoCo `mujoco.h` 선언 |
| DrLabs `ubp.json` 관련 | 조사에는 빠졌지만, DrLabs ubp에는 **그리퍼 2축이 이미 있다**. 또 이 저장소 `config/publisher.yaml`의 Dynamixel ID 배치와 **맞지 않는다**(아래 표). 둘 중 하나는 실기와 다르다. **ubp 동결로 이 불일치는 해소하지 않는다(보류, 소유자 지시)** | 두 파일 대조 |
| "Python client keeps command fresh" | keepalive 스레드는 없다(위 표) | `client.py` |

ID와 범위 대조(**보류 항목의 현재 상태 기록**. 확인함; 어느 쪽이 실기인지는 미확인):

| 관절 | 이 저장소 `config/publisher.yaml` | DrLabs `configs/ubp.json` |
|---|---|---|
| 오른 어깨 pitch | `r_shoulder_pitch` id 1 | `r_sh_p` id 2 |
| 왼 어깨 pitch | `l_shoulder_pitch` id 2 | `l_sh_p` id 1 |
| 팔뚝 비틀림 | `r_wrist_yaw` id 9, `l_wrist_yaw` id 10 | `l_elb_y` id 9, `r_elb_y` id 10 |
| 목/머리 | `neck_yaw` 13, `head_pitch` 14 | `head_p` 15, `head_y` 16 |
| 그리퍼 | 없음 | `l_gripper` 13, `r_gripper` 14 |
| 보율 | 1 000 000 | 3 000 000 |
| 팔꿈치 범위 | `r_elbow` 0.0 … 2.79 | `r_elb_p` −1.881 … 0.25 |

두 파일 모두 방향과 영점이 검증되지 않았다(`publisher.yaml:64-65` `validated: false`). ubp 작업이 재개될 때까지 이 표는 참고용이며, 어느 배선이 맞는지 정하는 작업은 하지 않는다. 벤치 모터 시험은 ubp 관절 이름 매핑을 쓰지 않는다(WP5).

### 2.7 카메라 입력 현재 상태 (확인함, 2026-12-10)

결론: **라이브 입력은 RealSense(컬러+깊이) 전용이다.** 일반 웹캠으로 라이브 구동하는 경로는 코드에 없다. 영상 파일(RGB만)은 오프라인 평가 도구에서만 읽는다. 단, MediaPipe 월드 랜드마크 경로는 깊이를 쓰지 않으므로 RGB만으로 동작하는 부분이 이미 있다.

| 항목 | 사실 | 근거 |
|---|---|---|
| 앱의 트래커 선택 | `--tracker`는 `mock`(JSONL 재생)과 `realsense` 두 가지뿐이다. 웹캠·영상 파일 선택지는 없다 | `app/main.py:657`, `app/main.py:249-276` |
| 설정의 트래커 종류 | `type: realsense  # or: mock` | `config/default.yaml:7`, `config/tracker.yaml:3` |
| 라이브 카메라 코드 | 컬러와 깊이 스트림을 **무조건 둘 다** 연다. D435i IMU(가속도계)는 `enable_imu`일 때 추가로 연다 | `tracker/realsense_tracker.py:136-153` |
| 깊이 필수 | 정렬된 프레임에 깊이가 없으면 그 프레임을 버린다(`return None`). 그래서 깊이 없는 카메라는 이 클래스로 구동할 수 없다 | `tracker/realsense_tracker.py:333-337` |
| 필수 의존성 | `pyrealsense2>=2.55,<3`이 필수 의존성이다. 미설치면 `RealSenseUnavailableError` | `pyproject.toml:11`, `tracker/realsense_tracker.py:39-50` |
| 웹캠 캡처 | `app/`·`tracker/`·`core/`에 `cv2.VideoCapture`가 없다. `VideoCapture`는 `tools/eval_video/run_eval.py`에만 있다 | 위 경로 grep 결과, `tools/eval_video/run_eval.py:86,1239` |
| 영상 파일 입력(오프라인) | `run_eval.py --video`가 파일을 읽어 RGB 프레임을 만든다. `FrameSource`는 영상이면 깊이를 `None`으로 준다. RGB-D 폴더(`--rgbd-dir`, TUM 형식)도 받는다 | `tools/eval_video/run_eval.py:80-127,1174-1243` |
| 공개 클립 | `clips.json`의 영상 3개는 `video.webm`(RGB만), TUM 2개는 RGB-D(`rgbd_preset`) | `tools/eval_video/clips.json:3,28,37,46-47` |
| MediaPipe + 월드 랜드마크 | `use_world_landmarks=True`이면 3D 키포인트를 모델의 `pose_world_landmarks`(엉덩이 중심, 미터)에서 가져온다. 이 분기에서 **깊이를 읽지 않는다** | `tracker/body_backend.py:117-119,301-304` |
| 설정 기본값 | `use_world_landmarks: true`이지만 `body_backend: rtmpose`다. RTMPose는 2D만 내므로 월드 랜드마크 설정을 무시하고 항상 깊이 역투영을 쓴다 | `config/tracker.yaml:31,43,76-77`, `app/main.py:203-204`, `README.md:415` |
| MediaPipe 깊이 경로 | 월드 랜드마크를 못 얻은 키포인트는 깊이가 없으면 0 벡터, 신뢰도 0이 된다 | `tracker/body_backend.py:306-310` |
| RGB만으로 RTMPose | 오프라인 평가에서 `--rtmpose-const-depth`는 **합성 상수 깊이**다. 실제 3D가 아니다 | `tools/eval_video/run_eval.py:1187,235-241` |
| 손 백엔드 | 입력은 RGB와 손목 이미지 좌표뿐이다(깊이 인자 없음). 출력은 손목 기준 미터 벡터 | `tracker/realsense_tracker.py:407-409`, `tracker/hand_backend.py:44-47` |
| 중력(수직) 기준 | IMU가 없거나 워밍업 전이면 `config`의 고정 `gravity_up`을 쓴다. 웹캠에는 IMU가 없으므로 항상 고정값이다 | `core/aligner.py:120-134`, `config/tracker.yaml:37` |
| 평가 경로의 깊이 없는 실행 | 영상(깊이 없음) + MediaPipe(`body_kind != pixel2d`)면 TeleopStep까지 돈다 | `tools/eval_video/run_eval.py:1271` |
| 사이드카 경로 | `run_eval.py`는 `itu_sidecar.pipeline.build_engine`으로 RGB 프레임을 추론한다. C++ 앱 사이드카의 실시간 카메라 입력 경로는 열어보지 않았다 | `tools/eval_video/run_eval.py:202-208`, 미확인 |
| 라이브 검증 | README가 "라이브 RealSense 입력은 이 작업 세션에서 검증하지 않았다"고 적는다 | `README.md:145` |
| 기타 RealSense 전용 도구 | `app/check_camera.py`, `app/viz_camera.py`, `app/debug_imu.py`가 `pyrealsense2`를 직접 import한다 | 각 파일의 import 줄(`check_camera.py:45`, `viz_camera.py:89`, `debug_imu.py:38`) |

미확인: `config/default.yaml`과 `config/tracker.yaml`이 합쳐지는 방식(기본 설정 병합 규칙), MediaPipe 월드 랜드마크가 리타게팅 정확도에 충분한지(팔 방향은 얻지만 카메라 기준 절대 위치는 없음. 리타게터가 절대 위치를 쓰는지는 이번에 읽지 않았다), 웹캠에서의 실제 지연·정확도.

---

## 3. 목표 아키텍처

### 3.1 구성도

```mermaid
flowchart LR
    CAM["WP6 카메라 소스<br/>RealSense / 웹캠 / 영상 파일"] --> TRK["tracker/*<br/>(+ 프레임 번들: color, depth(선택), ts)"]
    TRK --> STEP["TeleopStep<br/>retarget / numik"]
    STEP --> GRIP["WP4 그리퍼 채널<br/>(thumb-index → g∈[0,1] → rad)"]
    STEP --> SC["자기충돌 회피<br/>WP3: DistanceBackend"]
    GRIP --> FLT
    SC --> FLT["Filter"]
    FLT --> SAFE["SafetyLayer<br/>(백스톱: WP3 백엔드)"]
    SAFE --> PUB["Publisher<br/>mock / mujoco / dynamixel(ubp, 보류) / WP5 drlabs"]
    PUB -->|DDS lowcmd| DRL["drlabs rt<br/>(별도 프로세스)"]
    DRL -->|DDS lowstate| PUB

    TRK -. "번들 관찰(비차단)" .-> REC["WP1 Recorder<br/>bounded queue → writer 스레드"]
    STEP -. "StepResult" .-> REC
    SAFE -. "status()" .-> REC
    PUB -. "set_target 관찰자 + 상태 캐시" .-> REC
    REC --> RAW["원시 에피소드<br/>(JSONL + JPEG/PNG)"]
    RAW --> EXP["LeRobot 변환기<br/>(별도 venv, Py ≥3.12)"]

    EVAL["tools/eval_video/run_eval"] --> MET["metrics.json (+WP2 지표)"]
    MET --> TAB["WP2 교차 로봇 결과표"]
    REG["WP0 로봇 레지스트리"] --> TAB
    REG --> REC
```

점선은 관찰 경로다. 관찰 경로는 제어 경로를 지연시키거나 값을 바꿀 수 없다(WP1 R1-1~R1-4).

### 3.2 Python 전용과 C++ 동등성 판단

원칙: C++ 포트는 **제어 경로**의 이식이다(`cpp/README.md:3-12`). 제어 경로 출력이 바뀌는 변경만 동등성 대상으로 삼고, 오프라인 도구와 관찰자는 Python 전용으로 둔다.

| 구성 요소 | 판단 | 근거 |
|---|---|---|
| WP0 레지스트리 | Python 전용 | 도구가 읽는 메타데이터다. 하드웨어 고정은 코드 상수로 남기므로 C++ 영향이 없다 |
| WP6 카메라 소스 | Python 전용(1단계) | `tracker/` 입력단 변경이다. 제어 경로 출력은 소스가 같은 프레임을 주면 같다. C++ 앱 사이드카의 카메라 경로는 열어보지 않아 미확인이며, C++ 앱에서 웹캠을 쓰려면 별도 판단한다 |
| WP1 녹화기 | Python 전용 | 관찰자라 제어 출력을 바꾸지 않는다. C++ 앱 녹화는 후속(§7 Q4) |
| WP1 퍼블리셔 관찰자 훅 | Python만. C++ `interpolating_publisher`는 변경하지 않는다 | 훅이 꺼져 있으면 동작이 같다. 골든은 바뀌지 않는다 |
| WP2 벤치마크 | Python 전용 | 오프라인 |
| WP3 측정 도구 | Python 전용 | 오프라인 |
| WP3 백엔드 추상화(캡슐) | **동등성 필요**: 리팩터 후 기존 골든이 비트 단위로 같아야 한다 | 하드웨어 백스톱 경로다 |
| WP3 메시 백엔드 | Python 전용, **시뮬 전용** | 하드웨어(ubp)는 캡슐 모델을 sha로 고정한다. 메시 백엔드를 하드웨어에서 허용하지 않으므로 C++이 필요 없다 |
| WP4 그리퍼 채널(필터·SafetyLayer를 지나는 부분) | 기본값이 꺼져 있으면 골든 불변. 켠 상태는 Python 우선, C++는 WP5-S4 실모터 단계 전에 이식 여부를 결정(§7 Q9) | C++ 앱은 사이드카 IPC로 키포인트를 받는다(`cpp/README.md:3-12`). 엄지·검지 끝점을 IPC에 추가해야 한다 |
| WP5 drlabs 퍼블리셔 | Python 전용(1단계) | DDS 클라이언트가 Python 참조 구현으로 존재한다. C++ 이식은 실기 단계 이후 판단 |
| WP5 DrLabs 프레임워크 개선(Rust) | 이 저장소 C++ 동등성과 무관 | DrLabs는 별도 저장소다. 단, DDS 메시지(`LowCmd` 등)를 바꾸면 이 저장소 퍼블리셔와 함께 버전 계약을 갱신한다 |

---

## 4. 작업 패키지

공통 표기: `R<WP>-n`은 요구사항, `A<WP>-n`은 합격 기준이다. 수치는 모두 **제안값**이다.

### WP0. 로봇 레지스트리와 등록 검사 (전제 작업)

**왜 필요한가**: WP1(robot_type)과 WP2(로봇 목록, N/A 사유)는 "어떤 로봇이 어떤 모델·충돌 모델·평가 설정을 갖는가"를 한곳에서 읽어야 한다. 지금은 `config/self_collision.yaml`, `config/<robot>.yaml`, `tools/eval_video/eval_<robot>.yaml`, 하드코딩 상수에 흩어져 있다.

요구사항

| ID | 요구사항 |
|---|---|
| R0-1 | `config/robots.yaml` 하나에 로봇별로 `name`(모델 파일 stem), `profile`(config 경로), `model_path`, `collision`(경로 또는 `none` + `reason`), `eval_config`, `sim_only`(bool), `license_dir`를 적는다 |
| R0-2 | 레지스트리는 **도구 전용**이다. `core/`의 안전 판단(하드웨어 고정, 충돌 모델 필수)은 레지스트리를 읽지 않는다. `HARDWARE_ROBOT_MODEL`은 코드 상수로 남는다 |
| R0-3 | `tools/robots/check_registry.py`는 등록과 실제 파일의 일관성을 검사한다: 파일 존재, `self_collision.models`와의 일치, 충돌 모델 JSON의 `robot` 필드, eval 설정 존재, LICENSE 존재. 불일치는 종료 코드 1로 알린다 |
| R0-4 | `collision: none`인 로봇은 `reason`이 비어 있으면 실패한다(묵시적 N/A 금지) |

설정 키(신규): `robots.<name>.{profile, model_path, collision, collision_reason, eval_config, sim_only, license_dir}`

테스트: 현재 6개 로봇(ubp, upperbody_sim, g1_upperbody, apollo_upperbody, booster_t1_upperbody, talos_upperbody)으로 검사를 통과하는 단위 테스트를 둔다. ubp는 **등록 정보를 읽기만** 하고 ubp 파일은 고치지 않는다(동결). 검사가 ubp 항목에서 실패하면 레지스트리 쪽을 맞추지 말고 소유자에게 올린다. 파일 하나를 지운 픽스처에서는 실패해야 한다.

합격: A0-1 `check_registry.py`가 현재 저장소에서 0으로 끝난다. A0-2 `pytest` 전체 통과 수가 줄지 않는다.

위험: 레지스트리와 기존 설정이 이중으로 유지된다. 대응은 검사 스크립트를 CI 테스트로 묶는 것이다.

크기: S.

---

### WP6. 카메라 소스 추상화 (RealSense / 웹캠 / 영상 파일)

**상태 (2026-12-10)**: 1단계 구현을 소유자가 **수용함(2026-12-10), 작업하면서 개선**. 시뮬 퍼블리셔 전용이다. 아래 R6-1은 실제로 만든 것에 맞춰 고쳤다(원래 문구는 괄호 안에 남김). 실기 구동 전 조건(README "Webcam / video input"의 6개 항목)은 모두 **미충족**이다.

**왜 필요한가**: 소유자 결정(2026-12-10)으로 카메라는 RealSense에 고정되지 않는다. 일반 웹캠(RGB만, 깊이 없음)도 동작해야 한다. 지금 라이브 입력은 RealSense 전용이다(§2.7). WP1 녹화기의 프레임 번들과 WP2 벤치마크의 입력 클립도 같은 소스 인터페이스를 쓰므로 **WP1·WP2보다 먼저** 한다.

#### 1. 현재 상태 (§2.7 요약)

- 라이브는 `RealSenseTracker`뿐이고, 컬러·깊이를 함께 열며 깊이가 없으면 프레임을 버린다(`tracker/realsense_tracker.py:139-146,333-337`).
- `pyrealsense2`가 필수 의존성이다(`pyproject.toml:11`).
- 웹캠 캡처 코드는 없다. 영상 파일 읽기는 오프라인 평가 도구에만 있다(`tools/eval_video/run_eval.py:80-127`).
- MediaPipe 월드 랜드마크 경로는 깊이를 읽지 않는다(`tracker/body_backend.py:301-304`). 그러므로 깊이 없는 입력으로 돌릴 수 있는 부분이 이미 있다. 기본 설정의 `body_backend: rtmpose`는 깊이가 필요하다(`config/tracker.yaml:43`).

#### 2. 바꿔야 할 것 (요구사항)

| ID | 요구사항 |
|---|---|
| R6-1 | 카메라 소스 인터페이스를 둔다: `start()`, `stop()`, `read(timeout) -> FrameBundle`(`tracker/camera_source.py`). `FrameBundle = (frame_id, ts, color_bgr, depth_u16 또는 None, intrinsics 또는 None, depth_scale 또는 None, clock)`. **구현 2종(만든 것)**: `WebcamSource`(`cv2.VideoCapture`, 세대별 그래버 스레드), `VideoFileSource`(**자체 실시간 재생 구현**: 프레임 k를 `t0 + k/fps`에 내고 늦으면 건너뜀. `run_eval.py`의 `iter_video`를 재사용하지 않았다). **별도 `RealSenseSource`는 만들지 않았다**: RealSense 캡처(컬러 + 정렬 깊이 + IMU)는 실카메라로 검증할 수 있을 때까지 `RealSenseTracker` 안에 그대로 두고, 포즈 절반만 공유한다(R6-2). 그 분리는 **WP1의 선행 작업**으로 옮긴다. (원래 문구: 구현 3종 `RealSenseSource`/`WebcamSource`/`VideoFileSource`, `iter_video` 재사용) |
| R6-2 | 포즈 추론과 SkeletonFrame 조립(지금 `_process_one`의 후반, `realsense_tracker.py:354-388`)을 소스와 분리한다. RealSense 소스일 때 출력은 리팩터 전과 같아야 한다(A6-1) |
| R6-3 | 타임스탬프는 호스트 `time.perf_counter`다(`realsense_tracker.py:348`과 같은 규칙). 영상 파일 소스가 가상 시계(`k / fps`)를 쓰는 경우 번들에 `clock="virtual"`을 표시하고 라이브 안전 로직에 넣지 않는다 |
| R6-4 | 깊이 없는 소스(웹캠, RGB 영상)와 깊이가 필요한 body backend(`rtmpose`)의 조합은 **시작을 거부**한다. 조용히 MediaPipe로 바꾸지 않는다(참고: 지금도 임포트 실패 시 MediaPipe로 대체하는 코드가 있다, `app/main.py:198-202`. 이 경우와 구분해서 처리). `hmr2`는 깊이 인자를 쓰지 않지만(`body_backend.py:98-99`) 웹캠에서의 스케일은 미확인이므로 1단계에서는 거부한다 |
| R6-5 | IMU가 없는 소스는 `latest_gravity_up`이 없고 설정의 고정 `gravity_up`을 쓴다(`core/aligner.py:120-134`). 웹캠 프로필은 설치 자세에 맞는 `gravity_up`을 설정해야 한다. 값이 기본값 그대로이면 시작 로그에 경고를 남긴다 |
| R6-6 | 소스 열기 실패와 프레임 읽기 실패는 타임아웃이 있다(`read(timeout)`). 연속 실패하면 새 SkeletonFrame을 내지 않아 기존 `source_lost` 경로가 동작하게 한다(`core/teleop_step.py:400-416`의 stage 목록에 있음). **마지막 프레임을 반복해서 내보내지 않는다** |
| R6-7 | 선택 방법: CLI `--tracker realsense\|webcam\|video\|mock`. CLI가 없으면 WP6 이전처럼 `mock`이고, 설정 `tracker.type`이 `webcam` 또는 `video`일 때만 그 값을 쓴다(설정이 암묵적으로 고를 수 있는 종류는 이 둘뿐. `tracker.type: realsense`는 `--tracker realsense` 없이 라이브 카메라를 열지 않는다. 모르는 값은 거부). 결정된 종류와 출처(cli/config/default)를 시작 시 INFO로 한 번 남긴다. `--replay`는 `mock` 외의 종류와 함께 오면 인자 오류다(무시하지 않음). 모든 정책 검사는 최종 결정된 종류로, 장치를 열기 전에 한다. 설정 키 `tracker.webcam.{index, width, height, fps, min_fps, max_fps, cycle_fps, source_timeout_s, fail_limit, frozen_frames, frozen_tolerance, frozen_history, read_timeout_s, open_timeout_s}`, `tracker.video.{path, loop}`(나머지는 webcam에서 상속). 구현됨(2026-12-10, 2차 수정 반영) |
| R6-8 | `pyrealsense2`를 필수 의존성에서 선택 extra로 옮긴다. 웹캠만 쓰는 설치가 RealSense SDK 없이 되어야 한다. README 설치 절도 맞춘다 |
| R6-9 | `app/check_camera.py`, `app/viz_camera.py`, `app/debug_imu.py`는 RealSense 전용으로 그대로 둔다(변경 없음). 웹캠용 확인 도구가 필요하면 별도로 만든다 |
| R6-10 | 깊이 없는 소스에서는 depth 기반 항목을 켜지 못하게 한다: `depth_lift`, `enable_imu`, `rtmpose`. 설정에 있으면 거부 |

#### 3. 깊이가 없을 때 무엇이 나빠지는가 (정직한 기록)

| 항목 | 상태 |
|---|---|
| 3D 키포인트 출처 | 깊이 센서 측정이 아니라 MediaPipe 모델의 추정(`pose_world_landmarks`, 엉덩이 중심 미터)이다. 앞뒤(z) 정확도가 센서 대비 얼마나 낮은지는 **미측정**이다 |
| RTMPose 경로 | 사용할 수 없다(깊이 역투영이 필요). 기본 설정이 `rtmpose`이므로 웹캠 프로필은 `mediapipe`를 명시해야 한다 |
| 카메라 기준 절대 위치 | 월드 랜드마크는 엉덩이 중심 좌표라 카메라까지의 거리를 주지 않는다. 리타게터가 이를 쓰는지는 이번에 읽지 않았다(미확인). 영상 평가가 이 방식으로 돌아가므로(`run_eval.py:1271`) 파이프라인 자체는 실행된다 |
| 깊이 기반 안정화 | `depth_lift`(전경 선택, 스파이크 거부, 분절 길이 게이트)를 쓸 수 없다. 얇은 부위의 노이즈나 배경 섞임이 어떻게 달라지는지는 미측정이다 |
| 중력 보정 | IMU가 없어 고정 `gravity_up`이다. 카메라가 기울어 있으면 어깨각에 오차가 들어간다(RealSense 실측에서 ~9° 기울기 사례가 설정에 적혀 있다, `config/tracker.yaml:16-17`) |
| 손 추적 | 영향 없음(RGB와 손목 이미지 좌표만 사용, `realsense_tracker.py:407-409`). 손 검출률은 카메라 화질에 따라 달라질 수 있다(미측정) |
| 녹화 | 깊이 스트림이 없다(WP1에서 선택 항목 처리) |
| 지연·프레임률 | 1회 측정(2026-12-10 01:41, 부하 걸린 PC, 노트북 웹캠 640x480 요청 30 fps/드라이버 보고 30, heavy 포즈 + 손, MediaPipe CPU, 30 s, 사람 있음, `recordings/measure_webcam_20261210_014148.json`): 전달 프레임 356, 전달 간격 p50 94.5 / p95 128.8 / p99 159.1 / max 160.5 ms, 포즈 추론 p50 50.2 / p95 58.7 ms, 손 추론 p50 43.7 / p95 71.5 ms(242 프레임), 몸 검출률 0.68, 손 검출률 0.92, 평균 키포인트 신뢰도 0.909, 멈춤 0, 재열기 0. 카메라는 30 fps인데 파이프라인은 약 10-12 Hz. **유휴 PC와 lite 모델로 재측정 필요(미실시)** |
| 안전 | 새로 약해지는 안전 경로는 없다. 신뢰도 하락·추적 상실은 기존 `confidence`, `source_lost` 경로를 그대로 지난다. 단 깊이 없는 입력에서 신뢰도 분포가 달라질 수 있어 임계값 재검토는 측정 후(미측정) |

#### 4. 시험 계획

| 종류 | 내용 |
|---|---|
| 단위 | `FrameBundle` 계약: 깊이·intrinsics가 `None`이어도 통과. 가짜 소스로 트래커를 구동해 SkeletonFrame이 나온다 |
| 단위 | R6-4: 깊이 없는 소스 + `rtmpose` → 시작 거부. R6-10 항목별 거부 |
| 단위 | R6-6: 가짜 소스가 프레임을 멈추면 새 SkeletonFrame이 나오지 않고 마지막 프레임이 반복되지 않는다 |
| 회귀(핵심) | RealSense 소스 리팩터 전후로 같은 입력의 SkeletonFrame 열이 같다. 입력은 RGB-D 파일(TUM 클립 또는 `capture_realsense.py` 녹화)을 쓴다. 라이브 RealSense는 README가 미검증이라고 하므로(`README.md:145`) 호스트 재생까지만 확인한다 |
| 재생 | **미실시, 열린 후속 작업**: 같은 영상 클립(wt_sofie)을 `VideoFileSource`로 읽은 결과와 기존 `run_eval.py --video`(`iter_video`) 결과의 키포인트 차이를 잰다. `VideoFileSource`가 `iter_video`를 재사용하지 않으므로(R6-1) 이 동등성 시험이 필요하다. 실시간 재생은 늦은 프레임을 건너뛰므로 비교는 전 프레임 모드나 같은 프레임 번호끼리 해야 한다. MediaPipe CPU 추론의 결정성은 미확인이므로 허용 오차는 측정으로 정한다 |
| 통합(수동, opt-in) | 개발 PC에 웹캠이 있다(2026-12-10, 640x480 @ 30 fps 드라이버 보고). `--tracker webcam --publisher mujoco`로 시뮬만 구동한다(실기 금지). 사람을 화면에 넣은 측정은 `tools/camera/measure_webcam.py`로 한다(2026-12-10 1회, 부하 상태, heavy. 유휴 상태·lite 재측정 미실시. 조건은 `--note`로 기록, psutil이 있으면 시작·끝 CPU%/1분 부하도 저장) |
| 안전 | 웹캠을 분리했을 때 `source_lost`로 가고 퍼블리셔가 기존 규칙대로 유지·정지하는지 mock/mujoco에서 확인한다 |
| 동등성 | 해당 없음(Python 전용, 제어 경로 출력 불변). 기존 C++ 골든이 바뀌지 않음을 확인한다 |

#### 5. 합격 기준 (제안값)

| ID | 기준 | 임계값 |
|---|---|---|
| A6-1 | RealSense 소스 리팩터 무회귀(재생) | SkeletonFrame 열 동일. 추론 비결정성이 있으면 추론 이후 구간만 비교하고 그 사실을 기록 |
| A6-2 | 깊이 없는 영상 + MediaPipe로 mock 퍼블리셔 end-to-end | 예외 0, 명령 출력 생성 |
| A6-3 | 깊이 없는 소스 + `rtmpose` | 시작 거부 |
| A6-4 | 웹캠 분리 → `source_lost` | 설정된 `source_lost` 판정 시간 안(측정해서 기록). 마지막 프레임 반복 0 |
| A6-5 | 기존 `pytest` 통과 수 | 줄지 않음 |
| A6-6 | `pyrealsense2` 없는 환경에서 웹캠·영상 소스 기동 | 임포트 오류 없음 |
| A6-7 | 프레임률·타임아웃 (리뷰 반영, 2차) | 소스 fps가 `[min_fps, max_fps]`(기본 15–60) 밖이면 시작 거부. 설정은 코드의 하드 한계 [10, 60] fps를 좁힐 수만 있다(하한 10: 주기 100 ms에서 허용 최대 timeout < 300 ms가 `hold_after_loss_s` 0.5 s보다 작고, HOLD 분기 ramp 끝 ~2.6 s < `source_estop_s` 3.0 s). 웹캠은 열린 뒤 드라이버가 보고한 fps를 소스 rate로 쓰고, `tracker.<kind>.cycle_fps`(같은 한계, 소스 rate 이하)가 있으면 제어 주기는 그 값이다(배포 프로필: 카메라 30 fps, 제어 주기 15 fps; 그래버는 최신 프레임만 유지). 타임아웃은 `tracker.webcam.source_timeout_s`(0.18 s, video 상속)로 webcam/video일 때만 `safety.source_timeout_s`에 적용한다(같은 설정으로 realsense/mock을 돌려도 기존 타이밍 그대로). 계산: 주기 66.7 ms, watchdog 266.7 ms, 180 + 66.7 = 246.7 < 266.7(여유 20.0 ms), 180 > 측정 p99 159.1, ramp 끝 ~2.25 s(HOLD 분기 ~2.57 s) < 3.0 s. **잠정값**(1회 측정, 부하 상태, 카메라 1대, PC 1대). `timeout + 1주기 < watchdog`을 시작 시 검사하고, 전달 간격 rolling p95가 timeout을 넘으면 경고 |
| A6-8 | 멈춘 프레임 (리뷰 반영, 2차) | 최근 `frozen_history`(8)개의 서로 다른 프레임 중 하나와 같은 프레임이 연속 `frozen_frames`(3)번 나오면 새 프레임으로 치지 않는다(D8 동작). 그래서 오래된 버퍼 2-8개를 돌려 내는 멈춘 드라이버도 걸린다. 잡음 없는 동일 장면(렌즈 캡, 가상 카메라 대기 화면)은 멈춤으로 처리된다(안전 쪽 실패). 가짜 장치로만 확인(동일·순환 프레임은 걸리고 잡음 있는 정지 장면은 안 걸림). **실드라이버 미검증** |

위험: (1) 리팩터가 RealSense 라이브 동작을 조용히 바꿀 수 있다. 라이브가 미검증이라 회귀를 눈치채기 어렵다. 대응은 A6-1의 재생 비교와 RealSense 경로를 먼저 분리만 하고 동작은 바꾸지 않는 것이다. (2) 웹캠 품질이 낮으면 데이터 수집용으로 부족할 수 있다. 정확도 기준은 §7 Q15.

크기: **M**. 순서: P0(WP0, WP5-S0, WP3-M과 병렬 가능). WP1의 프레임 번들이 이 인터페이스에 의존한다.

열린 후속 작업(2026-12-10 기준): (1) `RealSenseSource` 분리 — WP1 선행 작업, 실카메라 검증 필요. (2) `VideoFileSource` 대 `iter_video` 키포인트 동등성 시험(§4 "재생"). (3) 유휴 PC와 lite 모델로 웹캠 재측정(`tools/camera/measure_webcam.py --note ...`) 후 `tracker.webcam.source_timeout_s`(현재 잠정 0.18 s)와 `cycle_fps`(15) 재도출. 1차 측정(2026-12-10, 부하 상태, heavy)은 완료. (4) README의 실기 전 조건 6개(측정 기반 타임아웃, 실드라이버 멈춘 프레임 검증, 깊이 없는 월드 랜드마크 타당성 게이트, 캡처 시점 기준 지연 측정, 중력 보정, 위험 결정 기록) — 모두 미충족.

---

### WP1. 시연 데이터 녹화기와 LeRobot 내보내기

**상태 (2026-12-10, 1단계 구현, 호스트 검증만, 실기 미검증)**: `recorder/`(원시 저장소, 에피소드 상태 기계, 앱 연동), `app/main.py --record`(시뮬 퍼블리셔 전용), `tools/dataset/export_lerobot.py`(순수 로직은 이 환경에서 시험, LeRobot 쓰기 부분은 **lerobot 미설치로 미검증**, 확인 항목은 `tools/dataset/README.md` "Unverified"). 구현이 아래 명세와 다른 곳(코드가 기준):

- R1-1: 관찰자는 `InterpolatingPublisherBase.set_target`에서 상태 갱신 뒤, 퍼블리셔 잠금 밖에서 호출한다(설치는 `set_observer`). 큐는 `queue.Queue.put_nowait` 대신 `collections.deque.append`(길이 검사 후)다. `queue.Queue`는 넣을 때 내부 뮤텍스를 잡기 때문이다. 상한은 생산자 스레드 수만큼 근사이고, 에피소드 시작·종료·라벨 항목은 버리지 않는다.
- R1-6: `app/sim_teleop.py`에는 넣지 않았다. 그 앱은 SafetyLayer와 퍼블리셔 없이 qpos를 직접 쓰므로 "SafetyLayer 이후 송신 명령"이 없다.
- §7 Q1(G1 우선): `app/main.py`는 Mode A만 돈다. `config/g1.yaml`을 Mode A로 돌리면 시작이 거부된다(G1 safe_pose가 upperbody_sim 충돌 모델을 관통). 그래서 앱 경로의 녹화 프로필은 `config/record_upperbody_sim.yaml`(robot `upperbody_sim`)이고, G1(`config/record_g1.yaml`)은 Mode N 파이프라인(TeleopStep numik)으로 비간섭 시험에서만 돌린다. 라이브 Mode N 진입점은 WP1 범위 밖이다.
- §3 실기 상태: SafetyLayer `_fb_snapshot` 접근자는 추가하지 않았다(`core/` 무변경). `--record`는 비시뮬 퍼블리셔를 거부하고, 실기용 상태 소스(`FeedbackSnapshotState`, `state_source="measured"`)는 가짜 getter로만 시험했다.
- §6 프레임 번들: 별도 `RealSenseSource` 분리(WP6 열린 후속 작업 1)는 하지 않았다. 번들은 `PoseFrameTracker._publish`가 SkeletonFrame과 같은 잠금 구간에서 sink로 넘긴다(`bundle.ts == frame.timestamp`). RealSense는 `bundle_sink`가 있을 때만 컬러·깊이를 복사해 번들을 만든다(librealsense 버퍼 재사용 때문). 가짜 프레임으로만 시험, **실카메라 미검증**.
- 설정 `recorder.enabled`는 두지 않았다. 녹화는 실행마다 `--record`로만 켠다(운영자 영상). 추가 키: `recorder.arm`(`key`/`auto`), `collision_hold_abort_s`, `writer_join_timeout_s`, `task`. 시작 키는 토글(대기→준비→녹화 중이면 종료)이다.
- 원시 형식: `color/<frame_id 8자리>.jpg`(같은 id가 다시 오면 `_<n>` 접미), 세션 폴더에 `session.json`. 변환기 진단은 `<out>.teleop_meta/episodes.jsonl`(데이터셋 루트 옆, 이름 충돌 방지). 깊이는 변환하지 않는다(Q3).
- 변환기 N/A: 모든 스트림의 첫 샘플 전 tick은 잘라내고 센다. 관절 값이 없으면 채우지 않고 에피소드를 거부한다(`--drop-joints`로 명시적으로 뺄 수 있음; 예: Mode A가 보내는 `torso_yaw`는 `upperbody_sim.xml`에 관절이 없어 MuJoCo 측정 상태에 없다).
- A1-2 1회 측정(2026-12-10, 호스트, 부하 있는 개발 PC, 11관절, 20 000회, 큐 비어 있음): `set_target` p99 관찰자 없음 0.50 µs, 녹화 관찰자 1.30 µs(임계 50 µs 이내). 최대값 149.8 µs(GC·스케줄링 추정, 원인 미확인).
- 미측정: A1-3(루프 지연 증가), A1-5(10분 처리량), A1-6. 측정값이 아닌 숫자는 모두 제안값이다.
- 하드웨어 안전 리뷰(2026-12-10) 반영: 시뮬 전용·옵트인으로 머지 조건부 통과. F1 단계별 `ramping`/`held`/`low_confidence` 플래그(읽기 전용 `status()`·`debug_state()`, 재송신은 같은 JointCommand 객체 여부로 판별, `core/` 무변경), ramp 시작 시 중단, 변환기는 ramping 에피소드 거부·held 앞뒤 절단·중간 거부. F2 `recorder.export_joints`와 상태 줄의 `absent`. F3 녹화 키 이름 검증(`hotkey_vk_from_name`). F4 MuJoCo 상태 캐시 예외 격리. F5 `ALLOWS_OBSERVER`(시뮬 퍼블리셔만 True)와 인스턴스 검사. F7 바이트 상한 `recorder.queue_bytes`. F8 상태 시각은 스텝 후 복사 시각. R4-4(그리퍼): 시험 프로필 `tests/fixtures/record_talos_gripper.yaml`(config/에 두면 `tests/test_gripper.py`의 "talos_gripper.yaml만 그리퍼 켬" 고정과 충돌)의 `joint_order`에 `r_gripper`·`l_gripper`, 단계마다 `gripper`(손별 g·r·lost, `TeleopStep.gripper_status` 읽기) 사이드카. Mode N 전용이라 앱 경로가 아닌 TeleopStep 시험으로만 검증(시뮬, 호스트). 실기 녹화 조건(읽기 전용 피드백 접근자, 실퍼블리셔 가짜 버스 비간섭, 부하 하 보간 지터·GIL 측정, RealSense 복사 지연, 별도 리뷰)은 **하나도 충족되지 않았다 — 시뮬 전용**(README "Demonstration recording").

#### 1. 설계 결정

1. **2층 구조.** 녹화 중에는 원시 에피소드(타임스탬프 무손실, Windows 친화 형식)만 쓴다. LeRobot 변환은 오프라인에서 **별도 가상환경**으로 한다.
   - 근거: LeRobot 설치 문서는 Python ≥3.12를 요구한다(출처 §8). 이 저장소는 `>=3.11,<3.12`로 고정되어 있다(`pyproject.toml:9`). 같은 환경에 둘 수 없다.
2. **녹화기는 관찰자다.** 제어 스레드에서는 O(1) 비차단 `put_nowait`만 한다. 디스크 I/O와 인코딩은 writer 스레드가 맡는다. 큐가 가득 차면 버리고 센다.
3. **Python 전용**(§3.2).

#### 2. 에피소드 정의 (안전 상태와 연동)

| 사건 | 처리 | 근거 상태 |
|---|---|---|
| 시작 | 운영자가 녹화 키를 누른 뒤, 다음 조건을 **모두** 만족하는 첫 `cmd` 프레임에서 시작한다: deadman 눌림, `estopped=False`, `hold_latched=None`, 보정 완료 | `safety.deadman_held()`, `status()`, `StepResult.calibration_done` |
| 정상 종료 | 운영자 종료 키, 또는 deadman 해제 | `deadman_held()` |
| 중단(aborted) | E-stop 래치, HOLD 래치, `source_lost` 단계 진입, 충돌 백스톱 hold 지속 > 1 s(제안값), `operator_reacquired` | `status()`, `StepResult.stage`, `SkeletonFrame.operator_reacquired` |
| 결과 표시 | 종료 직후 운영자 키로 success / fail / discard를 기록한다. 입력이 없으면 `unlabelled` | — |
| 최소 길이 | 2 s 미만이면 `too_short`로 표시하고 기본 변환에서 뺀다(제안값) | — |

`aborted` 에피소드는 원시 저장소에 남긴다. 변환기는 기본으로 `success`만 내보내고, 옵션으로 범위를 넓힌다.

#### 3. 기록 대상: 시뮬과 실기

| 키 | 의미 | 출처 | mock | mujoco | 실기(Dynamixel, DrLabs 경유. ubp는 보류) |
|---|---|---|---|---|---|
| `action` | **SafetyLayer 이후 송신 명령**(누적 `sent_pose`) | 퍼블리셔 `set_target` 관찰자 | 있음 | 있음 | 있음 |
| `observation.state` | 측정 관절 상태 | 퍼블리셔 상태 캐시 | **명령값으로 대체**, `state_source="commanded"` | MuJoCo qpos, `state_source="measured_sim"` | 피드백, `state_source="measured"` |
| `observation.images.color` | RGB(해상도는 카메라 소스 설정을 따른다. RealSense 기본 640×480) | 트래커 프레임 번들(WP6) | 영상 재생 시 있음 | 있음 | 있음 |
| `observation.images.depth` | 정렬 깊이 uint16. **선택 항목**: 소스에 깊이가 없으면(웹캠, RGB 영상) 키 자체를 만들지 않고 메타에 `has_depth=false`를 적는다. 0 배열로 채우지 않는다 | 트래커 프레임 번들(WP6) | RGB-D 재생 시 | RealSense일 때 | RealSense일 때 |
| 진단(사이드카) | stage, raw_targets, filtered, mean_confidence, safety status, 나이(age) 값들 | StepResult, `status()` | 있음 | 있음 | 있음 |

- `state_source`는 에피소드 메타와 데이터셋 메타 양쪽에 기록한다. 명령값을 측정값처럼 보이게 저장하는 것은 금지한다(R1-9).
- 실기 피드백: 녹화기는 Dynamixel `current_joint_state()`를 **절대 호출하지 않는다**. 이 함수는 버스를 읽고 실패하면 fault를 래치한다(`dynamixel_publisher.py:215-233`). 실기 상태는 SafetyLayer가 이미 읽은 스냅샷(`_fb_snapshot`, `core/safety.py:646,1017`)을 읽기 전용 접근자로 노출해서 쓴다. 이것은 `core/` 변경이므로 하드웨어 안전 리뷰 대상이다. 스냅샷 갱신 주기는 미확인이며, 측정해서 나이(age)로 기록한다.
- MuJoCo: `current_joint_state()`는 `_sim_lock`을 잡는다(`mujoco_publisher.py:126`). 녹화기가 직접 부르지 않는다. `_emit` 끝에서 qpos를 복사한 캐시를 두고, 녹화기는 그 캐시만 읽는다.

#### 4. 관찰자 강제 방식

| ID | 요구사항 |
|---|---|
| R1-1 | `InterpolatingPublisherBase`에 선택 인자 `observer: Callable[[JointCommand], None] \| None`를 추가한다. `set_target`의 상태 갱신이 **끝난 뒤** 호출하고, 예외는 삼켜서 카운터만 올린다. 이 호출은 안전 잠금 안에서 일어나므로(`core/safety.py:1442`) 관찰자는 `queue.put_nowait`만 한다 |
| R1-2 | 래퍼(Tee) 퍼블리셔는 쓰지 않는다. 래퍼가 `current_joint_state`, `on_estop`, `faulted`를 가리면 SafetyLayer의 피드백과 E-stop 훅이 조용히 꺼진다(`core/safety.py:875,1006,1455`) |
| R1-3 | 녹화기의 큐는 크기가 정해져 있고(제안값 프레임 256개) drop-newest로 동작한다. 넘친 프레임 수를 에피소드 메타에 남기고, 1개라도 버렸으면 에피소드에 `dropped>0` 표시를 한다 |
| R1-4 | 녹화기는 SafetyLayer 잠금을 다른 스레드에서 잡지 않는다. `status()`는 메인 루프 스레드에서 `on_frame` 직후에만 부른다(이미 `_safety_status` 로그가 같은 일을 한다, `app/main.py:602`) |
| R1-5 | 녹화 키와 결과 키는 deadman·E-stop 키와 겹치면 시작을 거부한다 |

#### 5. 동기화 정책

- 기준 시계는 `time.perf_counter`다. 트래커 프레임, 메인 루프, SafetyLayer가 모두 이 시계를 쓴다(`realsense_tracker.py:348`). 새 카메라 소스도 같은 시계로 타임스탬프를 찍어야 한다(WP6 R6-3).
- 원시 저장소에는 각 스트림을 **자기 타임스탬프 그대로** 저장한다: 이미지 30 Hz, 송신 명령은 프레임 속도, 상태는 퍼블리셔 100 Hz 캐시 샘플을 프레임마다 저장.
- 변환기는 고정 fps(기본 30)로 다시 샘플링한다. tick `t_k = t0 + k/fps`마다 `ts ≤ t_k`인 최신 값을 쓴다(zero-order hold). 스트림별 나이 `t_k − ts`를 기록한다.
- 나이가 2/fps를 넘으면 그 프레임을 `stale`로 표시한다. 에피소드의 `stale` 비율이 5 %를 넘으면 기본 변환에서 뺀다(제안값).
- LeRobot은 `timestamp = frame_index / fps`와 `tolerance_s` 기본 1e-4를 쓴다(출처 §8). 그래서 원본 지터는 재샘플링 단계에서 흡수해야 한다.

#### 6. 프레임 번들 (트래커 변경)

지금은 `latest_color()`와 SkeletonFrame이 짝지어 나오지 않는다. 카메라 소스 인터페이스(WP6)가 `(frame_id, ts, color_bgr, depth_u16 또는 None, intrinsics 또는 None)` 번들을 SkeletonFrame과 **같은 잠금 구간**에서 게시하도록 한다(RealSense 소스는 지금 `RealSenseTracker._process_one`에 해당한다). **깊이와 intrinsics는 `None`일 수 있다.** 번들은 녹화가 켜졌을 때만 만든다. 꺼져 있으면 동작이 그대로이고 복사도 하지 않는다. 영상 평가 경로(`rgbd_source.py`)에는 같은 번들 인터페이스를 단다. 이 절의 구현은 WP6 소스 인터페이스에 의존하므로 WP6 뒤에 한다.

#### 7. 원시 에피소드 형식

디렉터리: `recordings/<session_id>/episode_<NNNNNN>/`

| 파일 | 내용 | dtype / 형식 | 비고 |
|---|---|---|---|
| `meta.json` | robot(레지스트리 name), profile, git 커밋, config 해시, fps_nominal, joint_order, state_source, task, label, 시작/종료 사유, dropped, 스트림별 개수 | JSON | 원자적 쓰기(임시 파일 후 rename) |
| `steps.jsonl` | 프레임마다: `t`, `frame_id`, `stage`, `mean_confidence`, `raw_targets`, `filtered`, `safety{deadman,estopped,hold_latched,collision_held}` | JSON, float64 | 진단 |
| `action.jsonl` | 관찰자가 본 송신 명령: `t_arrival`, `timestamp`, `source_frame_ts`, `positions` | JSON, rad | |
| `state.jsonl` | `t`, `positions`, `source`(`measured`/`measured_sim`/`commanded`) | JSON, rad | |
| `color/<frame_id>.jpg` | BGR→JPEG | 품질 95(제안값) | ffmpeg 없이 cv2로 쓴다 |
| `depth/<frame_id>.png` | 정렬 깊이. **깊이가 있는 소스일 때만 만든다** | 16-bit PNG, 단위 = `depth_scale` m | 무손실 |
| `frames.jsonl` | `frame_id`, `t`, 파일 이름, intrinsics(fx, fy, ppx, ppy, 없으면 null), depth_scale(깊이 없으면 null) | JSON | 깊이 없는 소스는 depth 파일 이름 칸이 null |

- 저장 용량과 처리량은 **미측정**이다. 측정 항목은 A1-5에 있다.
- JSONL을 고른 이유: 기존 도구(`app/record.py`, `frames.jsonl`)와 같은 형식이고, 새 의존성이 없고, 중단돼도 앞부분을 읽을 수 있다.

#### 8. LeRobot 매핑 (출처 §8, 코드베이스 버전 `v3.0`, `lerobot >= 0.4.0`)

| LeRobot 키 | dtype | shape | names | 출처 |
|---|---|---|---|---|
| `action` | float32 | (n_joints,) | `joint_order` | 재샘플링한 `action.jsonl` |
| `observation.state` | float32 | (n_joints,) | `joint_order` | `state.jsonl` |
| `observation.images.color` | video(기본) 또는 image | H×W×3(RealSense 기본 480×640×3, 웹캠은 소스 해상도). 선언 축 순서(HWC/CHW)는 설치 버전에서 왕복 테스트로 확정(미확인) | — | `color/*.jpg` |
| `observation.images.depth` | 선택 | — | — | depth 지원은 main 브랜치 코드에서만 봤다(hevc gray12le). 설치 버전 지원 여부는 미확인. 미지원이거나 **소스에 깊이가 없으면** 내보내지 않는다 |
| `observation.tracking_confidence` | float32 | (1,) | — | `mean_confidence` |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | LeRobot이 자동으로 채운다. `add_frame`에 넘기지 않는다 | | | |
| `task` | `add_frame`의 필수 키 | | | `meta.json.task` |

- `LeRobotDataset.create(repo_id, fps=30, features=…, root=<새 경로>, robot_type=<레지스트리 name>, use_videos=…)` → 프레임마다 `add_frame` → `save_episode()` → 마지막에 `finalize()`(필수). 루트 경로가 이미 있으면 실패하므로 새 경로를 쓴다(출처 §8).
- 진단 데이터(나이, safety, stage)는 LeRobot 특성에 넣지 않는다. 데이터셋 루트 옆 `teleop_meta/episodes.jsonl`에 둔다(LeRobot이 루트 안의 낯선 파일을 허용하는지는 미확인이라 루트 밖에 둔다).
- 영상 인코딩: LeRobot 인코딩은 PyAV를 쓰고 기본 코덱은 libsvtav1이다(출처 §8). PyAV 휠에 들어 있는 코덱으로 Windows에서 시스템 ffmpeg 없이 인코딩되는지는 **미확인**이다. 첫 작업으로 확인한다(R1-12). 안 되면 `use_videos=False`(image dtype, parquet 내장 PNG)로 내보낸다. 조용한 대체는 금지하고 변환 로그와 메타에 적는다.

#### 9. 요구사항 목록

| ID | 요구사항 |
|---|---|
| R1-6 | `--record` 옵션은 `app/main.py`와 `app/sim_teleop.py`에서 쓸 수 있다. 꺼져 있을 때 제어 경로 코드는 하나도 실행되지 않는다(관찰자 None, 번들 미생성) |
| R1-7 | 녹화 중 디스크 쓰기 실패는 녹화만 멈추게 한다. 제어 루프는 계속 돌고 경고를 출력한다. 녹화 실패가 E-stop을 일으키지 않고, E-stop을 막지도 않는다 |
| R1-8 | writer 스레드 종료에는 타임아웃이 있다(제안값 5 s). 넘기면 미완료 에피소드를 `incomplete`로 표시한다 |
| R1-9 | `observation.state`를 명령값으로 채울 때는 반드시 `state_source="commanded"`로 표시한다. 변환기는 기본으로 이런 에피소드를 거부하고, `--allow-commanded-state` 옵션이 있을 때만 내보낸다 |
| R1-10 | `joint_order`는 프로필에 `recorder.joint_order`로 명시한다. 송신 명령에 목록 밖 관절이 있으면 녹화 시작을 거부한다 |
| R1-11 | 변환기 `tools/dataset/export_lerobot.py`는 별도 venv에서 돈다. 이 저장소 패키지는 import하지 않고 원시 파일만 읽는다 |
| R1-12 | 변환기 첫 실행 시 PyAV 인코더 가용성을 검사하고 선택 결과(video/image, 코덱)를 메타에 적는다 |

설정 키(신규): `recorder.enabled`, `recorder.root`, `recorder.fps`(30), `recorder.queue_frames`(256), `recorder.jpeg_quality`(95), `recorder.joint_order`, `recorder.keys.{start, label_success, label_fail, discard}`, `recorder.max_stale_frac`(0.05), `recorder.min_episode_s`(2.0)

의존성: 이 저장소에는 없음(cv2와 json으로 충분). 변환기 venv에는 `lerobot[dataset]`(PyPI extra 이름은 출처 §8 기준, `datasets`·`av`·`torchcodec` 포함)을 쓰고, 버전 고정 파일 `tools/dataset/requirements-export.txt`를 둔다.

#### 10. 시험 계획

| 종류 | 내용 |
|---|---|
| 단위 | 에피소드 상태 기계: 시작 조건, 종료 사유 6종, 라벨, 최소 길이 |
| 단위 | 관찰자가 예외를 던져도 `set_target`이 정상 동작하고 카운터가 오른다 |
| 단위 | 큐가 가득 차면 버리고 세며, 블록하지 않는다(멈춘 writer를 주입해 확인) |
| 단위 | 재샘플링: 지터와 누락이 있는 합성 스트림에서 나이와 stale 표시가 기대값과 같다 |
| 재생(핵심) | **비간섭 검사**: 같은 재생 입력과 주입 시계로 녹화 켬/끔을 실행해 mock 퍼블리셔가 받은 송신 명령열이 비트 단위로 같다 |
| 단위 | 깊이 없는 소스(RGB 영상 재생 또는 웹캠 모의 소스): `depth/` 파일이 생기지 않고, `frames.jsonl`의 depth 칸이 null이고, `has_depth=false`가 메타에 있다. 변환기가 깊이 키 없이 내보낸다 |
| 재생 | wt_sofie 재생으로 원시 에피소드를 만들고, 변환기 venv에서 LeRobot으로 변환한 뒤 `LeRobotDataset`으로 다시 읽는다. 프레임 수가 맞고 `action`이 float32 오차 안에서 같다 |
| 시뮬 라이브 | MuJoCo 시뮬 10분 녹화로 처리량과 드롭을 잰다(A1-5) |
| 동등성 | 해당 없음(Python 전용). 기존 C++ 골든이 바뀌지 않음을 확인한다 |

#### 11. 합격 기준 (제안값)

| ID | 기준 | 임계값 |
|---|---|---|
| A1-1 | 비간섭: 녹화 켬/끔 송신 명령열 동일 | 비트 단위 동일 |
| A1-2 | 관찰자 호출 비용(`set_target` 안) | p99 ≤ 50 µs(호스트) |
| A1-3 | 메인 루프 지연 p95 증가(라이브 시뮬, 녹화 켬 대 끔) | ≤ 1 ms |
| A1-4 | 변환 왕복 | 프레임 수 일치, `action` 최대 오차 ≤ float32 반올림 |
| A1-5 | 처리량(640×480, 30 fps, 컬러 JPEG + 깊이 PNG, 10분. 깊이 없는 웹캠 소스는 컬러만으로 따로 잰다) | 드롭 0, writer 큐 최고 수위 < 50 % |
| A1-6 | stale 프레임 비율(정상 시뮬 세션) | ≤ 1 % |

#### 12. 위험

| 위험 | 대응 |
|---|---|
| PNG/JPEG 쓰기가 GIL을 오래 잡아 제어 루프를 늦춤 | A1-3으로 잰다. 넘으면 writer를 별도 프로세스(multiprocessing 큐)로 옮긴다 |
| 15.7 GB RAM 개발 PC에서 큐와 이미지 버퍼가 메모리를 압박 | 큐 크기 상한. 프레임당 메모리(약 1.5 MB, 추정)를 계측한다 |
| LeRobot API 변경 | 변환기 venv 버전을 고정하고, 왕복 테스트를 업그레이드 게이트로 쓴다 |
| 실기 피드백 스냅샷 주기가 느림 | 나이를 기록하고 stale 규칙으로 걸러낸다 |

#### 13. 소유자 질문: §7 Q1, Q2, Q3, Q4

크기: M(녹화기) + S(변환기) = **M–L**.

---

### WP2. 교차 로봇 리타게팅 벤치마크

#### 1. 설계 결정

- **입력을 고정한다.** 로봇 간 비교는 같은 트래커 출력 위에서 해야 한다. 입력 클립은 카메라 소스 추상화(WP6)의 영상 파일 소스와 같은 경로로 읽는 것을 목표로 한다(지금은 `run_eval.py`의 `iter_video`, §2.7). 클립마다 트래커 출력(SkeletonFrame 열)을 한 번만 만들어 캐시하고, 모든 로봇이 그 캐시를 재생한다. 그래야 검출기의 비결정성이 로봇 비교를 오염시키지 않는다. MediaPipe CPU 추론의 결정성은 미확인이다.
- `TeleopStep`은 시계를 읽지 않고 I/O도 없는 결정적 함수라고 명시되어 있다(`core/teleop_step.py:427`). 캐시 재생은 같은 결과를 내야 하고, 이를 A2-2로 검증한다.

#### 2. 추가 지표 (metrics.json `bench` 절)

| 키 | 정의 | 단위 | N/A 조건 |
|---|---|---|---|
| `selfcol.min_clearance_m` | 송신 자세의 캡슐 최소 간격(p5, min) | m | 충돌 모델 없음 |
| `selfcol.penetration_frac` | 송신 자세 중 간격 < 0인 비율 | 비율 | 충돌 모델 없음 |
| `selfcol.mesh_min_distance_m` | WP3 메시 거리(시뮬 전용, MuJoCo) | m | WP3-M 미완료 |
| `selfcol.backstop_hold_frac` | `collision_held`가 비어 있지 않은 cmd 프레임 비율 | 비율 | 충돌 모델 없음 |
| `safety.hold_events`, `safety.estop_events` | 래치 발생 횟수 | 회 | — |
| `avoid.stall_frac` | 회피 후 명령과 IK 목표의 관절 거리가 0.5 rad(제안값)를 넘는데 HOLD가 없는 프레임 비율 | 비율 | 회피 꺼짐 |
| `cost.step_ms` | `on_frame` 벽시계 p50/p95, **호스트 표기 필수** | ms | — |
| `tracking.forearm_err_deg` | 기존 A11 계열 값을 표에 노출 | deg | — |

기존 A1–A11 게이트 정의는 바꾸지 않는다. 새 지표는 INFO로 시작하고, 게이트 승격은 소유자가 결정한다(§7 Q6).

#### 3. 결과표 생성기

- `tools/eval_video/bench_table.py --runs <dir>... --out bench.md bench.csv`
- 행은 로봇(레지스트리 순서), 열은 클립 × 지표다.
- N/A 칸은 `N/A(<사유>)`로 쓴다. 사유는 레지스트리 `collision_reason` 등에서 가져온다(예: `N/A(no collision model: capsule fits p1-p8 failed)`).
- **N/A는 0이나 빈 칸, PASS로 바꾸지 않는다.** CSV에는 값 칸을 비우고 `status` 칸에 `NA`를 쓴다.
- 표 머리말에는 커밋, 설정 해시, 호스트 정보, "시뮬·호스트 전용" 문구를 넣는다. 꼬리말에는 클립 라이선스와 저자를 `clips.json`에서 자동으로 옮긴다.
- TALOS 예시: `selfcol.*`는 N/A이고 `selfcol.mesh_min_distance_m`만 WP3-M 이후 채운다. 그러면 TALOS도 "보호 없음 상태에서 메시 기준 실제 침투가 얼마인지"를 보여줄 수 있다.

#### 4. 재현성

| ID | 요구사항 |
|---|---|
| R2-1 | `clips.json`에 `sha256` 필드를 추가하고, `tools/eval_video/fetch_clips.py`가 받은 파일을 검증한다. 불일치면 중단한다 |
| R2-2 | 다운로드 URL은 `clips.json`의 `download_url`만 쓴다. 영상 원본은 저장소에 커밋하지 않는다 |
| R2-3 | `run_eval.py --save-tracker-cache` / `--from-tracker-cache`를 추가한다. 캐시에는 트래커 백엔드, 모델 파일 해시, 설정 해시를 함께 기록하고, 불일치하면 거부한다 |
| R2-4 | 난수를 쓰는 곳은 시드를 메타에 기록한다(현재 파이프라인에 난수가 있는지는 미확인. 있으면 고정한다) |
| R2-5 | 벤치마크 실행은 한 번에 한 로봇씩 순차로 돈다(개발 PC 메모리) |

#### 5. 시험 계획

- 단위: 결과표 생성기는 고정 입력에서 바이트 단위로 같은 출력을 낸다. N/A 사유가 표시된다. 결측 사유가 없으면 실패한다.
- 단위: 새 지표를 합성 궤적으로 검증한다(침투 비율, stall 비율).
- 재생: 캐시 재생을 두 번 돌리면 `metrics.json`의 `bench` 절이 같다.
- 동등성: 해당 없음.

#### 6. 합격 기준 (제안값)

| ID | 기준 | 임계값 |
|---|---|---|
| A2-1 | 5개 시뮬 로봇(ubp 제외, 동결) × wt_sofie·nsl_anthem 결과표 생성 | 모든 칸이 값 또는 사유가 있는 N/A |
| A2-2 | 캐시 재생 재현성 | 두 번 실행 결과 동일 |
| A2-3 | 기존 게이트 회귀 | 기존 A1–A11 판정이 바뀌지 않음 |

위험: 공개 클립 2–3개는 표본이 작다(`README.md:123`이 이미 "existence check"라고 명시). 결과표에도 같은 문구를 넣는다.

크기: **M**.

---

### WP3. 충돌 모델 병목: 측정 먼저

#### 1. 배경

- 캡슐 적합은 TALOS에서 8개 시제가 모두 실패했다. Apollo는 1052개 캡슐로 `avoid_arms` 평균 407 ms가 걸린다.
- MuJoCo에는 `mj_geomDistance(m, d, geom1, geom2, distmax, fromto[6])`가 있다. 두 geom 사이의 가장 작은 부호 거리를 돌려주고, 선택적으로 최근접 선분을 준다(출처 §8).
- **제약**: MuJoCo는 충돌 계산에서 메시를 **볼록 껍질로 바꾼다**. 비볼록 물체는 볼록 geom 합으로 분해해야 한다(출처 §8). 몸통처럼 오목한 링크는 볼록 껍질 그대로면 간격이 과소평가된다(보수적). 정확도가 필요하면 볼록 분해가 필수다.

#### 2. WP3-M 측정 단계 (코어 변경 전, Python 전용 도구)

도구: `tools/collision_probe/`. 대상 모델은 g1, booster_t1, apollo, talos(시뮬 전용)이다. ubp는 형상이 자리표시자라 측정 대상에서 뺀다.

| 측정 | 방법 |
|---|---|
| 질의당 비용 | 임의 자세 N=1000(시드 고정)에서 쌍마다 `mj_geomDistance`(`distmax` = 0.1 m) 호출 시간 |
| 프레임당 비용 | 현재 캡슐 모델이 검사하는 바디 쌍 목록과 같은 쌍 집합을 한 번 훑는 시간. Python 루프 기준과 벡터화 가능성을 함께 잰다 |
| 기울기 품질 | `fromto` 최근접점 쌍 + `mj_jac` 점 야코비안으로 만든 1차 기울기 `nᵀ(J_a − J_b)`와 중앙 차분 기울기의 코사인 유사도 |
| 캡슐과의 일치(G1) | 같은 자세에서 캡슐 `group_clearance`와 메시 거리의 차이 분포. 캡슐은 메시를 덮도록 적합했으므로(`config/self_collision.yaml:52-56`) 캡슐 간격 ≤ 메시 거리여야 한다 |
| 볼록 껍질 오차 | 몸통·손 링크의 원 메시와 볼록 껍질 사이 최대 거리(오프라인 계산) |

판정 기준 (제안값):

| ID | 판정 | 임계값 |
|---|---|---|
| G3-1 | 질의 비용 | p50 ≤ 50 µs, p99 ≤ 200 µs |
| G3-2 | 프레임 비용(양팔, 회피 1회 평가분) | G1 p95 ≤ 3 ms, Apollo p95 ≤ 10 ms(Python) |
| G3-3 | 기울기 품질 | 간격 0–50 mm 표본의 95 %에서 코사인 ≥ 0.95 |
| G3-4 | G1 일치 | 표본의 99.9 %에서 캡슐 간격 ≤ 메시 거리 + 1 mm. 메시 거리 − 캡슐 간격의 p95를 보고 |
| G3-5 | TALOS 실용성 | rest 자세와 safe_pose에서 팔-몸 최소 메시 거리 ≥ 15 mm(회피 여유) |

- G3-1~G3-3을 모두 통과하면 **go**로 보고 설계 후보(아래)를 진행한다.
- G3-3만 실패하면 hybrid C로 간다(메시는 백스톱에만 쓴다).
- G3-1이나 G3-2가 실패하면 **no-go**다. 볼록 분해 사전 계산과 캡슐 하이브리드를 다시 검토한다.

#### 3. 설계 후보

| 후보 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. 메시 직접 | 회피와 백스톱 모두 `mj_geomDistance` | 적합 작업이 없어지고 TALOS가 즉시 가능 | 볼록 껍질 오차, 최근접점이 특징 경계에서 튀며 기울기 불연속, Python 호출 비용 |
| B. 볼록 분해 + 메시 | 오프라인 볼록 분해(도구 미정, 추정: CoACD/V-HACD 계열)로 만든 볼록 조각을 MuJoCo geom으로 넣는다 | 오목 링크도 정확 | 분해 품질 관리라는 새 적합 문제, 쌍 수 증가 |
| C. **하이브리드(권장 출발점)** | 회피는 지금 캡슐 그대로 쓰고, SafetyLayer 백스톱과 벤치마크 지표에 메시 거리를 쓴다. 캡슐이 없는 로봇(TALOS)은 메시를 회피에도 쓴다 | 하드웨어 경로(ubp 캡슐, sha 고정)와 골든이 그대로다. 시뮬 로봇만 새 백엔드를 쓴다 | 두 백엔드 유지 비용 |

권장: **C**. 단, WP3-M 결과로 다시 결정한다.

#### 4. 백엔드 추상화

Python(`core/collision_backend.py`, 신규):

```
class DistanceBackend(Protocol):
    robot: str
    def pair_distances(self, pose: Mapping[str, float]) -> PairDistances: ...
        # d[n_pairs] (m), witness_a[n,3], witness_b[n,3], body_a[n], body_b[n], pair_label[n]
    def group_clearance(self, pose) -> dict[str, float]: ...
    def distance_jacobian_rows(self, pose, pairs) -> NDArray: ...   # n_pairs × n_joints
```

- `CapsuleBackend`는 지금 `CollisionModel`을 감싼다. 리팩터 후 기존 테스트와 골든이 **비트 단위로 같아야** 한다.
- `MujocoMeshBackend`는 시뮬 전용이다. 하드웨어 퍼블리셔와 함께 설정되면 `build_safety_config`가 시작을 거부한다(R3-3).
- C++: `CapsuleBackend`에 해당하는 인터페이스만 둔다(`self_collision.hpp`의 기존 함수를 감싼다). 메시 백엔드는 C++에 만들지 않는다(§3.2).

요구사항

| ID | 요구사항 |
|---|---|
| R3-1 | 코어 변경 전에 WP3-M 보고서(`docs/WP3_MEASUREMENT.md`)와 go/no-go 판정을 소유자에게 제출한다 |
| R3-2 | 캡슐 경로 리팩터는 `cpp/tools/golden/gen_golden.py --check`와 `ctest` 무변경 통과로 확인한다. 골든 재생성은 금지한다 |
| R3-3 | 메시 백엔드는 `SIM_PUBLISHERS` 퍼블리셔에서만 허용한다. 그 밖에서는 시작을 거부한다 |
| R3-4 | 메시 백엔드의 회귀는 Python 전용 고정 픽스처(자세 → 거리)로 한다. 이 픽스처는 C++ 골든 폴더에 넣지 않는다 |
| R3-5 | 설정 키 `self_collision.backend: capsule \| mujoco_mesh \| hybrid`. 키가 없으면 `capsule`이다(현재 동작) |

#### 5. 골든 데이터 처리

- 캡슐 골든: 불변(R3-2).
- 메시 백엔드: 별도 Python 픽스처를 쓴다. MuJoCo 버전을 픽스처 메타에 기록하고(README 배지 3.9.0, `README.md:12`), 버전이 바뀌면 재생성 사유를 커밋 본문에 적는다.

#### 6. Booster T1 stall과 여유 거리 하강: 범위 판단

- 관측 사실(조사 결과, 저장소 문서로는 미확인): T1에서 회피가 직선 관절 경로 탐색 중 HOLD 없이 운영자 자세에서 86–115° 떨어진 채 멈춘다. 전이 중 최소 간격이 15 mm 여유보다 낮은 13–15 mm로 내려간다.
- 판단 1 **여유 하강**: 간격이 여전히 양수이고 백스톱 허용 침투(−5 mm, `config/self_collision.yaml:122`)보다 훨씬 안전하다. 안전 결함이 아니므로 WP2 지표로 **보고만** 한다. 알고리즘은 바꾸지 않는다.
- 판단 2 **HOLD 없는 stall**: 운영자가 로봇이 따라오지 않는다는 사실을 알 수 없다. 조작 품질과 데이터 품질(WP1 시연 오염)의 문제다. 이번 범위에서는 **표시와 기록만** 한다.
  - `status()`에 `avoid_stalled` 그룹 목록을 추가한다. 동작은 바꾸지 않는다.
  - WP1은 stall 구간이 있는 에피소드를 표시한다.
  - 알고리즘 수정(경로 탐색 개선)은 WP3-M 이후 별도 작업으로 하고, 회피 출력이 바뀌므로 골든 재생성과 하드웨어 안전 리뷰를 거친다.
- ubp 메모와의 관계: 두 현상은 시뮬 모델(T1)에서 관측됐고 ubp 형상에 의존하지 않는다. 그래서 측정과 표시는 범위 안이다. ubp에서 여유를 튜닝하는 일은 범위 밖이다.

#### 7. 시험 계획

| 종류 | 내용 |
|---|---|
| 측정 | WP3-M 전 항목, 시드 고정, 보고서에 원시 CSV 포함 |
| 단위 | 메시 백엔드 거리: 단순 geom(구-구, 캡슐-상자)의 해석해와 비교 |
| 동등성 | 캡슐 리팩터 후 기존 Python 테스트, `gen_golden --check`, `ctest` 모두 무변경 |
| 재생 | hybrid 백엔드로 G1·T1·TALOS wt_sofie 재생, WP2 지표 비교표 |

#### 8. 합격 기준 (go 이후, 제안값)

| ID | 기준 | 임계값 |
|---|---|---|
| A3-1 | 캡슐 경로 무회귀 | 골든 비트 동일 |
| A3-2 | TALOS hybrid 재생 | 메시 침투 송신 자세 0 %, 백스톱 hold ≤ 1 % 프레임 |
| A3-3 | Apollo 프레임 비용 | 회피 + 백스톱 p95 ≤ 33 ms(호스트 Python) |

위험: 메시 최근접점이 튀면서 회피가 진동할 수 있다. 백스톱 판정에 히스테리시스가 필요할 수 있으며, G3-3으로 사전에 걸러낸다.

크기: WP3-M **M**, 추상화와 hybrid **L**.

---

### WP4. 그리퍼와 손

#### 1. 단계

- **(a) 이번 범위**: 손당 스칼라 그리퍼 하나를 엄지-검지 거리로 연다/닫는다. 필터와 히스테리시스를 건다.
- **(b) 선택, 후속**: 손가락 리타게팅. (a)가 시뮬과 데이터 녹화에서 안정된 뒤 별도 명세로 한다.

#### 2. 신호 정의 (a)

- 입력: MediaPipe 랜드마크 4(엄지 끝), 8(검지 끝), 0(손목), 9(중지 MCP). 지금은 4·8을 표준 키포인트로 넘기지 않는다(`hand_backend.py:35-40`). `HAND_LANDMARK_TO_SUFFIX`에 `hand_thumb_tip`, `hand_index_tip`을 추가한다.
- 정규화 거리 `r = |p4 − p8| / |p0 − p9|`. 손 크기에 무관하게 하려는 것이다. 랜드마크는 손목 기준 미터 벡터다(`hand_backend.py:44-47`).
- 이산 모드(기본): `r < 0.35`면 닫힘, `r > 0.55`면 열림, 그 사이는 직전 상태 유지(제안값, 녹화 데이터로 보정).
- 비례 모드(옵션): `g = clip((r_open − r)/(r_open − r_closed), 0, 1)`.
- 출력 `g ∈ [0,1]`(0 = 열림, 1 = 닫힘)을 로봇별 선형 사상 `q = q_open + g·(q_closed − q_open)`으로 rad로 바꾼다. 이후 그리퍼는 **보통 관절**로서 필터 → SafetyLayer를 지난다.

#### 3. 관절 이름과 한계

- 표준 이름은 `r_gripper`, `l_gripper`다.
  - DrLabs `configs/ubp.json`의 그리퍼 관절 이름과 같다(참고. ubp 매핑 작업은 보류). 벤치 모터용 그리퍼 매핑은 WP5에서 따로 정한다.
  - `joint_group()` 접두사 규칙상 right/left 그룹에 들어간다(`core/self_collision.py:105-113`). 백스톱이 팔 그룹을 잡으면 그리퍼도 같이 고정된다. 이것은 의도한 보수적 동작이다.
- 그리퍼 관절은 `ARM_GROUPS`에 넣지 않는다. 팔 4관절 협조 스케일링에서 제외한다.
- 그리퍼를 켠 프로필에서는 그리퍼를 `REQUIRED_LIMIT_JOINTS` 검사 대상에 포함한다. 지금 목록에는 그리퍼가 없어서 한계 없이 통과할 수 있다(`core/types.py:57`). 이것은 `core/` 변경이고 C++ `required_limit_joints()`와 짝을 맞춰야 한다.
- 속도 한계: 프로필의 그리퍼 전용 값(제안값 1.0 rad/s 시뮬). SafetyLayer 출력 slew(3.0 rad/s 기본, `core/teleop_step.py:303`)보다 낮게 필터에서 건다.

#### 4. 시뮬 모델

- 권장: **TALOS**. 원본 menagerie 모델에 그리퍼 관절이 있었고, 생성기가 그것을 제거했다(`models/talos/README.md:44-45`). `make_talos_upperbody.py --keep-gripper` 옵션으로 단일 구동 관절(등식 결합 유지)을 되살린다. 원본 관절 이름과 범위는 구현 시 확인한다(미확인).
- 제약: TALOS에는 충돌 모델이 없어서 자기충돌 보호 없이 녹화하게 된다. WP3 hybrid 전까지 TALOS 시연 데이터에는 `selfcol=unprotected`를 표시한다.
- 대안: `upperbody_sim.xml`에 단순 평행 그리퍼를 추가한다. 충돌 모델 재생성(31 캡슐)과 골든 영향이 생긴다. §7 Q8.
- **ubp.xml은 변경하지 않는다.** 바꾸면 sha 고정 충돌 모델 재수출과 골든 변경이 연쇄로 일어난다(`config/self_collision.yaml:106-107`). 어차피 ubp는 동결이고 형상은 자리표시자다. **ubp 그리퍼 처리(옛 "모델 밖 관절" 안)는 보류 (소유자 지시).**

#### 5. 안전 동작

구현(2026-12-10, 시뮬 전용, 기본 꺼짐) 기준. 상세와 실기 전제 조건(모두 미충족): `docs/GRIPPER.md`. C++ 앱은 그리퍼를 켠 설정을 시작 거부한다(R4-5). 그리퍼는 C++에 이식하지 않았다.

| 상황 | 그리퍼 동작 | 근거 |
|---|---|---|
| deadman 해제, E-stop, operator HOLD, 명령 보류(withhold) | 그리퍼 명령을 마지막 송신값에 고정. SafetyLayer도 송신 자세를 다시 보낸다 | `core/teleop_step.py` `_with_gripper`, `core/safety.py` `_hold` |
| 프레임은 오지만 신뢰도 < `safety.confidence_threshold`(유예 → `safe_pose` 램프 중 포함) | 마지막 송신값에 고정(팔만 램프). 손이 보여도 따라가지 않는다 | `_with_gripper`(채널 목표 = 송신값, 그리퍼 필터 재시드) |
| 추적 상실(프레임 없음, D8 유예 → 램프 → E-stop) | 유지: `safe_pose`에 그리퍼가 없어 램프가 송신값을 자기 자신과 섞는다(1e-12 이내, 시험) | `core/safety.py` `_maybe_ramp` |
| 손 미검출(손목은 검출), 손 신뢰도 < `min_confidence` | `g` 갱신 안 함(직전 상태 유지). `lost_hold_ms`(100) 초과 시 `lost` 표시와 로그만 한다 | `core/gripper.py` `observe` |
| 재개(deadman 재입력, HOLD 해제, 신뢰도 회복) | 송신값에서 출발해 그 시점 손 상태 쪽으로 속도 제한을 지켜 이동(손 상태 일치 요구 없음) | `docs/GRIPPER.md` F3 |
| 실기(벤치 모터, 그리퍼 사용 시) | 지원하지 않음: 비시뮬 퍼블리셔는 시작 거부. 열림과 유지 중 기본값은 소유자 결정(§7 Q7) | 물체 낙하와 손가락 끼임은 서로 반대 방향의 위험이다 |

비례 모드(`proportional`)에는 데드밴드가 없다. 채터링 기준 A4-1은 이산(`binary`) 모드에만 적용한다.

#### 6. 요구사항

| ID | 요구사항 |
|---|---|
| R4-1 | `gripper.enabled` 기본 false. 끄면 출력, 골든, C++ 동작이 바뀌지 않는다 |
| R4-2 | 그리퍼만 바뀌는 명령은 충돌 백스톱 hold를 일으키지 않는다(그리퍼가 캡슐을 움직이지 않음, 테스트로 고정) |
| R4-3 | 그리퍼 상태 전환 지연(손 동작 → `g` 전환) ≤ 100 ms(제안값, 이산 모드, 30 fps) |
| R4-4 | 녹화(WP1)의 `joint_order`에 그리퍼를 포함하고, 정규화 `g`는 진단 사이드카에 기록한다 |
| R4-5 | C++ 앱 경로에서 그리퍼를 켜면 시작을 거부한다(이식 전까지, 조용한 무시 금지). 구현: C++ `load_config`(`cpp/src/config.cpp`, include 병합 뒤)가 `gripper.enabled: true`와 불리언이 아닌 `enabled`를 거부한다. 그리퍼 자체는 C++에 이식하지 않았다 |

설정 키: `gripper.enabled`, `gripper.mode`(binary/proportional), `gripper.r_closed`(0.35), `gripper.r_open`(0.55), `gripper.joints.{r,l}.{q_open, q_closed}`, `gripper.max_velocity_rad_s`, `gripper.lost_hold_ms`(100)

#### 7. 시험

- 단위: 합성 거리열(노이즈 σ = 0.03, 제안값)에서 임계 교차당 전환 ≤ 1회. 히스테리시스와 손 상실 유지를 확인한다.
- 단위: R4-2 백스톱 비간섭.
- 단위: 그리퍼 켬 + 한계 누락 프로필 → 시작 거부.
- 재생: wt_sofie(수화라 엄지-검지 접촉이 잦다, 추정)에서 전환 횟수와 지연 분포를 본다.
- 동등성: `gripper.enabled=false`에서 골든 무변경.

#### 8. 합격 (제안값)

| ID | 기준 | 임계값 |
|---|---|---|
| A4-1 | 채터링 | 정지 손(열림/닫힘 유지 5 s)에서 전환 0회 |
| A4-2 | 지연 | p95 ≤ 100 ms |
| A4-3 | 무회귀 | 꺼짐 상태 전 테스트와 골든 동일 |

위험: MediaPipe 손가락 끝 깊이 노이즈. 정규화 비율이 깊이 축 오차에 얼마나 민감한지는 미측정이다.

크기: (a) **M**, (b) **L**(별도 명세).

---

### WP5. DrLabs 연동과 프레임워크 개선

이 절은 **목표, 순서, 합격 확인**만 정한다. 제어 알고리즘의 세부 설계는 하지 않는다(해당 항목 착수 시 별도 문서).

#### 1. 바뀐 전제 (2026-12-10 소유자 결정)

| 전제 | 내용 |
|---|---|
| DrLabs 수정 | `C:\drlabs_framework\DrLabs_Framework`를 수정할 수 있다. 수정은 그 저장소에서 하고, 그 저장소의 `CLAUDE.md`(존재만 확인함, 전체는 읽지 않음)와 기존 시험을 따른다. 수정 전에 읽는다 |
| ubp 동결 | ubp 관절 매핑, `configs/ubp.json` 수정, ubp ID·보율 정리, ubp 실기 기동은 **보류 (소유자 지시)**. 옛 초안의 `joint_map` 표(ubp 이름 대응)는 삭제했다 |
| 실하드웨어 | 당분간 **Dynamixel만**. 벤치 모터: XL430과 XL330 6개가 PC에 연결되어 있다(소유자 진술). XL430 개수는 아직 모른다(§7 Q16) |
| 시뮬 | 가능한 한 많은 참조 로봇을 시뮬로 다룬다(S3) |
| 실모터 | 메인 세션에서 소유자 승인으로, 단계적으로만 구동한다(S4). 서브에이전트·자동 실행(executor, team, autopilot, ralph) 금지 |

#### 2. 순서와 합격 확인

```
S0 시뮬 제어 확인 ──▶ S2 프레임워크 개선(항목별) ──▶ S3 시뮬 로봇 확대
        │                                                  │
        └──▶ S1 drlabs 퍼블리셔(시뮬 대상, §7 Q14 결정 후) ◀──┘
        └──▶ S4-1 읽기 전용 스캔 ──▶ S4-2 단일 모터 ──▶ S4-3 확장   (각 단계 소유자 승인)
```

**S0. 시뮬 제어 확인 (가장 먼저, 이 Windows PC)**

- 목표: DrLabs 시뮬 모터(`driver: "sim"`)와 DDS 경로로 시뮬 제어가 된다.
- 확인 항목: (1) `drlabs rt`를 이 PC에서 빌드·기동, (2) Python `cyclonedds`를 Python 3.11 환경에 설치, (3) 클라이언트로 `lowcmd`를 보내고 `lowstate`가 변하는지 왕복 확인.
- 알려진 막힘 후보(§2.5): DrLabs README가 Windows에서 CycloneDDS 빌드 가능 여부를 두 곳에서 다르게 적는다. Python `cyclonedds` 설치는 미검증이다.
- 실패하면: 원인을 층별로 가른다(빌드 → 설치 → 로컬 네트워크·DDS 설정 → 프로토콜). DrLabs 수정이 필요하면 수정한다. 그래도 안 되면 WSL/Linux 실행(같은 머신 또는 LAN)을 대안으로 소유자에게 보고한다.
- 합격: (a) 명령 → 상태 변화 왕복 로그, (b) `LowState`의 `period_ns`, `deadline_miss` 기록, (c) 다른 사람이 따라 할 수 있는 재현 절차. 합격하면 이 PC에서 "시뮬 제어 가능"이라고 쓴다. 호스트 시뮬 검증이다.

**S1. 이 저장소의 `drlabs` 퍼블리셔 (시뮬 대상)**

- 목표: `InterpolatingPublisherBase` 상속 퍼블리셔가 `LowCmd`를 100 Hz로 쓰고 `LowState`를 피드백으로 읽는다. 대상은 DrLabs 시뮬 모터다.
- **전제 미해결**: 비시뮬 퍼블리셔는 `HARDWARE_ROBOT_MODEL = "ubp"` 고정과 ubp 충돌 모델 sha 검사를 받는다(`core/teleop_step.py:68,320-360`, `config/self_collision.yaml:106-107`). ubp가 동결이므로, `drlabs` 퍼블리셔를 비시뮬로 두면 ubp 모델이 아닌 벤치·시뮬 로봇은 시작이 거부된다. 어떻게 할지는 소유자 결정이다(§7 Q14). 결정 전에는 S1을 시작하지 않는다.
- 유지할 불변 조건(옛 초안에서 가져옴): 퍼블리셔는 `faulted`를 세워 SafetyLayer `watchdog_tick`이 E-stop을 걸게 한다(`core/safety.py:1446-1455`). `current_joint_state()`는 블록하지 않는 캐시이고 오래되면 `{}`를 돌려준다. `FAULT_RESET`은 자동으로 보내지 않는다. 시작 시 `describe`와 설정(관절 목록, 한계, 속도 한계)을 대조해 어긋나면 거부한다. `seq`는 레코드마다 증가한다(`docs/RT.md:83-88`). DDS 클라이언트는 keepalive 스레드가 없다는 점을 전제로 퍼블리셔가 직접 갱신한다(§2.5).
- 합격: 가짜 DDS 전송 단위 시험(거부 규칙, 상태 전이, 자동 리셋 없음), S0 환경에서 mock 트래커 재생이 시뮬 모터를 추종, 장애 주입(`drlabs rt` 사망 시 이 저장소 E-stop 래치 시간, 이 저장소 사망 시 DrLabs 유지 진입 시간)을 측정해 기록. 임계값은 S0 측정 후 정한다.

**S2. 프레임워크 개선 (DrLabs 수정)**

개선 항목마다 같은 절차를 따른다: **현재 값 측정 → 변경 → 같은 방법으로 재측정 → 기존 시험 무회귀.** 측정 없는 최적화는 하지 않는다. 시뮬에서 먼저 하고, 실행 경로 변경은 `hw-safety-reviewer` 수준의 리뷰를 거친다(이 저장소 규칙 §6을 같은 기준으로 적용).

| 영역 | 목표 | 합격 확인(수준) |
|---|---|---|
| 통신 안전 | 링크 끊김·지연·순서 어긋남·한쪽 프로세스 사망에서 동작이 문서화된 정책과 일치. 알려진 격차: Python 클라이언트에 keepalive 스레드 없음(§2.5) | 장애 주입 시험(프로세스 종료, 링크 차단 대용, 지연)별 결과가 정책 표와 같다 |
| 제어 안전 | 한계 클램프(위치·속도·가속·토크), 추종 오차 트립, E-stop 정책이 시험으로 고정. 기본 `rt.on_estop`이 `release`라는 점의 위험은 팔 부하 단계 전에 결정(§7 Q10) | 한계 위반 명령 주입 시 클램프·트립이 동작하는 시험. 그리퍼 추종 오차 트립은 0으로 꺼야 한다는 조건(`docs/RT.md:120-135`)이 설정 검사로 강제되는지 확인 |
| 실시간성 | Windows 벤치 PC에서 tick 주기 지터와 `deadline_miss`를 측정하고 원인을 줄인다. 목표 수치는 **측정 후** 정한다(지금은 없음) | rate별 `period_ns`, `deadline_miss` 측정 보고서와 개선 전후 비교 |
| 제어 정확도 | 명령 대비 측정 위치(추종 오차), 지연, 보간 품질을 측정하고 개선 | 전후 추종 오차 수치 비교(같은 입력, 같은 모터 모델) |
| 새 제어 모드 | 토크·전류 제어와 그 외 현재 방식 대비 다른 제어 방식. 먼저 **현재 지원 범위를 확인**: `MotorCmd`에 `TORQUE(3)`가 정의돼 있고(`docs/RT.md:26-60`), Dynamixel README는 torque 모드를 적지만(`README.md:318`) `rt` 경로의 DRIVE에서는 Dynamixel이 `tau`를 적용하지 않는다고 되어 있다. Dynamixel의 전류 제어는 지금 `current_limit_ma`(Goal Current 상한) 옵션으로만 쓰인다(`README.md:323`). 서보의 전류 제어 지원 범위(XL330/XL430)는 제어표 확인 전까지 미확인이다 | 모드별로: 시뮬에서 동작·한계 시험 통과 → 실모터 단계(S4)에서 전류·토크 상한을 낮춰 단일 모터로 확인. 안전 한계(전류 상한, 시간 제한, 추종 이상 시 정지)가 모드 활성화의 선행 조건 |

**S3. 시뮬 로봇 확대**

- 목표: 이 저장소의 시뮬 참조 로봇(upperbody_sim, g1_upperbody, apollo_upperbody, booster_t1_upperbody, talos_upperbody)을 가능한 한 많이 DrLabs 시뮬 기술(JSON)로 만들어 같은 경로로 구동한다. 기술 파일은 WP0 레지스트리의 관절 목록에서 만든다. 어디에 둘지(이 저장소 `config/drlabs/` 또는 DrLabs `configs/`)는 착수 시 정한다.
- 제약 확인 항목: `LowCmd`의 모터 수 상한 64(`MotorCmd[64]`, §2.5)와 각 로봇 관절 수(미확인), 시뮬에 중력 부하 모델이 없다는 점(추정, §2.5).
- 합격: 로봇별로 (a) 기술 파일이 로드되고 `describe`의 관절 목록이 레지스트리와 일치, (b) 재생 추종 시험 통과 여부. 통과하지 못한 로봇은 사유와 함께 표로 남긴다(N/A를 통과로 바꾸지 않는다).

**S4. 실하드웨어(Dynamixel 벤치): 단계적, 메인 세션, 단계마다 소유자 승인**

| 단계 | 내용 | 합격 확인 |
|---|---|---|
| S4-0 준비 | XL430 개수, 서보 ID·보율·직렬 포트·어댑터(U2D2 여부), 전원 차단 방법을 소유자에게 확인한다. 현재 모두 미확인 | 벤치 기술 파일 초안이 소유자 확인을 받음 |
| S4-1 읽기 전용 스캔 | 버스 스캔으로 모델 번호, ID, 펌웨어, 현재 위치, 온도, 전압, 하드웨어 오류를 **읽기만** 한다. 토크 enable을 포함해 쓰기 명령을 보내지 않는다 | 발견된 서보 목록이 소유자 진술(XL430, XL330 6개)과 일치하거나 불일치가 기록됨. 쓰기 0건(로그로 확인) |
| S4-2 단일 모터, 낮은 한계 | 모터 1개, 부하·기구 연결 없음. 토크·전류·속도·이동 범위를 낮은 한계로 제한(수치는 S4-1 결과를 보고 소유자와 정한다. 지금은 제안값 없음). 같은 시나리오를 시뮬에서 먼저 통과시킨다. 소프트웨어 E-stop과 전원 차단이 동작하는지 먼저 확인 | 명령 대 측정 위치 기록, 트립·타임아웃·E-stop 동작 확인, 이상 시 즉시 토크 OFF 확인 |
| S4-3 확장 | 모터 수를 늘리고(XL330 여러 개 → XL430 포함) 그다음 기구를 붙인다. 단계마다 별도 승인 | 이전 단계 합격 + 단계별 승인 기록 |

공통 규칙: 각 단계 시작 전 (1) 소유자의 명시적 승인, (2) `hw-safety-reviewer` 통과, (3) 해당 시나리오의 시뮬 통과, (4) 전원을 끊을 수단 확보. 한 단계가 실패하면 앞 단계로 돌아간다. 이 규칙은 옛 WP5-G 전제(소유자 승인, 리뷰, 하드웨어 E-stop/STO, `rt.on_estop` 결정, 그리퍼 추종 오차 0, 팔 받침)를 벤치 모터 수준으로 옮긴 것이다. ubp 관련 전제(`joint_map` 실측, ID·보율 불일치 해소)는 보류다.

#### 3. 책임 분담 (현재 상태, 변경 가능)

| 기능 | 이 저장소 | DrLabs |
|---|---|---|
| 리타게팅, 자기충돌 회피·백스톱 | 담당 | 없음 |
| deadman, HOLD, 추적 상실 램프 | 담당 | 없음 |
| 관절 한계 | 소프트 한계(필터) + 기계 한계 클램프(SafetyLayer) | 최종 외피: 매 tick 위치·속도·가속·토크 클램프(`docs/RT.md`) |
| 전기·열·스톨·추종 오차 트립 | 없음 | 담당 |
| 소프트웨어 E-stop | `trigger_estop` → `on_estop` 훅 → LowCmd `FLAG_QUICK_STOP` | 래치 + `rt.on_estop` 정책 |
| 명령 감시 | 퍼블리셔 워커가 100 Hz로 송신 | `cmd_timeout_ms` 경과 시 `on_cmd_timeout`(hold) |
| 하드웨어 E-stop/STO | 둘 다 아님. 실기 단계에서 필수(`README.md:150`) | |

DrLabs를 고치면 이 표의 DrLabs 칸이 바뀔 수 있다. 바뀔 때 이 표와 `LowCmd`/`LowState` 계약(버전)을 같이 갱신한다.

#### 4. 위험

| 위험 | 대응 |
|---|---|
| Windows에서 CycloneDDS 빌드·설치 실패 | S0에서 가장 먼저 판정. 디버그·DrLabs 수정 허용 |
| 하드웨어 고정(ubp)과 벤치·시뮬 로봇의 충돌 | §7 Q14로 소유자 결정. 결정 전 S1 보류. 임의로 고정을 풀지 않는다 |
| 프레임워크 수정이 기존 DrLabs 동작을 깨뜨림 | 항목마다 전후 측정 + 기존 시험 무회귀 |
| 새 제어 모드(전류·토크)가 모터·기구를 손상 | 상한을 낮게 시작, 시뮬 먼저, 단일 모터, 소유자 승인 |
| 시뮬에 중력 부하 모델이 없어(추정) 낙하 정책을 검증할 수 없음 | 낙하·부하 항목은 실모터 단계로 넘긴다 |
| 벤치 모터 정보 부족(XL430 개수, ID, 보율) | S4-0에서 소유자 확인 |

크기: S0 **S**, S1 **M**, S2 **L**(영역별로 쪼갬), S3 **M**, S4는 단계별.

---

## 5. 단계와 순서

| 단계 | 작업 | 크기 | 선행 | 병렬 가능 |
|---|---|---|---|---|
| P0 | **WP6 카메라 소스 추상화** | M | — | WP0, WP5-S0, WP3-M과 병렬. WP1·WP2의 입력이 이 인터페이스를 쓰므로 가장 앞쪽 |
| P0 | WP0 레지스트리 | S | — | 예 |
| P0 | WP5-S0 시뮬 제어 확인(이 Windows PC) | S | — | 예 |
| P0 | WP3-M 측정 | M | — | 예 |
| P1 | WP1 녹화기와 변환기(깊이는 선택) | M–L | WP0(robot_type), WP6(프레임 번들) | WP2와 병렬 |
| P1 | WP2 벤치마크 | M | WP0 | WP1과 병렬. 메시 지표 칸은 WP3-M 이후 채움. 영상 입력은 WP6 영상 소스 권장(필수 아님) |
| P1 | WP5-S2 프레임워크 개선(영역별 순차) | L | S0 합격 | 예. 개선마다 측정 → 변경 → 재측정 |
| P1 | WP5-S3 시뮬 로봇 확대 | M | S0 합격, WP0 | S2와 병렬 |
| P1 | WP5-S4-0, S4-1 벤치 준비와 읽기 전용 스캔 | S | S0 합격, 소유자 승인 | 메인 세션만. 개발 작업과 병렬 가능하나 실장비 작업은 한 번에 하나 |
| P2 | WP4(a) 그리퍼 | M | WP1 스키마(joint_order) | WP5와 병렬 |
| P2 | WP5-S1 `drlabs` 퍼블리셔(시뮬 대상) | M | S0 합격, **§7 Q14 소유자 결정** | S2와 병렬 |
| P2 | WP5-S4-2 단일 모터 낮은 한계 | — | S4-1, 해당 시나리오 시뮬 통과, 소유자 승인, `hw-safety-reviewer` | 아니오 |
| P3 | WP3 추상화와 hybrid | L | WP3-M go 판정, 소유자 승인 | — |
| P3 | WP4(b) 손가락 | L | WP4(a) | 선택 |
| P3 | WP5-S4-3 확장(모터 수·기구) | — | S4-2, 단계별 소유자 승인 | 아니오 |
| 보류 | ubp 관련 모든 작업 | — | 소유자의 재요청 | 보류 (소유자 지시) |

병렬은 **개발 작업**의 병렬이다. 빌드, 평가 재생, 녹화 같은 무거운 작업은 개발 PC(RAM 15.7 GB)에서 한 번에 하나만 돌린다(§6).

---

## 6. 공통 규칙 (모든 WP)

1. **하드웨어 안전 리뷰**: `core/`, `cpp/src/`, 퍼블리셔 명령 경로(`publisher/*`의 `set_target`·`_emit`·`on_estop`·`current_joint_state`), 트래커의 `operator_reacquired` 경로, SafetyLayer 접근자 추가를 건드리는 diff는 `hw-safety-reviewer`를 통과해야 완료로 본다.
   - 이 명세에서 해당하는 것: WP1 관찰자 훅과 `_fb_snapshot` 접근자, WP3 추상화, WP4 그리퍼 한계, WP5 퍼블리셔·프레임워크 개선·실모터 단계, WP6 중 `source_lost` 경로와 소스 분리가 `operator_reacquired`·타임스탬프 경로를 건드리는 부분.
2. **검증 수준 표기**: 모든 결과는 "호스트 검증" 또는 "시뮬 검증"으로 적는다. 로봇·모터에서 돌리기 전에는 "실기 미검증"을 붙인다.
3. **조용한 대체 금지**:
   - 기능이 빠지면(인코더 없음, 충돌 모델 없음, 피드백 없음, 깊이 없음) 거부하거나 메타와 로그에 명시한다.
   - N/A를 0으로 바꾸지 않는다. 없는 깊이를 0 배열로 채우지 않는다.
   - 명령값을 측정값처럼 저장하지 않는다.
4. **모든 대기에 타임아웃**:
   - DDS describe 2 s, 첫 lowstate 1 s
   - writer 스레드 종료 5 s
   - 카메라 소스 `read(timeout)`
   - 클립 다운로드 연결과 읽기
   - 외부 프로세스(`drlabs rt`) 시작 확인
   - 모두 제안값이다.
5. **커밋 규칙**: `[태그] 한 줄 요약 — 세부 변경 사항` 형식. 한국어, 72자 이내. AI 서명이나 트레일러는 넣지 않는다. 골든을 다시 만들면 커밋 본문에 사유를 적는다(`cpp/README.md:66-67`).
6. **무거운 작업은 하나씩**: 빌드, 평가 재생, 녹화 처리량 측정, WP3-M 측정은 동시에 돌리지 않는다.
7. **임계값**: 이 문서의 수치는 제안값이다. 확정할 때 측정 근거를 해당 설정 파일 주석에 남긴다. 기존 관행은 `config/self_collision.yaml` 머리말과 같다.
8. **DrLabs 저장소**: 2026-12-10부터 수정할 수 있다. 수정은 DrLabs 저장소 안에서만 하고, 이 저장소와 맞물리는 계약(`LowCmd`/`LowState` 메시지, `describe` 프로토콜 버전)을 바꾸면 이 저장소 쪽 변경과 함께 기록한다. DrLabs 커밋 해시는 시작 로그와 녹화 메타에 남긴다.
9. **ubp 동결**: 소유자 재요청 전까지 ubp 모델·URDF·충돌 형상·관절 매핑·배선·실기 기동 작업을 하지 않는다. 어떤 WP의 작업이 ubp 변경을 요구하면 멈추고 §7로 올린다.
10. **실모터 작업**은 메인 세션에서만, 소유자 승인 후, WP5-S4의 단계 순서대로 한다. 서브에이전트나 자동 실행 모드로 하지 않는다.

---

## 7. 미해결 질문 (소유자 결정 필요, 권장 답 포함)

답이 난 질문은 지웠다(2026-12-10): 옛 Q10(WP5 스파이크가 Windows에서 실패하면 → DrLabs 수정이 허용되어 WP5-S0 디버그로 흡수), 옛 Q11(ubp `rate_hz` → ubp 보류), 옛 Q12(ubp 배선 기준 → ubp 보류). 번호를 다시 매겼다.

| # | 질문 | 왜 중요한가 | 권장 답 |
|---|---|---|---|
| Q1 | 시연 데이터의 1차 대상 로봇은? | WP1 `joint_order`와 그리퍼 모델이 갈린다 | G1(충돌 모델 있음, 팔만)으로 시작한다. 그리퍼 데이터는 WP4 이후 TALOS |
| Q2 | 녹화 fps를 카메라와 같은 30으로 할까? | LeRobot은 고정 fps를 요구한다 | 30. 명령은 그보다 빠르지만 관측(영상)이 30이다 |
| Q3 | 깊이 영상을 LeRobot 데이터셋에도 넣을까? | 지원 여부 미확인, 용량 큼, 웹캠은 깊이 없음 | 깊이가 있는 소스에서는 원시에 항상 저장하고 LeRobot에는 기본 제외(옵션) |
| Q4 | C++ 앱 경로에도 녹화가 필요한가? | C++ 동등성 범위가 커진다 | 아니오(현 단계). Python 경로로 데이터 수집 |
| Q5 | Hugging Face Hub 업로드를 할 것인가? | 영상 속 운영자 얼굴(개인정보), 클립 라이선스 상속 | 로컬만. 업로드는 별도 결정 |
| Q6 | WP2 새 지표 중 게이트(PASS/FAIL)로 올릴 것은? | CRITERIA.md 결정 기록 필요 | 처음엔 모두 INFO. 3개 로봇 결과를 본 뒤 `selfcol.penetration_frac`만 승격 |
| Q7 | 실기 추적 상실 시 그리퍼 기본 동작: 유지 또는 열림? | 물체 낙하와 손가락 끼임이 서로 반대 방향의 위험 | 유지(`safe_pose`에서 제외). 실기 단계에서 재검토 |
| Q8 | 시뮬 그리퍼 모델: TALOS 되살림 또는 upperbody_sim 추가? | 충돌 모델과 골든 연쇄 영향 | TALOS. (옛 질문의 ubp.xml 그리퍼 부분은 ubp 보류로 뺐다) |
| Q9 | WP4를 C++ 앱에 이식하는 시점 | IPC 프로토콜 변경 필요 | 실모터를 이 저장소 파이프라인에 연결하기 직전에 판단. 그 전에는 C++에서 그리퍼 켜면 거부 |
| Q10 | 벤치·실기 DrLabs `rt.on_estop` 정책 | 기본 `release`는 중력 부하 관절 낙하 | 단일 모터(부하 없음) 단계는 기본값으로 시험. 팔 등 부하를 붙이는 단계 승인 전에 정한다. 권장 출발점: 팔 `hold`, 그리퍼 `release`. 모터·전원 결함은 DrLabs가 항상 release한다 |
| Q11 | WP3-M이 no-go면 TALOS를 계속 지원할까? | 비용 대비 효과 | 벤치마크에는 `N/A(사유)`로 남기고 데이터 수집 대상에서는 뺀다 |
| Q12 | stall 알고리즘 수정(WP3 6절)을 언제 할까? | 회피 출력과 골든이 바뀐다 | WP2 지표로 빈도를 본 뒤 결정. 지금은 표시만 |
| Q13 | DrLabs `describe`의 `protocol` 기대값과 `cyclonedds` 버전 고정은 누가 관리하나? | 두 저장소 사이 계약. DrLabs가 수정 가능해져 양쪽이 같이 바뀐다 | 이 저장소 설정에 기대값을 고정하고 DrLabs 커밋 해시를 로그로 남긴다. DrLabs가 메시지·프로토콜을 바꾸면 버전을 올리고 이 저장소 시험이 거부로 알려준다 |
| Q14 | **하드웨어 고정(`HARDWARE_ROBOT_MODEL="ubp"`)과 DrLabs 경유 시험의 관계는?** 비시뮬 퍼블리셔는 ubp 고정·ubp 충돌 모델 sha를 요구한다(`core/teleop_step.py:68,320-360`). ubp가 동결이므로 `drlabs` 퍼블리셔를 비시뮬로 두면 ubp가 아닌 로봇·벤치 모터는 시작이 거부된다 | WP5-S1과 이 저장소 파이프라인을 통한 실하드웨어 시험이 여기에 걸린다. 고정을 임의로 풀면 안전 규칙이 약해진다 | 선택지: (a) 실하드웨어 벤치 시험(S4)은 이 저장소 파이프라인 없이 DrLabs 클라이언트·CLI만으로 한다. 코어 변경이 없다. (b) 나중에 `core/` 변경으로 벤치용 별도 하드웨어 프로필을 만든다(`hw-safety-reviewer` 필수). 권장: (a)로 시작하고, S1(시뮬 대상)은 (b)의 설계가 정해질 때까지 보류 |
| Q15 | 웹캠(깊이 없음) 사용 시 허용하는 정확도·지연의 하한은? 어떤 웹캠(모델, 해상도, fps)을 쓰는가? | 깊이 없을 때 품질이 얼마나 떨어지는지는 미측정이다(WP6 3절) | 수치는 측정 후 정한다. 첫 기준: 같은 영상 클립에서 RealSense 깊이 경로와 MediaPipe 월드 랜드마크 경로의 평가 게이트(A1–A11) 차이를 보고하고 그 차이를 보고 소유자가 결정 |
| Q16 | 벤치 모터 정보: XL430 개수, 서보 ID·보율, 직렬 어댑터·포트, 전원 차단 방법은? | S4-0 준비에 필요. 지금 XL330 6개와 XL430(개수 미정)만 안다 | 소유자가 알려주거나, S4-1 읽기 전용 스캔으로 확인(승인 후) |
| Q17 | `pyrealsense2`를 필수 의존성에서 선택 extra로 옮겨도 되는가? | 웹캠만 쓰는 설치를 가능하게 한다(WP6 R6-8). 기존 설치 안내가 바뀐다 | 예. README 설치 절을 같이 고친다 |

프로젝트 이름은 바뀔 예정이다(이름 미정). 이 문서와 코드 어디도 바꾸지 않았다. 이름이 정해지면 바꿀 후보는 저장소 이름·URL, README 제목과 인용(`README.md:3,566-568`), `pyproject.toml:8`의 설명(RealSense D435i 문구는 WP6 이후 맞지 않게 된다), 이 문서 제목이다.

---

## 8. 출처

### 8.1 이 저장소 (이번 작성 중 열어 읽음)

`README.md`, `pyproject.toml`, `core/types.py`, `core/teleop_step.py`(68, 170-430, 651-760), `core/safety.py`(532-560, 600-650, 728-817, 995-1020, 1316-1455), `core/self_collision.py`(정의 목록, 77-113), `publisher/base.py`, `publisher/mujoco_publisher.py`, `publisher/mock_publisher.py`, `publisher/dynamixel_publisher.py`(215-245, 정의 목록), `app/main.py`(463-632, 검색), `app/record.py`, `tracker/realsense_tracker.py`(240-370), `tracker/hand_backend.py`(1-135), `config/publisher.yaml`, `config/self_collision.yaml`, `config/tracker.yaml`(검색), `tools/eval_video/clips.json`, `tools/eval_video/eval_talos.yaml`, `tools/eval_video/metrics.py`(검색), `tools/eval_video/run_eval.py`(검색), `tools/eval_video/CRITERIA.md`(검색), `models/collision/*.json`(캡슐 집계), `models/apollo/README.md`(검색), `models/talos/README.md`(검색), `models/booster_t1/README.md`(검색), `cpp/README.md`, `cpp/include/itu/self_collision.hpp`(검색)

2026-12-10 개정에서 추가로 열어 읽음: `tracker/base.py`, `tracker/body_backend.py`(50-356), `tracker/realsense_tracker.py`(36-420), `config/tracker.yaml`(전체), `config/default.yaml`(검색), `app/main.py`(165-345, 검색), `app/check_camera.py`·`viz_camera.py`·`debug_imu.py`(import 검색만), `core/aligner.py`(120-134), `tools/eval_video/run_eval.py`(78-320, 1170-1280), `tools/eval_video/clips.json`(검색), `pyproject.toml`(검색).

### 8.2 DrLabs_Framework (2026-12-09 읽은 시점 HEAD 8981284. 2026-12-10부터 수정 가능)

`README.md`, `docs/RT.md`, `docs/ROBOT.md`(60-134, 검색), `tools/drlabs_client/README.md`, `tools/drlabs_client/drlabs_client/client.py`(1-135, 검색), `tools/drlabs_client/drlabs_client/motion.py`(검색), `tools/ros2/drlabs_msgs/msg/{LowCmd,MotorCmd,LowState,MotorState,Describe}.msg`, `configs/ubp.json`, `configs/ubp15.json`·`humanoid_arm.json`·`sim26.json`·`sim_arm.json`(요약)

2026-12-10 개정에서 추가로 읽음: `README.md`(312-331, Dynamixel 절), `configs/` 파일 목록(내용은 열지 않음), `CLAUDE.md`(검색 결과 일부만). DrLabs 저장소는 수정하지 않았다.

### 8.3 외부 문서 (2026-12-09 접근)

- LeRobot(데이터셋 형식 **v3.0**, `CODEBASE_VERSION = "v3.0"`, `lerobot >= 0.4.0`). main 브랜치 기준이며, 설치할 릴리스와의 차이는 미확인이다.
  - https://huggingface.co/docs/lerobot/lerobot-dataset-v3
  - https://huggingface.co/docs/lerobot/installation
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/datasets/utils.py
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/datasets/lerobot_dataset.py
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/datasets/dataset_metadata.py
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/datasets/dataset_writer.py
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/datasets/feature_utils.py
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/configs/video.py
  - https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/utils/constants.py
- MuJoCo
  - https://raw.githubusercontent.com/google-deepmind/mujoco/main/include/mujoco/mujoco.h (`mj_geomDistance` 선언)
  - https://raw.githubusercontent.com/google-deepmind/mujoco/main/doc/computation/index.rst (메시 충돌은 볼록 껍질, 비볼록은 분해 필요)
  - 실패: https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html (HTTP 429)
