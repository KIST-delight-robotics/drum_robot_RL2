"""
Single GPU + Multi Process: 여러 CPU 프로세스가 GPU 하나에 각자 연산을 넣으면서 하나의 강화학습을 함

프로세스 사이
  제어 (CPU)   ControlChannel: gloo, 핸들 교환·barrier 만 (텐서 데이터는 안 보냄, skrl 분산 학습과 무관)
  데이터 (GPU) SharedTensors: CUDA IPC 로 같은 GPU 메모리를 여러 프로세스가 직접 읽고 씀 (CPU 복사 없음)
  완료 (GPU)   ProcessEvents: rank 별 IPC 이벤트. 쓴 쪽이 기록, 읽는 쪽이 GPU 스트림에서 기다림
  커널 동시 실행 MpsDaemon: MPS (서로 다른 프로세스의 커널이 같은 GPU 에서 동시에 돎)

동기화 규칙 (scripts/tests/ipc_sync_test.py 로 검증)
  1) 쓰기 -> 자기 이벤트 기록 -> barrier -> (읽는 쪽) 상대 이벤트를 GPU 에서 기다림 -> 읽기
     barrier 는 CPU 가 명령을 다 넣었다는 뜻일 뿐 GPU 완료가 아님 -> 이벤트 대기 없이 읽으면 race
  2) 이벤트는 만든 프로세스만 기록, 다른 프로세스는 기다리기만
  3) 다시 쓰기 전에 읽는 쪽의 "다 읽음" 이벤트를 기다림 (덮어쓰기 방지)

control_channel.py  ControlChannel  gloo 제어 채널
shared_tensors.py   SharedTensors   CUDA IPC 공유 텐서 (한 rank 가 할당, 나머지가 엶)
process_events.py   ProcessEvents   rank 별 IPC 이벤트
mps_daemon.py       MpsDaemon       GPU 하나 전용 MPS 데몬 (사용자 전용 파이프 디렉터리)
"""
