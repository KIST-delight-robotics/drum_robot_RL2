"""
DrumRobotEnv 의 시뮬레이터 쪽 처리: Isaac Lab 에 붙는 부분 (장면, 센서, 관절 읽고 쓰기, 모터 경로, 랜덤화, 관측)
드럼 연주 규칙 (악보, 판정, 손 배정, 보상) 은 components/ — 시뮬레이터를 모름. 둘을 잇는 건 drumrobot_env.py 뿐

scene.py           장면 설정·구성 (로봇 USD·액추에이터, 드럼, 접촉 센서)
contact.py         접촉 센서: 상대 부위별 접촉력만 물리 스텝마다 갱신 (Isaac Lab 기본 갱신의 동기화·불필요한 읽기 제거)
robot_interface.py 로봇 관절 읽고 쓰기: USD 관절각 <-> 로봇 관절각 (방향 부호), 관절 제한, 리셋 자세
action.py          행동 -> 누적 관절 목표 (정책 인터페이스: 실기 호스트도 같은 식)
motor.py           실기 모터 경로: 관절각 <-> 모터각, 엔코더·명령 해상도, 명령 지연
randomization.py   도메인 랜덤화: 명령 지연 값, 외란 토크, 드럼 재질, 드럼 위치 노이즈 (학습에서만, 배포 코드와 무관)
sensing.py         스틱 끝 위치·속도, 접촉 지점, 드럼 접촉력, 자기 충돌 (센서·로봇 상태 읽기)
sim_inputs.py      보상·관측 입력: 물리 엔진 값 (관절, 손목 자세·속도) 을 고정 주소 버퍼로 복사 (CUDA Graph 입력)
substep_record.py  물리 스텝별 기록 (StickHitDetector 입력)
observation.py     관측: 노이즈·양자화·손목 차분 속도, 목표 각도, 정규화·묶기
step_graph.py      보상·관측 계산 CUDA Graph (캡처 한 번, 매 스텝 replay. cfg 기본 끔)
visualizer.py      화면 표시 (다음 음표·타격 마커)
"""
