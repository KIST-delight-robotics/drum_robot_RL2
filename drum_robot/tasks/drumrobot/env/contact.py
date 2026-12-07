"""
접촉 센서: Isaac Lab ContactSensor 에서 상대 부위별 접촉력 (force_matrix) 만 물리 스텝마다 갱신

Isaac Lab 기본 갱신은 센서마다, 물리 스텝마다
  갱신할 env 찾기 (nonzero -> GPU->CPU 동기화), 합력 (net_forces) 읽고 history 굴림, force_matrix 읽고 history 굴림 (env_ids 인덱싱)
을 하고 .data 를 읽을 때마다 다시 nonzero 동기화가 난다. 우리 센서는 update_period = 0 이라 매번 모든 env 가 갱신 대상이고
학습이 쓰는 값은 force_matrix_w_history 뿐이라, 그 값만 같은 PhysX 함수·같은 dt 로 읽어 같은 방식으로 굴린다 (결과 동일)

ContactForceGroup: 상대 수가 같은 센서 여러 개를 PhysX contact view 하나로 읽음
  PhysX get_contact_force_matrix 는 부를 때마다 안에서 GPU 동기화 2번 -> 센서마다 부르면 센서 수 x 물리 스텝 수 만큼 동기화
  그룹 view 로 한 번 읽고, 그룹 history 버퍼 하나를 제자리에서 굴림. 각 센서의 force_matrix_w_history 는 이 버퍼의 view
  그룹 view 의 센서·상대 순서가 센서별 view 를 이어 붙인 것과 같은지 만들 때 확인 (다르면 예외)
  버퍼 주소는 만들 때 한 번 정해지고 바뀌지 않음 (보상·관측 CUDA Graph 가 이 주소를 읽음)

테스트용 기능 (접촉 지점 track_contact_points, 화면 표시 debug_vis, 합력·자세·공중 시간) 이 그룹 안 센서 하나라도 켜져 있으면
그룹 전체가 Isaac Lab 갱신을 그대로 씀
"""

from __future__ import annotations

import torch
from isaaclab.sensors import ContactSensor        # pyright: ignore[reportMissingImports]


class ContactForceGroup:
    def __init__(self, members: list[DrumContactSensor]):
        # members: 상대 (filter) 수가 같은 센서들. 이 순서로 그룹 view 의 센서 칸이 이어짐. 시뮬레이션 시작 전에 만듦
        self.members = members
        for i, m in enumerate(members):
            m.group, m.group_index = self, i
        self.ready: set[int] = set()
        self.view = None
        self.history: torch.Tensor | None = None      # (N, H, 센서 수, 상대 수, 3), 0 이 가장 최근

    def member_initialized(self, index: int):
        # 센서마다 시뮬레이션 시작 때 (_initialize_impl 끝) -> 모두 준비되면 그룹 view·버퍼를 만듦
        self.ready.add(index)
        if len(self.ready) == len(self.members):
            self._build()

    def _build(self):
        ms = self.members
        lead = ms[0]
        n_filters = {m.contact_physx_view.filter_count for m in ms}
        if len(n_filters) != 1 or len({m.cfg.history_length for m in ms}) != 1:
            raise ValueError("ContactForceGroup: 상대 수와 history_length 가 같은 센서만 한 그룹으로 읽음")
        if any(m.num_bodies != 1 for m in ms):
            raise ValueError("ContactForceGroup: 센서마다 부위 1개만 지원")
        self.view = lead._physics_sim_view.create_rigid_contact_view(
            [m.cfg.prim_path.replace(".*", "*") for m in ms],
            filter_patterns=[[f.replace(".*", "*") for f in m.cfg.filter_prim_paths_expr] for m in ms],
        )
        # 순서 확인: 그룹 view = 센서별 view 를 센서 순서대로 이어 붙인 것 (센서 안은 env 순서, 센서마다 자기 상대 순서)
        want_s = [p for m in ms for p in m.contact_physx_view.sensor_paths]
        want_f = [p for m in ms for p in m.contact_physx_view.filter_paths]
        if list(self.view.sensor_paths) != want_s or list(self.view.filter_paths) != want_f:
            raise RuntimeError("ContactForceGroup: 그룹 view 의 센서·상대 순서가 센서별 view 와 다름")
        N, H, F = lead.num_instances, lead.cfg.history_length, n_filters.pop()
        self.shape = (len(ms), N, F, 3)               # 그룹 view 결과 배치: 센서, env, 상대
        self.history = torch.zeros(N, H, len(ms), F, 3, device=lead.device)
        self.dt = lead._sim_physics_dt
        for i, m in enumerate(ms):
            m._data.force_matrix_w_history = self.history[:, :, i:i + 1]               # (N, H, 1, F, 3) view
            m._data.force_matrix_w = m._data.force_matrix_w_history[:, 0]            # 가장 최근 (view)

    def fast(self) -> bool:
        # 모든 센서가 force_matrix 만 씀 (테스트용 기능 꺼짐) -> 그룹으로 읽음
        return all(m._force_matrix_only() for m in self.members)

    def read(self):
        # 물리 스텝마다 한 번: history 를 한 칸씩 뒤로 (오래된 칸부터 제자리 복사) -> 0 번 칸에 이번 접촉력
        h = self.history
        for k in range(h.shape[1] - 1, 0, -1):
            h[:, k].copy_(h[:, k - 1])
        fm = self.view.get_contact_force_matrix(dt=self.dt)                         # (센서 수 x N, F, 3)
        h[:, 0].copy_(fm.view(self.shape).transpose(0, 1))


class DrumContactSensor(ContactSensor):
    # ContactForceGroup 에 속해야 함 (그룹이 group, group_index 를 붙임)
    group: ContactForceGroup
    group_index: int

    def _initialize_impl(self):
        super()._initialize_impl()
        if self.cfg.history_length < 1 or len(self.cfg.filter_prim_paths_expr) == 0:
            raise ValueError("DrumContactSensor 는 filter_prim_paths_expr 와 history_length >= 1 이 필요합니다")
        self.group.member_initialized(self.group_index)

    def _force_matrix_only(self) -> bool:
        c = self.cfg
        return not (c.track_contact_points or c.track_pose or c.track_air_time or self._is_visualizing)

    def update(self, dt: float, force_recompute: bool = False):
        # 물리 스텝마다 (InteractiveScene.update, 센서 등록 순서). 그룹 첫 센서가 그룹 전체를 읽음
        if not self.group.fast():
            super().update(dt, force_recompute)
            return
        if self.group_index == 0:
            self.group.read()

    @property
    def data(self):
        if not self.group.fast():
            return super().data
        return self._data
