"""
접촉 센서: Isaac Lab ContactSensor 에서 상대 부위별 접촉력 (force_matrix) 만 물리 스텝마다 갱신

Isaac Lab 기본 갱신은 센서마다, 물리 스텝마다
  갱신할 env 찾기 (nonzero -> GPU->CPU 동기화), 합력 (net_forces) 읽고 history 굴림, force_matrix 읽고 history 굴림 (env_ids 인덱싱)
을 하고 .data 를 읽을 때마다 다시 nonzero 동기화가 난다. 우리 센서는 update_period = 0 이라 매번 모든 env 가 갱신 대상이고
학습이 쓰는 값은 force_matrix_w_history 뿐이라, 그 값만 같은 PhysX 함수·같은 dt 로 읽어 같은 방식으로 굴린다 (결과 동일)
force_matrix_w 는 history[:, 0] (가장 최근) 의 view

테스트용 기능 (접촉 지점 track_contact_points, 화면 표시 debug_vis, 합력·자세·공중 시간) 이 켜져 있으면 Isaac Lab 갱신을 그대로 씀
"""

from __future__ import annotations

from isaaclab.sensors import ContactSensor        # pyright: ignore[reportMissingImports]


class DrumContactSensor(ContactSensor):
    def _initialize_impl(self):
        super()._initialize_impl()
        if self.cfg.history_length < 1 or len(self.cfg.filter_prim_paths_expr) == 0:
            raise ValueError("DrumContactSensor 는 filter_prim_paths_expr 와 history_length >= 1 이 필요합니다")
        self._data.force_matrix_w = self._data.force_matrix_w_history[:, 0]      # 가장 최근 = history 0번 칸 (view)

    def _force_matrix_only(self) -> bool:
        c = self.cfg
        return not (c.track_contact_points or c.track_pose or c.track_air_time or self._is_visualizing)

    def update(self, dt: float, force_recompute: bool = False):
        # 물리 스텝마다 (InteractiveScene.update)
        if not self._force_matrix_only():
            super().update(dt, force_recompute)
            return
        fm = self.contact_physx_view.get_contact_force_matrix(dt=self._sim_physics_dt)
        h = self._data.force_matrix_w_history                                   # (N, D, B, F, 3), 0 이 가장 최근
        h[:] = h.roll(1, dims=1)
        h[:, 0] = fm.view(h.shape[0], h.shape[2], h.shape[3], 3)

    @property
    def data(self):
        if not self._force_matrix_only():
            return super().data
        return self._data
