"""
화면 표시 (GUI 확인용, 학습 결과와 무관): 드럼 색 = 다가오는 음표, 빨간 공 = 이번 스텝 타격 지점
enable_visualization = False (학습 기본) 이면 아무것도 만들지도 계산하지도 않음
"""

from __future__ import annotations

import torch                        # pyright: ignore[reportMissingImports]
import isaaclab.sim as sim_utils    # pyright: ignore[reportMissingImports]
import omni.usd                     # pyright: ignore[reportMissingImports]
from pxr import UsdGeom, Gf         # pyright: ignore[reportMissingImports]

from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]


@configclass
class VisualizerCfg:
    enable_visualization: bool = False

    drum_radius: float = 0.1
    drum_height: float = 0.01
    drum_near_color: tuple = (1.0, 1.0, 0.0)        # 매칭 범위 안에 음표가 있음
    drum_far_color: tuple = (0.2, 0.2, 0.0)         # 미리보기 안에 음표가 있음
    drum_base_color: tuple = (0.2, 0.2, 0.2)        # 음표 없음

    hit_marker_radius: float = 0.05
    hit_marker_color: tuple = (1.0, 0.0, 0.0)
    hit_marker_hidden_position: tuple = (0.0, 0.0, -1.0)


class Visualizer:
    NONE, FAR, NEAR = 0, 1, 2       # 드럼 표시 상태

    def __init__(self, cfg: VisualizerCfg, drum_names: list[str], num_envs: int, near_time: float):
        # near_time: 다음 음표까지 남은 시간 (0~1 정규화) 이 이 값 이하면 "가까움"
        self.cfg = cfg
        self.enabled = cfg.enable_visualization
        if not self.enabled:
            return
        self.num_envs, self.num_drums = num_envs, len(drum_names)
        self.near_time = near_time
        self.drum_colors = [Gf.Vec3f(*map(float, c)) for c in (cfg.drum_base_color, cfg.drum_far_color, cfg.drum_near_color)]   # 상태 번호 순
        self.hidden_pos = Gf.Vec3f(*map(float, cfg.hit_marker_hidden_position))

        # prim 을 env 마다 만들고 위치·색 핸들을 캐시: [드럼][env], [손][env]
        stage = omni.usd.get_context().get_stage()
        sphere = sim_utils.SphereCfg(radius=cfg.hit_marker_radius)
        self.drum_pos_ops, self.drum_color_ops = [], []
        for name in drum_names:
            ops = [self._make_marker(stage, i, name, "cylinder", cfg.drum_base_color) for i in range(num_envs)]
            self.drum_pos_ops.append([o[0] for o in ops])
            self.drum_color_ops.append([o[1] for o in ops])
        self.marker_pos_ops = [[self._make_marker(stage, i, f"hit_marker_{a}", "sphere", cfg.hit_marker_color, sphere)[0]
                                for i in range(num_envs)] for a in range(2)]

        # 지난 표시 상태: 바뀐 것만 USD 에 씀
        self.drum_state = [[None] * num_envs for _ in drum_names]       # [드럼][env]
        self.marker_shown = [[True] * num_envs for _ in range(2)]       # [손][env] (처음엔 숨기도록 True)

    def step(self, next_hits: torch.Tensor, tip_pos: torch.Tensor, hit_per_arm: torch.Tensor):
        # next_hits: (N, K, M+2) 다음 음표 (multi-hot M, 남은 시간, 있음) / tip_pos: (N, 2, 3) env 좌표 / hit_per_arm: (N, 2, M)
        if not self.enabled:
            return
        M = self.num_drums
        hits = (next_hits[:, :, :M] > 0.5) & (next_hits[:, :, M + 1:M + 2] > 0.5)    # (N, K, M) 유효한 음표
        near_t = (next_hits[:, :, M] <= self.near_time)[:, :, None]                   # (N, K, 1)
        near = (hits & near_t).any(dim=1)                                             # (N, M)
        far = (hits & ~near_t).any(dim=1)
        state = torch.where(near, self.NEAR, torch.where(far, self.FAR, self.NONE)).T.tolist()   # [드럼][env], GPU -> CPU 한 번
        hit = hit_per_arm.any(dim=2).T.tolist()                                       # [손][env]
        tip = tip_pos.transpose(0, 1).tolist()                                        # [손][env][xyz]

        for m in range(M):
            for i, s in enumerate(state[m]):
                if s != self.drum_state[m][i]:
                    self.drum_color_ops[m][i].Set([self.drum_colors[s]])
                    self.drum_state[m][i] = s
        for a in range(2):
            for i, h in enumerate(hit[a]):
                if h:
                    self.marker_pos_ops[a][i].Set(Gf.Vec3f(*tip[a][i]))
                elif self.marker_shown[a][i]:
                    self.marker_pos_ops[a][i].Set(self.hidden_pos)
                self.marker_shown[a][i] = h

    def reset(self, drum_pos: torch.Tensor):
        # drum_pos: (N, M, 3) 드럼 윗면 중심 (env 좌표)
        if not self.enabled:
            return
        pos = drum_pos.transpose(0, 1).tolist()                                       # [드럼][env][xyz]
        for m in range(self.num_drums):
            for i in range(self.num_envs):
                self.drum_pos_ops[m][i].Set(Gf.Vec3f(*pos[m][i]))

    def _make_marker(self, stage, env_i: int, node_name: str, shape: str, color, sphere_cfg=None):
        # /World/envs/env_i/_viz/<node_name>/<shape> 를 만들고 (있으면 재사용) 위치 op, 색 primvar 를 돌려줌
        xform_path = f"/World/envs/env_{env_i}/_viz/{node_name}"
        stage.DefinePrim(f"/World/envs/env_{env_i}/_viz", "Xform")
        stage.DefinePrim(xform_path, "Xform")
        geom_path = f"{xform_path}/{shape}"
        if not stage.GetPrimAtPath(geom_path).IsValid():
            if shape == "sphere":
                sphere_cfg.func(geom_path, sphere_cfg)
            else:
                stage.DefinePrim(geom_path, "Cylinder")
                cyl = UsdGeom.Cylinder(stage.GetPrimAtPath(geom_path))
                cyl.CreateRadiusAttr().Set(self.cfg.drum_radius)
                cyl.CreateHeightAttr().Set(self.cfg.drum_height)

        xf = UsdGeom.Xformable(stage.GetPrimAtPath(xform_path))
        ops = xf.GetOrderedXformOps()
        if ops and ops[0].GetOpType() == UsdGeom.XformOp.TypeTranslate:
            t_op = ops[0]
        else:
            xf.ClearXformOpOrder()
            t_op = xf.AddTranslateOp()

        gprim = UsdGeom.Gprim(stage.GetPrimAtPath(geom_path))
        pv = gprim.GetDisplayColorPrimvar() or gprim.CreateDisplayColorPrimvar()
        pv.Set([Gf.Vec3f(*map(float, color))])
        return t_op, pv
