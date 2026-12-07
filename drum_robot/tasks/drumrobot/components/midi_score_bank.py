"""
MIDI 악보 모음: MIDI 파일 -> 한 마디씩 잘라 에피소드 길이 악보 (S, T, M) + 고를 때 쓰는 가중치
값 = 음표 세기 1~7 (0 = 없음). 한 스텝에 3타 이상인 마디는 손 2개로 못 쳐서 뺌
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mido import MidiFile   # pyright: ignore[reportMissingImports]
import torch                # pyright: ignore[reportMissingImports]


@dataclass
class MidiScoreCfg:
    midi_folder_path: str = str(Path(__file__).resolve().parents[3] / "MIDIs")   # drum_robot/MIDIs

    slow_factor: float = 1.5        # slow_factor=2 -> 0.5배속 / slow_factor=0.5 -> 2배속

    note_to_drum_idx: dict = field(default_factory=lambda: {
        "Acoustic Snare": 0,
        "Electric Snare": 0,
        "Side Stick": 0,    # 임시로 스네어 타격

        "Low Floor Tom": 1,
        "High Floor Tom": 1,
        
        "Low Tom": 2,
        "Low-Mid Tom": 2,

        "Hi Mid Tom": 3,
        "High Tom": 3,

        "Closed Hi Hat": 4,
        "Open Hi-Hat": 4,
        
        "Ride Cymbal 1": 5,
        "Ride Cymbal 2": 5,
        "Ride Bell": 5,     # 임시로 라이드 타격

        "Crash Cymbal 1": 7,    # 왼쪽 크러시
        "Crash Cymbal 2": 7,
        "Chinese Cymbal": 6,    # 임시로 오른쪽 크러시 타격
        "Splash Cymbal": 6,

        # 알 수 없는 거
        "Tom(22)": 3,
        "Tom(26)": 3,   # 확인 필요
    })
    pedal_instruments: tuple = (    # 페달로 타격하는 경우 예외 처리 (tuple: env cfg 에 끼워 hydra 로 다루려면 set 은 안 됨)
        "Acoustic Bass Drum",
        "Bass Drum 1",
        "Pedal Hi-Hat",
        "58",   # 뭔지 모르겠음
    )

    selection_strength: float = 0.0     # 마디 고르기: 0 = 균등, 클수록 점수(드럼 수·바뀜·스네어 외) 높은 마디 위주 (0 <= 값 < 1)


class MidiScoreBank:
    KEY_MAP = {                                     # General MIDI 타악기 키 번호 -> 악기 이름
        35: "Acoustic Bass Drum",
        36: "Bass Drum 1",
        37: "Side Stick",
        38: "Acoustic Snare",
        39: "Hand Clap",
        40: "Electric Snare",
        41: "Low Floor Tom",
        42: "Closed Hi Hat",
        43: "High Floor Tom",
        44: "Pedal Hi-Hat",
        45: "Low Tom",
        46: "Open Hi-Hat",
        47: "Low-Mid Tom",
        48: "Hi Mid Tom",
        49: "Crash Cymbal 1",
        50: "High Tom",
        51: "Ride Cymbal 1",
        52: "Chinese Cymbal",
        53: "Ride Bell",
        54: "Tambourine",
        55: "Splash Cymbal",
        56: "Cowbell",
        57: "Crash Cymbal 2",
        59: "Ride Cymbal 2",
        22: "Tom(22)",
        26: "Tom(26)",
        58: "58",
    }

    def __init__(self, cfg: MidiScoreCfg, num_drums: int, episode_length_step: int, step_dt: float,
                 hit_window_step: int, start_offset_steps: int, device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_drums = num_drums
        self.T = episode_length_step
        self.step_dt = step_dt
        self.hit_window_step = hit_window_step         # 에피소드 끝 이만큼은 판정 안 해서 비움
        self.start_offset_steps = start_offset_steps   # 첫 음표 앞 빈 스텝
        self.scores = self._build_rds_dataset(self._glob_midi_files())   # (S, T, M) 마디 악보
        self.weights = self._compute_score(self.scores)                    # (S,) 고르기 점수

    def sample(self, n: int) -> torch.Tensor:
        # 마디 n 개를 가중치대로 뽑음 (중복 허용) -> (n, T, M)
        weights = torch.pow(self.weights.clone(), self.cfg.selection_strength)
        probs = weights / (weights.sum() + 1e-6)
        idx = torch.multinomial(probs, num_samples=n, replacement=True)
        return self.scores[idx]

    def _glob_midi_files(self) -> list:
        folder = Path(self.cfg.midi_folder_path)
        midi_files = list(folder.glob("*.mid"))

        if not midi_files:
            raise ValueError("MIDI 파일이 없습니다!")

        return midi_files

    def _build_rds_dataset(self, midi_files: list) -> torch.Tensor:
        rds_list = []
        num_dropped = 0

        for file_path in midi_files:
            bpm, events = self._read_midi_file(file_path)

            end_event = False
            prev_t = 0.0

            while not end_event:
                rds, prev_t, end_event = self._generate_rds_from_midi(bpm, events, prev_t)

                if ((rds > 0).sum(dim=-1) > 2).any():   # 한 스텝에 드럼 3개 이상 (값이 세기 1~7이라 개수로 셈) -> 이 마디 버림
                    num_dropped += 1
                    continue
                if torch.any(rds > 0):
                    rds_list.append(rds)

        print(f"[RDS] MIDI 마디 {len(rds_list)}개 사용, 동시 3타 이상이라 {num_dropped}개 제외", flush=True)

        if len(rds_list) == 0:
            raise RuntimeError("No RDS segments were generated from MIDI files.")

        rds_tensors = torch.stack(rds_list, dim=0).to(self.device)   # (N, T, M)
        
        return rds_tensors

    def _read_midi_file(self, file_path) -> tuple[float, list]:
        mid = MidiFile(file_path)
        ticks_per_beat = mid.ticks_per_beat

        default_tempo = 500000  # 120 BPM
        tempo = default_tempo
        bpm = 60_000_000 / tempo

        events = []

        # 먼저 전체 트랙에서 템포 찾기
        for track in mid.tracks:
            for msg in track:
                if msg.type == 'set_tempo':
                    tempo = msg.tempo
                    bpm = 60_000_000 / tempo
                    break
            if tempo != default_tempo:
                break

        # 이벤트 파싱
        for i, track in enumerate(mid.tracks):  # 대부분 단일 트랙인거 같으니 드럼인지 확인하고 하나만 읽자
            current_time = 0
            tempo = default_tempo  # 트랙별 초기화

            for msg in track:
                current_time += msg.time

                if msg.type == 'set_tempo':
                    tempo = msg.tempo

                if msg.type == 'note_on' and msg.velocity > 0 and msg.channel == 9:
                    note = msg.note
                    instrument = self.KEY_MAP.get(note, f"Unknown({note})")

                    time_sec = (current_time * tempo) / (ticks_per_beat * 1_000_000)

                    events.append((time_sec, instrument, msg.velocity))     # MIDI velocity 1~127 (세기 환산은 _generate_rds_from_midi)

        events.sort()   # 멀티 트랙인 경우 시간 순으로 정렬

        return bpm, events

    def _generate_rds_from_midi(
            self,
            bpm: float,
            # events: list[tuple[float, str]],
            events: list[tuple[float, str, int]],      # (시각 [s], 악기, MIDI velocity)
            prev_t: float,
    ) -> tuple[torch.Tensor, float, bool]:
        T = self.T
        M = self.num_drums

        seconds_per_beat = 60.0 / bpm
        measure_duration = 4 * seconds_per_beat  # 4/4

        robotic_drum_score = torch.zeros((T, M), device=self.device, dtype=torch.int64)

        first = True
        end = True
        next_t = 0.0

        # for t, note in events:
        for t, note, vel in events:
            if t < prev_t:
                continue

            if first:
                first_t = t
                first = False

            if t > first_t + measure_duration:
                end = False
                next_t = t
                break

            # instrument → index
            if note not in self.cfg.note_to_drum_idx:
                if note not in self.cfg.pedal_instruments:
                    print(f"Warning: Unknown instrument {note}, skipping.")
                continue
            drum_idx = self.cfg.note_to_drum_idx[note]

            # 시간 → index
            time_idx = int(round(self.cfg.slow_factor * (t - first_t) / self.step_dt)) + self.start_offset_steps
            safe_T = T - self.hit_window_step   # episode 마지막 W step은 판정하지 않음으로 타격으로 채우지 않음
            if time_idx >= safe_T:
                continue  # episode 길이 초과 이벤트는 무시

            # 이벤트 적용
            grade = 1 + int(6.0 * vel / 127.0 + 0.5)                       # 실기 midi_score.cpp 와 같은 세기 환산: 1 + lround(6 × velocity / 127), 1~7
            robotic_drum_score[time_idx, drum_idx] = max(int(robotic_drum_score[time_idx, drum_idx]), grade)   # 같은 칸에 두 음이면 센 쪽

        return robotic_drum_score, next_t, end

    def _compute_score(self, rds_tensors: torch.Tensor) -> torch.Tensor:
        # rds_tensors: (N, T, M), 세기 0~7
        rds_tensors = (rds_tensors > 0).long()  # 값이 세기 1~7 -> 점수는 타격 여부(0/1)로만 계산
        N, T, M = rds_tensors.shape

        # 1. 사용된 드럼 개수
        num_drum_hit = rds_tensors.sum(dim=1)   # (N, M)
        drum_hit_mask = num_drum_hit > 0.5
        num_target = drum_hit_mask.float().sum(dim=1)   # (N,)

        # 2. 드럼 변경 횟수
        switch_count = torch.zeros((N,), device=self.device)

        prev_note = torch.zeros((N, M), device=self.device)
        for i in range(T):
            curr_note = rds_tensors[:, i, :]  # (N, M)
            curr_hit = curr_note.sum(dim=1) > 0.5  # (N,)

            # 이전과 현재가 다르면 switch
            diff = (curr_note != prev_note).any(dim=1)  # (N,)
            switch = curr_hit & diff
            switch_count += switch.float()

            # 현재 타격이 있을 때만 prev 갱신
            prev_note = torch.where(curr_hit.unsqueeze(1), curr_note, prev_note)

        # 3. 스네어 비율
        num_total_hit = num_drum_hit.sum(dim=1).clamp(min=1e-6)
        snare_rate = num_drum_hit[:, 0] / num_total_hit

        # 4. 크러시
        crash_count = num_drum_hit[:, 6] + num_drum_hit[:, 7]
        crash_exist = (crash_count > 0).float()

        # 5. 최종 score
        w1, w2, w3, w4 = 1.0, 1.0, 1.0, 0.0
        score = w1 * num_target + w2 * switch_count + w3 * (1 - snare_rate) + w4 * crash_exist

        return score
