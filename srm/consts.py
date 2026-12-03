"""Fixed video format and quantity names shared by T-sim, T-measure, PhysSpec and the scorer (PLAN §0.5, §2.1)."""
FPS = 16
FRAMES = 81
WIDTH, HEIGHT = 832, 480
DT_FRAME = 1.0 / FPS
SIM_HZ = 240
MIN_BALL_PX = 20.0   # PhysSpec rejection (D-015 / PLAN v0.2.2; was 12); T-sim warning uses VIS_WARN_PX since v0.2.4
VIS_WARN_PX = 15.0      # T-sim visibility warning: min ball diameter inside the fit window (PLAN v0.2.4); task generation keeps MIN_BALL_PX
T = [k / FPS for k in range(FRAMES)]

# primary quantities per phenomenon (PLAN v0.1.1 §2.1 / §2.2); every one must pass
PRIMARY = {
    "freefall": ["g_eff"],
    "projectile": ["peak_height_over_range", "flight_time_s"],
    "bounce": ["bounce_height_ratio", "rebound_interval_s"],
    "pendulum": ["period_s"],
    "collision": ["struck_speed_ratio", "approach_speed_mps"],
    # composites (PLAN §2.2): C1 projectile->bounce, C2 pendulum->collision, C3 collision->projectile
    "projectile_bounce": ["bounce_height_ratio", "rebound_interval_s"],
    "pendulum_collision": ["struck_speed_ratio", "approach_speed_mps"],
    "collision_projectile": ["struck_speed_ratio", "approach_speed_mps"],
    # event chains (PLAN v0.2.8 §2.6, EXP-005): E1 ramp -> roll -> box, E2 three-ball chain
    "ramp_box": ["t_hit_s", "d_box_m"],
    "ball_chain": ["v3_over_v1", "dt12_s"],
}
# tolerance per quantity (PLAN §2.3): ("rel", 0.10) = relative error; ("abs", 0.06) = absolute error
TOLERANCE = {
    "g_eff": ("rel", 0.10),
    "peak_height_over_range": ("rel", 0.10),
    "flight_time_s": ("rel", 0.10),
    "bounce_height_ratio": ("abs", 0.06),
    "rebound_interval_s": ("rel", 0.10),
    "period_s": ("rel", 0.10),
    "struck_speed_ratio": ("rel", 0.10),
    "approach_speed_mps": ("rel", 0.10),
    "t_hit_s": ("rel", 0.10),
    "d_box_m": ("rel", 0.10),
    "v3_over_v1": ("rel", 0.10),
    "dt12_s": ("rel", 0.10),
}
UNITS = {"g_eff": "m/s^2", "peak_height_over_range": "", "flight_time_s": "s", "bounce_height_ratio": "",
         "rebound_interval_s": "s", "period_s": "s", "struck_speed_ratio": "", "approach_speed_mps": "m/s",
         "t_hit_s": "s", "d_box_m": "m", "v3_over_v1": "", "dt12_s": "s"}
