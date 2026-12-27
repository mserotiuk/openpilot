import numpy as np
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.accel_boost import get_accel_boost

# The ProCeed GT follows an acceleration request with a lag of about 1.5 s below 20 km/h,
# so a launch delivers about 60% of the plan over the first 3 s.
GAIN = 1.5  # extra request per m/s^2 the car is behind the plan
RISE_RATE = 2.5  # m/s^3, the extra request builds up at this rate and drops at once
CLEAR_TIME = 1.0  # s without a lead, collision warning or curve before asking for more, bridges radar dropouts
LEAD_PROB = 0.5  # as in radard


class LowSpeedAccel:
  """Extra acceleration on top of the finished plan, on a clear road at low speed.

  Zero with any lead car or collision warning, in turns, before curves, when the model's path slows down
  and for any plan below 0.2 m/s^2. Never asks for more than the speed left to gain (v_cruise - v_ego), like the cruise law.
  """

  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.a_ego_filter = FirstOrderFilter(0.0, 0.2, dt, initialized=False)
    self.clear_time = 0.0
    self.extra = 0.0

  def reset(self) -> None:
    self.a_ego_filter.initialized = False
    self.extra = 0.0

  def update(self, sm, a_target: float, v_cruise: float, curve_offset: float, should_stop: bool, fcw: bool) -> float:
    CS = sm['carState']
    model = sm['modelV2']
    pos = model.position
    a_ego = self.a_ego_filter.update(CS.aEgo)

    lead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    lead = lead or any(l.prob > LEAD_PROB for l in list(model.leadsV3)[:2])  # radarState can be a frame older than the model
    fcw = fcw or model.meta.hardBrakePredicted
    self.clear_time = 0.0 if lead or fcw or curve_offset != 0.0 else self.clear_time + self.dt
    if self.clear_time < CLEAR_TIME or should_stop or not len(pos.x):
      self.extra = 0.0
      return self.extra

    plan_ahead = pos.x[-1] / pos.t[-1] - max(CS.vEgo, 1.0)  # as in AccelBoost, but unfiltered to drop at once
    factor = np.interp(CS.vEgo, [5.6, 11.1], [1.0, 0.0])
    factor *= np.interp(abs(CS.steeringAngleDeg), [15.0, 45.0], [1.0, 0.0])
    lat_accel = np.abs(np.array(model.orientationRate.z) * np.array(model.velocity.x))
    factor *= np.interp(np.max(lat_accel, initial=0.0), [0.5, 1.0], [1.0, 0.0])  # turn in the model's path
    factor *= np.interp(plan_ahead, [0.0, 1.0], [0.0, 1.0])
    factor *= np.interp(a_target, [0.2, 0.6], [0.0, 1.0])

    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
    extra = factor * (GAIN * max(a_target - a_ego, 0.0) + bias + gain * a_target)
    speed_left = max(v_cruise - CS.vEgo - a_target, 0.0)
    self.extra = float(min(extra, speed_left, self.extra + RISE_RATE * self.dt))
    return self.extra
