import numpy as np
from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from opendbc.car.structs import car
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.low_speed_accel import CLEAR_TIME, RISE_RATE, LowSpeedAccel


def step(accel, a_target=1.0, v_ego=2.0, a_ego=0.2, steer=0.0, lead=False, lead2=False, ahead=3.0,
         v_cruise=14.0, curve_offset=0.0, should_stop=False, fcw=False,
         model_lead=0.0, model_lead2=0.0, hard_brake=False, lat_accel=0.0):
  model = log.ModelDataV2()
  model.position.t = [0.0, 10.0]
  model.position.x = [0.0, (max(v_ego, 1.0) + ahead) * 10.0]
  model.velocity.x = [v_ego, 5.0]
  model.orientationRate.z = [0.0, lat_accel / 5.0]
  for lead_msg, prob in zip(model.init('leadsV3', 3), (model_lead, model_lead2, 1.0), strict=True):
    lead_msg.prob = prob
  model.meta.hardBrakePredicted = hard_brake
  sm = {
    'carState': car.CarState(vEgo=v_ego, aEgo=a_ego, steeringAngleDeg=steer),
    'radarState': log.RadarState(leadOne=log.RadarState.LeadData(present=lead), leadTwo=log.RadarState.LeadData(present=lead2)),
    'modelV2': model,
    'selfdriveState': log.SelfdriveState(personality=log.LongitudinalPersonality.aggressive),
  }
  return accel.update(sm, a_target, v_cruise, curve_offset, should_stop, fcw)


def launched():
  accel = LowSpeedAccel()
  for _ in range(60):
    step(accel)
  assert accel.extra > 1.0
  return accel


class TestLowSpeedAccel(OpenpilotTestCase):
  def test_builds_up_gradually(self):
    accel = LowSpeedAccel()
    extra = [step(accel) for _ in range(60)]
    assert max(extra[:round(CLEAR_TIME / DT_MDL) - 1]) == 0.0
    assert max(np.diff(extra)) <= RISE_RATE * DT_MDL + 1e-6

  def test_drops_at_once(self):
    for name, change in {
      "lead": {"lead": True},
      "second lead": {"lead2": True},
      "lead only in the model": {"model_lead": 0.9},
      "second lead only in the model": {"model_lead2": 0.9},
      "collision warning": {"fcw": True},
      "collision warning from the model": {"hard_brake": True},
      "turn in the model path": {"lat_accel": -1.0},
      "curve ahead": {"curve_offset": -0.5},
      "model path slows": {"ahead": -0.5},
      "plan brakes": {"a_target": -0.4},
      "plan eases off": {"a_target": 0.2},
      "stop": {"should_stop": True},
      "forced deceleration": {"v_cruise": 0.0},
      "at set speed": {"v_cruise": 2.0},
      "turn": {"steer": -45.0},
      "normal speed": {"v_ego": 11.2, "v_cruise": 30.0},
    }.items():
      assert step(launched(), **change) == 0.0, name

  def test_flickering_lead_keeps_it_off(self):
    accel = launched()
    assert max(step(accel, lead=i % 10 == 0) for i in range(100)) == 0.0

  def test_never_beyond_speed_left_or_opposite_to_the_plan(self):
    rng = np.random.default_rng(0)
    accel = LowSpeedAccel()
    for _ in range(5000):
      a_target, v_ego, v_cruise = rng.uniform(-3.5, 2.0), rng.uniform(0.0, 20.0), rng.uniform(0.0, 20.0)
      extra = step(accel, a_target, v_ego, a_ego=rng.uniform(-3.0, 3.0), v_cruise=v_cruise)
      assert extra >= 0.0
      if a_target <= 0.2:
        assert extra == 0.0
      assert extra == 0.0 or a_target + extra <= v_cruise - v_ego + 1e-5
