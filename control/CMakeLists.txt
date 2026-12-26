# Tasks, constraints and control laws. They receive matrices and do not know where these come from
axode_add_library(
  control
  HEADERS
  adaptive_feedback.h
  capsule.h
  collision_avoidance.h
  contact.h
  damping_design.h
  elastic_joints.h
  energy_control.h
  internal/arguments.h
  linear_constraints.h
  motion_limits.h
  potential.h
  quadratic_cost.h
  rolling.h
  steered_wheels.h
  tracking_control.h
  tracking_task.h
  SOURCES
  adaptive_feedback.cc
  capsule.cc
  collision_avoidance.cc
  contact.cc
  damping_design.cc
  elastic_joints.cc
  energy_control.cc
  quadratic_cost.cc
  rolling.cc
  steered_wheels.cc
  tracking_control.cc
  tracking_task.cc
  NEEDS
  axode::mechanics
  axode::spatial
  overdot::overdot)
axode_add_tests(
  control
  MISUSE
  misuse.cc
  adaptive_feedback_test.cc
  capsule_test.cc
  closest_points_test.cc
  collision_avoidance_test.cc
  contact_test.cc
  damping_design_test.cc
  elastic_joints_test.cc
  energy_control_test.cc
  linear_constraints_test.cc
  motion_limits_test.cc
  potential_test.cc
  quadratic_cost_test.cc
  real_time_test.cc
  rolling_test.cc
  steered_wheels_test.cc
  tracking_control_test.cc
  tracking_task_test.cc)
axode_add_mismatch_test(control ALLOCATION "AdaptiveFeedback<0>(1)"
                           axode/control/adaptive_feedback.h)
axode_add_mismatch_test(control ALLOCATION "DampingDesign(1)" axode/control/damping_design.h)
axode_add_mismatch_test(control ALLOCATION "ElasticTransmission({})"
                           axode/control/elastic_joints.h)
axode_add_mismatch_test(control ALLOCATION "LinearConstraints<0>(1,1)"
                           axode/control/linear_constraints.h)
axode_add_mismatch_test(control ALLOCATION "Potential<0>(1)" axode/control/potential.h)
axode_add_mismatch_test(control ALLOCATION "QuadraticCost(1)" axode/control/quadratic_cost.h)
axode_add_mismatch_test(control ALLOCATION "TrackingTask<0>(1,1)"
                           axode/control/tracking_task.h)
