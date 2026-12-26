// The control loop of ../../robot_arm.cc as a thread of Zephyr that runs once per millisecond.
//
// A second thread repeats the calculations of the first one, which interrupts it all the time. Both
// have to get exactly the same torques. This shows that the threads do not disturb each other, even
// though they use the same model and the same floating-point registers.
#include "robot_arm.h"

#include <axode/robot/robot_model.h>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <zephyr/kernel.h>

// K_MSEC(1) would be longer than one millisecond otherwise
static_assert(CONFIG_SYS_CLOCK_TICKS_PER_SEC % 1000 == 0);

namespace {

/// The objects of both threads, which share only the model.
struct Program {
  axode::RobotModel model = MakeArm();
  SimulatedArm arm{model};
  Controller controller{model};
  Controller checker{model};
};

/// What the control thread tells the other one after every cycle.
struct Sample {
  double t;  // in s
  Eigen::Vector<double, 7> q, v, torques;
  std::int64_t clock_time;  // since the first cycle, in ms
  int num_late_cycles;
  bool is_last;
};
K_MSGQ_DEFINE(mailbox, sizeof(Sample), 1, alignof(Sample));  // keeps the newest sample

constexpr std::size_t kStackSize = 16 * 1024;
K_THREAD_STACK_DEFINE(control_stack, kStackSize);
K_THREAD_STACK_DEFINE(check_stack, kStackSize);
k_thread control_thread;
k_thread check_thread;

/// Controls the arm.
void Control(void* pointer, void* /*unused*/, void* /*unused*/) {
  SimulatedArm& arm = static_cast<Program*>(pointer)->arm;
  Controller& controller = static_cast<Program*>(pointer)->controller;
  constexpr double kStep = 1e-3;  // in s
  constexpr int kNumCycles = 2001;
  int num_late_cycles = 0;
  std::int64_t start_time = 0;
  k_timer timer;
  k_timer_init(&timer, nullptr, nullptr);
  k_timer_start(&timer, K_MSEC(1), K_MSEC(1));
  for (int i = 0; i < kNumCycles; ++i) {
    if (k_timer_status_get(&timer) > 0) ++num_late_cycles;  // it did not wait for this cycle
    k_timer_status_sync(&timer);
    if (i == 0) start_time = k_uptime_get();
    controller.Update(i * kStep, arm.q(), arm.v());
    const Sample sample = {.t = i * kStep,
                           .q = arm.q(),
                           .v = arm.v(),
                           .torques = controller.torques(),
                           .clock_time = k_uptime_get() - start_time,
                           .num_late_cycles = num_late_cycles,
                           .is_last = i == kNumCycles - 1};
    if (k_msgq_put(&mailbox, &sample, K_NO_WAIT) != 0) {  // nobody has read the last one yet
      k_msgq_purge(&mailbox);
      (void)k_msgq_put(&mailbox, &sample, K_NO_WAIT);
    }
    arm.Move(controller.torques(), kStep);
  }
  k_timer_stop(&timer);  // it is on the stack of this thread, which ends now
}

/// Largest number of bytes that were used so far.
std::size_t UsedStack(const k_thread& thread) {
  std::size_t unused = 0;
  (void)k_thread_stack_space_get(&thread, &unused);
  return thread.stack_info.size - unused;
}

/// Repeats what the control thread calculates, as often as this one leaves time for it. It also
/// prints, because this takes too long for a control thread.
void Check(void* pointer, void* /*unused*/, void* /*unused*/) {
  Controller& controller = static_cast<Program*>(pointer)->checker;
  int num_checks = 0;
  int num_differences = 0;
  double print_time = 0.0;
  Sample sample;
  std::puts("time | distance and angle between the hand and its goal");
  do {
    (void)k_msgq_get(&mailbox, &sample, K_FOREVER);
    controller.Update(sample.t, sample.q, sample.v);
    ++num_checks;
    if (controller.torques() != sample.torques) ++num_differences;
    if (sample.t >= print_time) {
      std::printf("%.3f | %.1e m, %.1e rad\n", sample.t, controller.Distance(), controller.Angle());
      print_time += 0.25;
    }
  } while (!sample.is_last);
  const int clock_time = static_cast<int>(sample.clock_time);
  std::printf("duration: %d ms, late cycles: %d\n", clock_time, sample.num_late_cycles);
  std::printf("checks: %d, differences: %d\n", num_checks, num_differences);
  std::printf("largest use of the stacks: %zu and %zu bytes\n", UsedStack(control_thread),
              UsedStack(check_thread));
  const bool is_successful = controller.Distance() < 1e-3 && controller.Angle() < 1e-2 &&
                             std::abs(clock_time - 2000) <= 1 && sample.num_late_cycles == 0 &&
                             num_differences == 0;
  std::puts(is_successful ? "SUCCESS" : "FAILURE");
}

}  // namespace

int main() {
  static Program program;
  k_thread_create(&control_thread, control_stack, K_THREAD_STACK_SIZEOF(control_stack), Control,
                  &program, nullptr, nullptr, K_PRIO_PREEMPT(1), K_FP_REGS, K_NO_WAIT);
  k_thread_create(&check_thread, check_stack, K_THREAD_STACK_SIZEOF(check_stack), Check, &program,
                  nullptr, nullptr, K_PRIO_PREEMPT(2), K_FP_REGS, K_NO_WAIT);
  return 0;
}
