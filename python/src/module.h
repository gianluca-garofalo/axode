/// @file
/// The parts of the module.
#ifndef AXODE_PYTHON_SRC_MODULE_H_
#define AXODE_PYTHON_SRC_MODULE_H_

#include <nanobind/nanobind.h>

namespace axode::python {

/// Rotations, poses and twists.
void AddSpatial(nanobind::module_& m);
/// Moving frames and equations of motion.
void AddMechanics(nanobind::module_& m);
/// Joints, inertias, models of robots, and operations on them.
void AddModels(nanobind::module_& m);
/// Robots from URDF files.
void AddUrdf(nanobind::module_& m);
/// Kinematics of robots, and the matrices of their equation of motion.
void AddKinematics(nanobind::module_& m);
/// Velocities of robots, and distances between configurations.
void AddConfigurations(nanobind::module_& m);
/// Forces, accelerations, and partial derivatives of both.
void AddDynamics(nanobind::module_& m);
/// Tasks that follow a reference.
void AddTasks(nanobind::module_& m);
/// Constraints and costs for solvers of quadratic programs.
void AddConstraints(nanobind::module_& m);
/// Capsules and the distances between them.
void AddCollisionAvoidance(nanobind::module_& m);
/// Control laws for tasks.
void AddControlLaws(nanobind::module_& m);
/// Potential energies, and control laws for periodic motions.
void AddEnergies(nanobind::module_& m);
/// Joints that are driven through springs.
void AddElasticJoints(nanobind::module_& m);
/// Vehicles with steered wheels.
void AddSteeredWheels(nanobind::module_& m);

}  // namespace axode::python

#endif  // AXODE_PYTHON_SRC_MODULE_H_
