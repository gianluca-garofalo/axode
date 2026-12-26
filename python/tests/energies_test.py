"""Tests of potential energies, and of control laws for periodic motions."""

import numpy as np
import pytest

import axode
import overdot
from robots import make_arm, make_equation, make_kinematics

RNG = np.random.default_rng(14)
NV = 7
STIFFNESS, DAMPING = np.diag([100.0, 200.0, 300.0]), np.diag([10.0, 20.0, 30.0])


def make_coordinates(rows):
    """Coordinates of a system with a constant Jacobian, and the velocity of the system."""
    jacobian, v = RNG.normal(size=(rows, NV)), RNG.normal(size=NV)
    x = overdot.with_derivatives(RNG.normal(size=rows), jacobian @ v)
    return x, overdot.constant(jacobian), v


# --- Potentials ----------------------------------------------------------------------------------


def test_spring():
    x, jacobian, v = make_coordinates(3)
    root = RNG.normal(size=(3, 3))
    stiffness = root @ root.T
    potential = axode.Potential(NV, order=1)
    assert (potential.order, potential.nv) == (1, NV)
    axode.add_spring(x, jacobian, stiffness, potential)
    assert overdot.value(potential.value) == pytest.approx(
        0.5 * overdot.value(x) @ stiffness @ overdot.value(x)
    )
    gradient = overdot.value(potential.gradient)
    np.testing.assert_allclose(gradient, overdot.value(jacobian).T @ stiffness @ overdot.value(x))
    assert overdot.derivative(potential.value, 1) == pytest.approx(gradient @ v)
    with pytest.raises(ValueError, match="symmetric"):
        axode.add_spring(x, jacobian, root, potential)


def test_wall():
    x, jacobian, v = make_coordinates(2)
    potential = axode.Potential(NV, order=1)
    axode.add_wall(x, jacobian, potential, strength=20.0, sharpness=5.0)
    energies = 20 * np.log1p(np.exp(-5 * overdot.value(x))) / 5
    assert overdot.value(potential.value) == pytest.approx(np.sum(energies))
    rate = overdot.value(potential.gradient) @ v
    assert overdot.derivative(potential.value, 1) == pytest.approx(rate)
    with pytest.raises(TypeError):  # they need names
        axode.add_wall(x, jacobian, potential, 20.0, 5.0)


def test_sum_of_potentials():
    potential = axode.Potential(2)
    potential.add(1.0, [1, 2])
    potential.add(2.0, [3, 4])
    assert potential.value == 3
    np.testing.assert_array_equal(potential.gradient, [4, 6])
    potential.clear()
    assert potential.value == 0
    np.testing.assert_array_equal(potential.gradient, [0, 0])
    with pytest.raises(ValueError):
        potential.add(1.0, [1, 2, 3])
    with pytest.raises(TypeError, match="gradient is a plain array"):
        axode.Potential(2, order=1).add(1.0, [1, 2])


# --- Control laws --------------------------------------------------------------------------------


class System:
    """An arm that has to keep its hand at a certain place.

    Args:
        is_at_rest: Whether the hand is already there and does not move.
    """

    def __init__(self, *, is_at_rest=False):
        model = make_arm()
        q, v = RNG.normal(size=(2, NV))
        hand = axode.FrameMotion(model, "hand", order=1)
        hand.update(make_kinematics(model, q, v))
        if is_at_rest:
            jacobian = overdot.value(hand.jacobian)[:3]
            v = v - np.linalg.pinv(jacobian) @ (jacobian @ v)
            hand.update(make_kinematics(model, q, v))
        self.v = v
        self.equation = make_equation(model, q, v)
        self.task = axode.TrackingTask(3, NV, order=1)
        goal = overdot.value(hand.pose)[:3, 3] + (0 if is_at_rest else RNG.normal(size=3))
        axode.track_point(hand, overdot.constant(goal), self.task)
        self.dynamics = axode.TaskDynamics(3, NV)
        self.dynamics.update(self.equation, self.task.jacobian)

    def assert_task_dynamics(self, torques, transfer_gain):
        """Compares the motion of the hand with that of a mass on a spring."""
        m, c, g = (
            self.equation.mass_matrix,
            self.equation.coriolis_matrix,
            self.equation.gravity_torques,
        )
        acceleration = np.linalg.solve(m, torques - c @ self.v - g)
        jacobian, rate = (overdot.derivative(self.task.jacobian, k) for k in (0, 1))
        dx = jacobian @ self.v
        ddx = jacobian @ acceleration + rate @ self.v
        free_velocity = self.v - self.dynamics.jacobian_inverse @ dx
        damping = (
            self.dynamics.coriolis_matrix
            + DAMPING
            + transfer_gain * (free_velocity @ free_velocity) * np.eye(3)
        )
        error = overdot.value(self.task.error)
        total = self.dynamics.inertia @ ddx + damping @ dx + STIFFNESS @ error
        np.testing.assert_allclose(total, 0, atol=1e-9)


def test_task_regulation():
    system = System()
    regulation = axode.TaskRegulation(3, NV)
    assert regulation.order == 0
    np.testing.assert_array_equal(regulation.torques, np.zeros(NV))
    arguments = (system.dynamics, system.task, system.v, STIFFNESS, DAMPING)
    regulation.update(*arguments)
    system.assert_task_dynamics(regulation.torques, 0.0)
    passive_torques = RNG.normal(size=NV)
    regulation.update(*arguments, passive_torques, transfer_gain=2.5)
    system.assert_task_dynamics(regulation.torques + passive_torques, 2.5)
    with pytest.raises(ValueError, match="size"):
        axode.TaskRegulation(2, NV).update(*arguments)
    with pytest.raises(ValueError, match="order of dynamics has to be at least 1, but it is 0"):
        axode.TaskRegulation(3, NV, order=1).update(
            system.dynamics, system.task, overdot.constant(system.v), STIFFNESS, DAMPING
        )

    moving_task = axode.TrackingTask(3, NV, order=0)
    jacobian = overdot.value(system.task.jacobian)
    moving_task.append(np.zeros(3), jacobian, np.ones(3))
    with pytest.raises(ValueError, match="reference"):
        regulation.update(system.dynamics, moving_task, system.v, STIFFNESS, DAMPING)


@pytest.mark.parametrize("is_at_rest", [False, True])
def test_energy_control(is_at_rest):
    system = System(is_at_rest=is_at_rest)
    v = system.v
    potential = axode.Potential(NV, order=1)  # knows more than necessary
    axode.add_spring(
        overdot.with_derivatives(np.ones(NV), v),
        overdot.constant(np.eye(NV)),
        np.eye(NV),
        potential,
    )
    control = axode.EnergyControl(3, NV)
    control.update(
        system.dynamics,
        system.task,
        v,
        STIFFNESS,
        DAMPING,
        system.equation,
        potential,
        desired_energy=2.0,
        energy_gain=0.3,
        transfer_gain=1.5,
    )
    energy = 0.5 * v @ system.equation.mass_matrix @ v + NV / 2
    assert control.energy == pytest.approx(energy)
    system.assert_task_dynamics(control.torques, 1.5)
    if is_at_rest:  # only the free motions change the energy
        gravity = system.equation.gravity_torques - overdot.value(potential.gradient)
        power = v @ (control.torques - gravity)
        assert power == pytest.approx(-0.3 * (energy - 2.0) * v @ v)
