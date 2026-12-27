# Control laws and constraints

The mathematics behind the part `control` of [Axode](../../README.md). The names in
brackets, such as `PdPlus`, are those of the classes and functions that use a formula. The equation of
motion and that of a task are explained in the [notes on robots](robots.md).

## Errors of a task

A task has the velocity $J v$ and its reference the velocity $r$. Their difference is $w = J v - r$. The
error $e$ is the gradient of an energy $U$ with respect to this relative motion:

```math
\dot U = e^T w
```

For coordinates $x$ with the desired values $x_d$, this is simply $e = x - x_d$, $w = \dot e$ and
$U = \tfrac12 e^T e$ (`TrackCoordinates`, `TrackPoint`). For a pose, $e$ is the error of the
[notes on robots](robots.md#errors-paths-and-means) and $r$ is the velocity of the desired pose as it is
seen from the actual one (`TrackPose`). With $H = H_d^{-1} H_{\mathrm{actual}} = [R, p; 0, 1]$:

```math
J v = \begin{bmatrix} R_{\mathrm{actual}}^T\,\dot p_{\mathrm{actual}} \\[1ex] R_{\mathrm{actual}}^T\,\omega_{\mathrm{actual}} \end{bmatrix},
\qquad
r = \begin{bmatrix} R^T & -R^T S(p) \\[1ex] 0 & R^T \end{bmatrix} V_d
```

With this choice, $w$ is the twist of $H$, so the error only depends on the relative motion.

If only a direction matters, the error is $2 u \times a$ for the axis $a$ and the unit vector $u$ halfway
between the axis and the desired direction. Its length is $2 \sin(\theta/2)$ for the angle $\theta$ between
both. The component along the axis is zero, so two rows are enough (`TrackDirection`).

## Tracking

A task obeys $\Lambda \ddot x + \mu \dot x + \kappa v + \bar J^T g = F$, and the torques $\tau = J^T F$ produce
the force $F$.

**PD+** adds a spring and a damper to the force that the reference motion needs [PP88]:

```math
F = \Lambda \dot r + \mu\,r + \kappa\,v + \bar J^T g - D\,w - K e
```

What remains, together with external torques $\tau_{\mathrm{ext}}$, is a mass on a spring and a damper that is
carried along with the reference (`PdPlus`):

```math
\Lambda \dot w + (\mu + D)\,w + K e = \bar J^T \tau_{\mathrm{ext}}
```

Because $\dot\Lambda - 2\mu$ is skew-symmetric, its energy changes at the rate

```math
\frac{\mathrm d}{\mathrm dt} \Big(\tfrac12\,w^T \Lambda\,w + U_K\Big)
  = -w^T D\,w + w^T \bar J^T \tau_{\mathrm{ext}}, \qquad \dot U_K = (K e)^T w
```

Only external torques can increase it, which makes the contact with a passive environment safe. For this
argument, $K e$ has to be the gradient of an energy $U_K$, too. This is true for coordinates, and for poses
if $K$ is the same for all directions of the position and for all axes of the rotation.

**Feedback linearization** also cancels the inertia of the task and replaces it by $\Lambda_d$
(`FeedbackLinearization`):

```math
\Lambda_d \dot w + D\,w + K e = \Lambda_d \Lambda^{-1} \bar J^T \tau_{\mathrm{ext}}
```

The directions no longer influence each other if all matrices are diagonal. In return, the law relies
more on the model. If a sensor measures the force $F_s$ of the environment on the task, the additional torques
$J^T (\Lambda \Lambda_d^{-1} - 1)\,F_s$ turn the right-hand side into $F_s$.

**The motions that a task does not see** need torques of their own, for example against gravity. Both
control laws add the part of any torques $\tau_0$ that has no effect on the task (the last argument of
their `Update`):

```math
\tau = J^T F + \tau_0 - J^T \bar J^T \tau_0
```

The task does not notice the difference, because $\bar J^T J^T = 1$.

**Damping.** The modes of $\Lambda \ddot x + D \dot x + K x = 0$ are independent for $x = Q z$, where
$Q^T \Lambda Q = 1$ and $Q^T K Q = \Omega^2$ is diagonal. With the same damping ratio $\zeta$ for all of them,
the damping matrix is [AOFH03]

```math
D = Q^{-T}\,(2 \zeta\,\Omega)\,Q^{-1} = \Lambda\,Q\,(2 \zeta\,\Omega)\,Q^T \Lambda
```

For $\zeta = 1$, the error vanishes as fast as possible without overshooting (`DampingDesign`).

## Natural motions

These laws leave the motions that a task does not see to the dynamics of the system, instead of forcing
them onto a trajectory. The velocity is split into the one of the task and the one of the null space,
$v = \bar J \dot x + Z \nu$ with $J Z = 0$. The kinetic energy has no mixed terms, because
$\bar J^T M Z = 0$.

`TaskRegulation` keeps $x$ at zero and leads to

```math
\begin{aligned}
\Lambda \ddot x + (\mu + D + a\,|\nu|^2)\,\dot x + K x &= 0 \\
Z^T M Z\,\dot\nu + (C_\nu - a\,|\dot x|^2)\,\nu + Z^T (g - \tau_p) &= 0
\end{aligned}
```

with $C_\nu = Z^T (C Z + M \dot Z)$ and the torques $\tau_p$ of springs, for example. The terms with the gain
$a$ take the power $a |\nu|^2 |\dot x|^2$ away from the first motion and give it to the second one.

`EnergyControl` replaces gravity by a potential $U$ of your choice, and adds a damping to the second
equation that depends on the energy:

```math
d\,(H - H_d)\,\nu, \qquad H = \tfrac12\,v^T M v + U
```

It takes energy from the system if there is too much of it, and adds energy otherwise. When the task is
at rest, the energy changes at the rate $\dot H = -d (H - H_d) |\nu|^2$ and approaches $H_d$. If the
remaining motion has one degree of freedom, the result is a limit cycle [GO17].

## Elastic joints

Between the motors with the positions $\theta$ and the joints, there are springs and dampers [S87]:

```math
\begin{aligned}
M \ddot q + C \dot q + g &= \tau, & \tau &= K (\theta - q) + D (\dot\theta - \dot q) \\
B \ddot\theta + \tau &= u
\end{aligned}
```

The torque $\tau$ cannot be changed at once. A tracking controller for the joints therefore needs time
derivatives of the desired torques, up to the second one if there are no dampers. All control laws
provide them if their inputs know enough derivatives, which are up to four for the desired motion.

At rest, the springs balance gravity, $K (\theta - q) = g(q)$. For given positions of the joints, this is a
formula for those of the motors (`MotorPositions`). For given positions of the motors, the iteration
$q \leftarrow \theta - K^{-1} g(q)$ converges if the springs are stiff enough (`JointPositionsAtRest`).

A PD controller can hold the joints if it uses the positions and velocities of the motors, with $g(q_d)$ in
addition. With those of the joints and without dampers, it is unstable for all gains.

`ControlElasticEnergy` lets the joints swing about this equilibrium $\bar q(\theta)$ with a desired energy.
The energy $H$ is measured from there, so that $\dot H = (\tau - g(\bar q))^T \dot\theta$ without dampers. With
$\tilde H = H - H_d$ and

```math
u = \tau - k\,\tilde H\,(\tau - g(\bar q)) - K_r (\theta - \theta_0) - D_r \dot\theta
```

the function $\tfrac12 (k \tilde H^2 + (\theta - \theta_0)^T K_r (\theta - \theta_0) + \dot\theta^T B \dot\theta)$
decreases at the rate $\dot\theta^T D_r \dot\theta$ [GO17].

## Feedback with a changing working range

A feedback with a high gain is accurate, but answers a large error with a huge command. The adaptive
variance algorithm [G19] changes smoothly between a gain $a$ for small errors and a limit $b$ for large
ones (`AdaptiveFeedback`):

```math
\begin{aligned}
\varphi &= \lambda\,a\,e + (1 - \lambda)\,b \tanh(e), &
\lambda &= \exp\Big({-\frac{e^2}{2\,(\sigma^2 + \sigma_0^2)}}\Big) \\
\dot\sigma &= (\alpha - \beta \lambda)\,\sigma + \varepsilon
\end{aligned}
```

The deviation $\sigma$ is the size of the range with the high gain. It grows at the rate $\alpha$ while the
error is outside and shrinks at the rate $\beta - \alpha$ after the error has become small. The rate is a
differential equation, from which all derivatives of the feedback follow. This is what a cascade of two
such controllers needs.

## Constraints for an optimization

Solvers for quadratic programs choose the acceleration, the torques or the contact forces. A constraint
on a position or a velocity has to be expressed in these variables first.

**From one derivative to the next.** To keep $b \geq A x$, the distance $d = b - A x$ to the bound may
shrink, but not faster than exponentially with the rate $a$:

```math
\dot d \geq -a\,d \quad\Longleftrightarrow\quad
A \dot x \leq \dot b - \dot A x + a\,(b - A x)
```

Then $d$ never becomes negative, and if it is negative at the beginning, it goes to zero
(`Differentiate`). This idea is known as a control barrier function [ACENST19]. Limits of joint positions
are the case $A = 1$ and lead to $a (\underline q - q) \leq \dot q \leq a (\overline q - q)$. If the velocity
has limits as well, neither bound goes beyond them (`LimitMotion`). A joint that is out of its range then
returns as fast as permitted, and the constraints never contradict each other.

Applied a second time with a rate $b \geq a$, it gives a constraint on the acceleration. With
$z = \dot d + a\,d$, this is $\dot z \geq -b\,z$, and a control loop keeps $d \geq 0$ and $z \geq 0$ if its
time step is at most $1 / (a + b)$. The bounds on the acceleration can contradict each other if a joint
is too fast, because the bound $a (\overline q - q)$ then approaches the other one fast. In this case,
only the closer one counts.

**From one variable to another.** With $\dot v = M^{-1} (\tau - C v - g)$, a constraint on the acceleration
becomes one on the torques (`Substitute`).

**Collisions.** The distance $d$ between two capsules is that of two line segments, minus both radii. Let
$n$ be the unit vector from the closest point on the axis of the second capsule to the one of the first.
The closest points slide along the bodies, but at right angles to $n$. For the rate of the distance, it is
therefore as if they were fixed to them (`ComputeDistance`):

```math
\dot d = n^T (\dot p_1 - \dot p_2)
```

The constraint is the one from above, $\dot d \geq -a (d - \mathrm{margin})$ (`AvoidCollision`).

**Contact.** A contact force $f$ with the normal component $f_z$ does not slip while
$\sqrt{f_x^2 + f_y^2} \leq \mu f_z$. A pyramid with $k$ sides inside of this cone consists of the linear
constraints (`LimitContactForce`)

```math
f_x \cos\varphi_i + f_y \sin\varphi_i \leq \mu \cos(\pi/k)\,f_z, \qquad \varphi_i = \frac{(2 i + 1)\,\pi}{k}
```

A flat foot can provide a wrench if its zero moment point is within the support area. For a force $f$ and
its moment $n$ about a point $c$ of the ground with the unit normal $z$, this is the point (`ZeroMomentPoint`)
[VB04]

```math
c + \frac{z \times n}{z^T f}
```

**Wheels.** A wheel or a ball rolls without slipping if its point of contact is at rest. With the vector $\rho$
from the center to this point, this is $\dot p + \omega \times \rho = 0$ (`RollWheel`, `RollBall`). As a wheel does
not move sideways, a vehicle with the velocity $x = [v_x; v_y; \omega]$ and wheels at the positions
$(x_i, y_i)$ with the steering angles $\delta_i$ satisfies

```math
s_i^T x = 0, \qquad s_i = [-\sin\delta_i;\ \cos\delta_i;\ x_i \cos\delta_i + y_i \sin\delta_i]
```

The direction of $x$ that fits best is the eigenvector of $\sum s_i s_i^T$ for its smallest eigenvalue
(`ChassisDirection`). It also exists for parallel wheels, whose center of rotation is infinitely far away.
See [CBD96] for the possible types of vehicles.

## References

- [ACENST19] A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, P. Tabuada, "Control barrier
  functions: theory and applications", European Control Conference, 2019.
- [AOFH03] A. Albu-Schäffer, C. Ott, U. Frese, G. Hirzinger, "Cartesian impedance control of redundant
  robots: recent results with the DLR-light-weight-arms", IEEE International Conference on Robotics and
  Automation, 2003.
- [CBD96] G. Campion, G. Bastin, B. d'Andréa-Novel, "Structural properties and classification of kinematic
  and dynamic models of wheeled mobile robots", IEEE Transactions on Robotics and Automation 12(1), 1996.
- [G19] G. Garofalo, "Global asymptotic stabilization with smooth high-gain/low-gain transitions: AVA -
  adaptive variance algorithm", IFAC Symposium on Nonlinear Control Systems, 2019.
- [GO17] G. Garofalo, C. Ott, "Energy based limit cycle control of elastically actuated robots", IEEE
  Transactions on Automatic Control 62(5), 2017.
- [PP88] B. Paden, R. Panja, "Globally asymptotically stable 'PD+' controller for robot manipulators",
  International Journal of Control 47(6), 1988.
- [S87] M. W. Spong, "Modeling and control of elastic joint robots", Journal of Dynamic Systems,
  Measurement, and Control 109(4), 1987.
- [VB04] M. Vukobratović, B. Borovac, "Zero-moment point - thirty five years of its life", International
  Journal of Humanoid Robotics 1(1), 2004.
