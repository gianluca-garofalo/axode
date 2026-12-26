# Poses, robots and their dynamics

The mathematics behind the parts `spatial`, `robot` and `mechanics` of
[Axode](../../README.md). The names in brackets, such as `MapTwist`, are those of the
classes and functions that use a formula.

The matrix $S(a)$ is the skew-symmetric one with $S(a) b = a \times b$ (`Skew`). Twists $[v; \omega]$ and
wrenches $[f; n]$ begin with the linear part.

## Moving poses

The pose of a frame $b$ with respect to a frame $a$ maps the coordinates of a point:

```math
H_{ab} = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}, \qquad H_{ac} = H_{ab}\,H_{bc}
```

If it moves, there are two common ways to describe its velocity:

- along the axes of the frame of reference, $[\dot p; \omega]$ with $\dot R = S(\omega) R$ (`Velocity`)
- along its own axes, $V = [R^T \dot p; R^T \omega]$ (`BodyTwist`), such that

```math
\dot H = H\,\hat V, \qquad \hat V = \begin{bmatrix} S(\omega) & v \\ 0 & 0 \end{bmatrix}
```

The coordinates of a twist and of a wrench change in different ways, because their product, the power,
stays the same (`MapTwist`, `MapWrench`):

```math
V_a = \begin{bmatrix} R & S(p) R \\ 0 & R \end{bmatrix} V_b, \qquad
W_a = \begin{bmatrix} R & 0 \\ S(p) R & R \end{bmatrix} W_b
```

If a twist $Y$ or a wrench $W$ is fixed to a body that moves with the twist $X = [v; \omega]$, it changes
at these rates (`CrossMotion`, `CrossForce`):

```math
X \times Y = \begin{bmatrix} \omega \times v_Y + v \times \omega_Y \\ \omega \times \omega_Y \end{bmatrix},
\qquad
X \times^{*} W = \begin{bmatrix} \omega \times f \\ \omega \times n + v \times f \end{bmatrix}
```

## The exponential map

A motion with the constant twist $[v; \omega]$ for one unit of time leads to the pose $\exp([v; \omega])$ with

```math
\begin{aligned}
R &= 1 + a\,S(\omega) + b\,S(\omega)^2, & a &= \frac{\sin\theta}{\theta},
  & b &= \frac{1 - \cos\theta}{\theta^2} \\
p &= (1 + b\,S(\omega) + c\,S(\omega)^2)\,v, & c &= \frac{\theta - \sin\theta}{\theta^3},
  & \theta &= |\omega|
\end{aligned}
```

The angle $\theta$ has no derivative at the identity. This is exactly where a controller works that has
reached its goal. But $a$, $b$ and $c$ are smooth functions of $\theta^2 = \omega^T \omega$. They are
evaluated as power series of $\theta^2$, and so all derivatives are correct there, too (`Exp`).

The inverse uses the unit quaternion with the scalar part $w \geq 0$ and the vector part $u$. The
rotation vector is $u \theta / \sin(\theta/2)$, where the factor is a smooth function of
$w = \cos(\theta/2)$ (`Log`).

## Errors, paths and means

**The error** of a pose with respect to a desired one belongs to $H = H_d^{-1} H_{\mathrm{actual}}$, with
the angle $\theta$ and the axis $a$ of its rotation (`RotationError`, `PoseError`):

```math
e = \begin{bmatrix} R^T p \\ 2 \sin(\theta/2)\,a \end{bmatrix}
```

The lower part is $2 u$. Because of $\dot w = -\tfrac12 u^T \omega$, the error is the gradient of an energy:

```math
U = \tfrac12\,p^T p + 4\,(1 - \cos(\theta/2)), \qquad \dot U = e^T V
```

With one stiffness for the position and one for the rotation, a controller that feeds back this error
acts like a spring. The logarithm of the pose does not have this property.

**A path** from $H_0$ to $H_1$ is the screw motion $H_0 \exp(s \log(H_0^{-1} H_1))$, where $s$ goes from 0 to 1
(`Interpolate`). If $s$ has time derivatives, so has the pose. A smooth path through several poses $H_i$ is
$H_0 \exp(x(t))$ with a spline $x(t)$ through the twists $\log(H_0^{-1} H_i)$, as long as all orientations are
less than half a turn away from the first one.

**The mean** of several rotations $R_i$ with the weights $w_i$, whose sum is one, minimizes
$\sum w_i \theta_i^2$ for the angles $\theta_i$ between the mean and each of them. The gradient vanishes
for $\sum w_i \log(R^T R_i) = 0$, and the iteration $R \leftarrow R \exp(\sum w_i \log(R^T R_i))$ leads there
within a few steps (`MeanPose`) [M02]. It starts from the rotation that is closest to the sum
$\sum w_i R_i$, so that the order of the rotations does not matter.

## Joints

The pose of a body in its parent is a product of exponentials [MLS94]:

```math
H(q) = H_0\,\exp(\xi_1 q_1)\,\exp(\xi_2 q_2) \cdots
```

$H_0$ is the placement of the joint, and every $\xi$ is a twist along the axes of the body:

| Motion | $\xi$ |
|---|---|
| Rotation about the axis $a$ through the point $c$ | $[c \times a; a]$ |
| Translation along $d$ | $[d; 0]$ |
| Screw motion with the pitch $h$ | $[c \times a + h a; a]$ |

A joint with several twists counts as several joints without a body in between.

**A joint that follows another one**, $q = m q' + o$, is nothing special in this form:

```math
H_0 \exp(\xi\,(m\,q' + o)) = \big(H_0 \exp(\xi\,o)\big) \exp\big((m\,\xi)\,q'\big)
```

It is an ordinary joint with another placement and another twist, which shares its coordinate with the
joint that it follows (`Mimic`). In all algorithms, the contributions of the screws that share a
coordinate are added up.

**Spherical and free joints** have no such coordinates. Their configuration contains a unit quaternion,
and their velocity is the twist $V$ along the axes of the body. A step with a constant velocity leads
from $H$ to $H \exp(V)$ (`RobotModel::Integrate`).

## Kinematics

The algorithms for robots compute in one inertial frame, the *working frame*. It has the axes of the
world, and its origin is where the origin of the first body is at the present moment. This is as
accurate far away from the origin of the world as it is close to it.

In this frame, the twist of a body is the sum of what all joints on the way to it contribute:

```math
V = \sum_{j} S_j\,v_j
```

The screw $S_j$ of the joint $j$ is the twist $\xi$ in the coordinates of this frame. It moves along with
the robot. If $V$ is the twist of the body behind the joint, it is

```math
\dot S_j = V \times S_j, \qquad \dot R = S(\omega)\,R, \qquad \dot p = v + \omega \times p
```

These are products, so the derivatives of all orders follow from products of Taylor series. The columns
of the Jacobian of a frame at the position $p$ are $[v_j + \omega_j \times p; \omega_j]$ with the parts of
$S_j$ (`Kinematics`).

## Equation of motion

In the working frame, a body with the mass $m$, the first moment $h$ (mass times center of mass) and the
rotational inertia $I$ about the origin has the momentum

```math
\begin{bmatrix} p \\ l \end{bmatrix} = B\,V, \qquad
B = \begin{bmatrix} m & -S(h) \\ S(h) & I \end{bmatrix}
```

Its rate of change $B \dot V + \dot B V$ is the wrench on the body. The torque of a joint is the part of
the wrenches on all bodies behind it that acts along its screw. With $V = \sum S_j v_j$, this gives
$M \dot v + C v + g = \tau$. Let $B$, $p$ and $l$ now be the sums over all bodies that are moved by both
joints $i$ and $j$. This is why one inertial frame is useful: in it, the inertias of different bodies can
be added.

```math
\begin{aligned}
M_{ij} &= S_i^T B\,S_j \\
C_{ij} &= S_i^T (B\,\dot S_j + K S_j), & K &= \begin{bmatrix} 0 & -S(p) \\ 0 & \tfrac12 (\dot I - S(l)) \end{bmatrix} \\
g_j &= -S_j^T \begin{bmatrix} m\,g_0 \\ h \times g_0 \end{bmatrix}, & g_0 &= \text{gravitational acceleration}
\end{aligned}
```

The matrix $K$ has two properties. For a single body, $K V = \dot B V$, so the torques $C v$ are right. And
$K + K^T = \dot B$, from which $\dot M = C + C^T$ follows directly. In other words, $\dot M - 2 C$ is
skew-symmetric. The result is the matrix of the Christoffel symbols. All of this is explained in
[GOA13], together with the time derivatives of the matrices.

The effort grows with the number of joints times the depth of the tree, because $M_{ij}$ and $C_{ij}$ are
zero for joints on different branches (`DynamicMatrices`).

**Other matrices $C$** with the same torques and the same symmetry belong to matrices $K$ that differ by
a skew-symmetric matrix $D$ with $D V = 0$ for every body (`CoriolisFactorization`). See [EW21] and
[WES23] for a comparison.

## Algorithms without the matrices

**Inverse dynamics.** If only the torques are needed, the twists are computed from the base to the tips
and the wrenches back again [LWP80]. Here, this happens in frames that are fixed to the bodies
(`InverseDynamics`). Time derivatives are included with the same rule as above. If a frame moves with
the twist $V$ and something changes at the rate $\dot Y$, the frame sees the rate $\dot Y - V \times Y$.

**Forward dynamics.** The algorithm of articulated bodies in [F08] finds the acceleration with an effort
that is proportional to the number of joints (`ForwardDynamics`). It needs joints that move
independently. If some of them follow others, the acceleration comes from the Cholesky decomposition of
$M$.

**Linearization.** Near a given motion, $\delta\tau = M \delta\dot v + D \delta v + K_q \delta q$. A
change of the coordinate $h$ moves everything behind the joint like a rigid body. This alone does not
change the torque of any joint that moves along, and the rest is simple. Let $V_0$ and $A_0$ be the twist
and the acceleration in front of the joint, $\Psi = V_0 \times S_h$, and $B$ and $K$ the same as above for
the joints $j$ and $h$:

```math
\begin{aligned}
\frac{\partial \tau_j}{\partial v_h} &= S_j^T \big(B\,(\dot S_h + \Psi) + 2 K S_h\big) \\
\frac{\partial \tau_j}{\partial q_h} &= S_j^T \Big(B\,\big(S_h \times [g_0; 0] + A_0 \times S_h + V_0 \times \Psi\big)
  + 2 K \Psi\Big) + S_j^T (S_h \times^{*} W)
\end{aligned}
```

The last term only exists for a joint $j$ in front of $h$, where $W$ is the wrench that the bodies behind
$h$ need (`Linearization`).

**Parameters.** The matrices $B$ and $K$ depend linearly on the parameters $m$, $h$ and $I$ of the bodies.
Therefore, every term of the equation of motion is a product $Y \pi$ with the vector $\pi$ of all
parameters (`Regressor`). For the identification, the momentum is useful, because

```math
\frac{\mathrm d}{\mathrm dt} (M v) = \tau + C^T v - g
```

contains no accelerations.

**The robot as a whole** has the momentum $A v$, where the column $j$ of $A$ is $B S_j$ for all bodies
behind the joint. The linear part divided by the mass is the Jacobian of the center of mass
(`CentroidalDynamics`).

## Another velocity for the same system

Most functions of `mechanics` are special cases of one idea: the velocity is $v = T w$ with another
velocity $w$. Put into the equation of motion and multiplied by $T^T$, this gives (`VelocityChange`)

```math
\begin{aligned}
M_w &= T^T M\,T, & C_w &= T^T (C\,T + M\,\dot T), & g_w &= T^T g, & \tau_w &= T^T \tau
\end{aligned}
```

$\dot M_w - 2 C_w$ is skew-symmetric again. If $T$ has fewer columns than rows, the system is restricted
to the velocities $T w$, and the forces of the constraints have disappeared.

**Tasks.** A task moves with $\dot x = J v$. Its inertia and the inverse of $J$ that takes the inertia into
account are [K87]

```math
\Lambda = (J M^{-1} J^T)^{-1}, \qquad \bar J = M^{-1} J^T \Lambda
```

The choice $T = \bar J$ belongs to a system that moves with nothing but its task. In general, there are
other motions as well. The equation of motion times $J M^{-1}$ is

```math
\Lambda \ddot x + \mu\,\dot x + \kappa\,v + \bar J^T g = \bar J^T \tau,
\qquad
\begin{aligned}
\mu &= (\bar J^T C - \Lambda \dot J)\,\bar J \\
\kappa &= (\bar J^T C - \Lambda \dot J)\,(1 - \bar J J)
\end{aligned}
```

$\Lambda$ and $\mu$ are the matrices $M_w$ and $C_w$ for $T = \bar J$, so $\dot\Lambda - 2\mu$ is skew-symmetric. The
term $\kappa v$ is the influence of the other motions (`TaskDynamics`). Torques $J^T F$ act on the
task like the force $F$, because $J \bar J = 1$.

**Singular configurations.** If the joints cannot move the task in some direction $d$, for example the
hand of a stretched-out arm away from its shoulder, then $d^T J = 0$ and $\Lambda$ does not exist. Close to
such a configuration, $\Lambda$ is huge. The smallest singular value of $S J$ tells how close it is
(`distance_to_singularity`). The diagonal matrix $S$ divides the rows of the same unit, such as the three of
a position, by the root mean square of their lengths. So meters can be compared with radians, and the
result does not depend on the axes, because all rows of a position have the same factor.

**Constraints.** If a system has to satisfy $J \dot v = r - \dot J v$, its acceleration is as close as
possible to that of the free system, $M^{-1} (\tau - C v - g)$. This is the principle of Gauss [UK92]. The
distance is measured with the metric $M = L L^T$, which is Euclidean for $z = L^T \dot v$:

```math
\min_z\ |z - z_{\mathrm{free}}|^2 \quad \text{such that} \quad (J L^{-T})\,z = r - \dot J v
```

The pseudo-inverse of $J L^{-T}$ solves this problem even if constraints are redundant
(`ConstrainedMotion`).

**A free base.** With $M = [M_{11}, M_{12}; M_{21}, M_{22}]$ for the base and the joints, the new velocity
$\mu = v_1 + A v_2$ with $A = M_{11}^{-1} M_{12}$ belongs to

```math
T = \begin{bmatrix} 1 & -A \\ 0 & 1 \end{bmatrix}, \qquad
M_w = \begin{bmatrix} M_{11} & 0 \\ 0 & M_{22} - M_{21} A \end{bmatrix}
```

The inertias of the base and of the joints are decoupled (`DecoupledEquationOfMotion`). The momentum of the robot is
$M_{11} \mu$, so $\mu$ is the velocity of the base if all joints were blocked. See [GHEO15] and [MGGO23].

## References

- [EW21] S. Echeandia, P. M. Wensing, "Numerical methods to compute the Coriolis matrix and Christoffel
  symbols for rigid-body systems", Journal of Computational and Nonlinear Dynamics, 2021,
  doi:10.1115/1.4051169.
- [F08] R. Featherstone, "Rigid Body Dynamics Algorithms", Springer, 2008.
- [GHEO15] G. Garofalo, B. Henze, J. Englsberger, C. Ott, "On the inertially decoupled structure of the
  floating base robot dynamics", Vienna International Conference on Mathematical Modelling, 2015.
- [GOA13] G. Garofalo, C. Ott, A. Albu-Schäffer, "On the closed form computation of the dynamic matrices
  and their differentiations", IEEE/RSJ International Conference on Intelligent Robots and Systems,
  2013.
- [K87] O. Khatib, "A unified approach for motion and force control of robot manipulators: the
  operational space formulation", IEEE Journal on Robotics and Automation 3(1), 1987.
- [LWP80] J. Y. S. Luh, M. W. Walker, R. P. C. Paul, "On-line computational scheme for mechanical
  manipulators", Journal of Dynamic Systems, Measurement, and Control 102(2), 1980.
- [M02] M. Moakher, "Means and averaging in the group of rotations", SIAM Journal on Matrix Analysis and
  Applications 24(1), 2002.
- [MGGO23] H. Mishra, G. Garofalo, A. M. Giordano, M. De Stefano, C. Ott, A. Kugi, "Reduced
  Euler-Lagrange equations of floating-base robots: computation, properties, & applications", IEEE
  Transactions on Robotics 39(2), 2023.
- [MLS94] R. M. Murray, Z. Li, S. S. Sastry, "A Mathematical Introduction to Robotic Manipulation", CRC
  Press, 1994.
- [UK92] F. E. Udwadia, R. E. Kalaba, "A new perspective on constrained motion", Proceedings of the
  Royal Society of London A 439, 1992.
- [WES23] P. M. Wensing, J. Englsberger, J.-J. E. Slotine, "Coriolis factorizations and their connections
  to Riemannian geometry", arXiv:2312.14425, 2023.
