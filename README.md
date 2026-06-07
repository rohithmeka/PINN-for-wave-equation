# PINN-for-wave-equation
# 1. Introduction
The project presents a Physics-Informed Neural Network (PINN) developed using PyTorch for solving the two-dimensional wave equation. Unlike traditional numerical methods, the model integrates physical laws directly into the neural network training process. The system learns the spatiotemporal behavior of wave propagation while satisfying governing partial differential equations, boundary conditions, and initial conditions. The project aims to demonstrate how deep learning can be combined with scientific computing to solve physics-based problems accurately and efficiently.

# 2. Problem Statement
Solving partial differential equations such as the wave equation traditionally requires numerical techniques including Finite Difference Methods and Finite Element Methods. These methods often require dense computational grids and significant computational resources. The project addresses this challenge by developing a Physics-Informed Neural Network that learns the solution directly while enforcing physical laws, reducing dependence on traditional mesh-based approaches.

# 3. Objectives
The primary objective of the project is to solve the 2D wave equation using a Physics-Informed Neural Network. The system aims to incorporate physical constraints into neural network training, enforce boundary and initial conditions, visualize wave propagation, compare predictions with analytical solutions, and demonstrate adaptive sampling for improved accuracy.

# 4. System Architecture
The architecture consists of a neural network model, collocation point generator, PDE residual computation module, adaptive sampling module, optimizer, and visualization system.
Input coordinates (x,y,t) are passed into the neural network, which predicts the wave function value u(x,y,t). Automatic differentiation computes spatial and temporal derivatives required for PDE evaluation. The residual loss, boundary loss, and initial condition loss are combined to train the model. Adaptive sampling identifies high-error regions and adds additional training points for improved accuracy.

5. Methodology
The project is implemented using Python and PyTorch.
Random collocation points are generated within the spatial and temporal domain.
Boundary condition points are generated along all four boundaries of the computational domain.
Initial condition points are generated at t=0.
A fully connected Physics-Informed Neural Network (PINN) consisting of three hidden layers with 32 neurons each and Tanh activation functions is constructed.
Xavier weight initialization is employed to improve training stability and convergence.
Automatic differentiation is utilized to compute first- and second-order spatial and temporal derivatives required by the governing equation.
The residual of the two-dimensional wave equation is formulated directly from these derivatives.
Separate loss functions are defined for PDE residual enforcement, boundary conditions, and initial conditions.
Weighted loss aggregation is applied to balance the learning of physical constraints, with greater emphasis placed on boundary and initial condition satisfaction.
The Adam optimizer is used for parameter updates during training.
Cosine Annealing Learning Rate Scheduling is employed to improve optimization efficiency and convergence stability.
Residual-based adaptive sampling is periodically performed to identify high-error regions and introduce additional collocation points.
Training is performed for a predefined number of epochs while continuously monitoring convergence through loss metrics.
Model predictions are validated against an analytical solution of the wave equation.

7. Physics Model Design
The system solves the two-dimensional wave equation:
u_tt=c^2(u_xx+u_yy)
where:
u(x,y,t) represents wave displacement.
c denotes wave propagation speed.
u_tt is the second derivative with respect to time.
u_xx and u_yy are second derivatives with respect to the spatial coordinates.
For validation purposes, the following analytical solution is employed:
u(x,y,t)=sin(πx)sin(πy)cos(2πct)
The analytical solution enables quantitative evaluation of the Physics-Informed Neural Network through error analysis and comparison plots.

9. Training Flow
The model follows a physics-guided learning framework.
Training Procedure
Collocation points are sampled throughout the spatiotemporal domain.
The neural network predicts the wave displacement u(x,y,t).
Automatic differentiation computes spatial and temporal derivatives.
PDE residuals are evaluated using the governing wave equation.
Boundary condition loss is computed.
Initial condition loss is computed.
Weighted aggregation combines PDE, boundary, and initial-condition losses into a single objective function.
Backpropagation updates network parameters using the Adam optimizer.
Learning-rate scheduling improves optimization stability.
Residual-based adaptive sampling is performed at predefined intervals to introduce additional collocation points in regions with higher approximation error.
Training continues for 2000 epochs while monitoring convergence through loss metrics.

9. Adaptive Sampling Strategy
The project employs a residual-based adaptive sampling strategy to improve solution accuracy.
At predefined intervals during training (every 1000 epochs), the PDE residual is evaluated across existing collocation points. Regions exhibiting larger residual errors are identified as areas where the neural network requires additional learning.
New collocation points are generated around these high-error regions using controlled random perturbations and are subsequently incorporated into the training dataset. This approach concentrates computational effort on challenging regions of the solution space, improving overall prediction accuracy without uniformly increasing sampling density across the entire domain.

11. Results and Observations
The Physics-Informed Neural Network successfully learns the solution of the two-dimensional wave equation while satisfying the governing physical constraints.
Key observations include:
The predicted wave fields closely match the analytical solution across multiple time instances.
Boundary and initial conditions are effectively enforced through weighted loss optimization.
Residual-based adaptive sampling improves approximation quality in regions exhibiting larger PDE residuals.
Training losses decrease consistently throughout optimization, indicating stable convergence behavior.
The model demonstrates the capability of integrating deep learning with scientific computing for solving physics-based differential equations.
12. Advantages
Mesh-free solution framework.
Direct incorporation of physical laws into the learning process.
Reduced dependence on labeled datasets.
Automatic enforcement of governing equations through loss functions.
Residual-based adaptive refinement improves solution quality.
Applicable to a wide range of differential equations.
Demonstrates the integration of Artificial Intelligence with scientific computing and engineering simulation.

14. Limitations
Training is computationally intensive due to repeated automatic differentiation and neural network optimization.
Convergence may be sensitive to network architecture and hyperparameter selection.
Performance can degrade for highly complex or stiff PDE systems.
Larger computational domains may require additional collocation points and longer training times.
For simple PDE problems, traditional numerical methods may be computationally more efficient.
Training time is significantly longer than direct analytical evaluation when closed-form solutions are available.

# 15. Conclusion
The project successfully demonstrates the application of Physics-Informed Neural Networks for solving the two-dimensional wave equation. By combining deep learning, automatic differentiation, adaptive sampling, and physical constraints, the system accurately predicts wave behavior while maintaining consistency with governing equations. The project highlights the potential of PINNs as an effective alternative to traditional numerical methods for scientific computing and engineering simulations.
