## Example: Using L-BFGS (limited-memory) Hessian approximation with Ipopt

You can call Ipopt with the L-BFGS Hessian approximation by passing the following options:

```julia
stats_ipopt = ipopt(nlp,
  hessian_approximation="limited-memory",
  limited_memory_update_type="bfgs",
  limited_memory_max_history=6)
```

This will use the L-BFGS method for Hessian approximation with a history size of 6.
Note that these options are used by default in `NLPModelsIpopt.jl` if `nlp.meta.hess_available` is `false`.

Reference:

- [Ipopt.jl Manual: Hessian approximation](https://coin-or.github.io/Ipopt/OPTIONS.html#OPT_Hessian_Approximation)

# Tutorial

NLPModelsIpopt is a thin IPOPT wrapper for NLPModels. In this tutorial we show examples of problems created with NLPModels and solved with Ipopt.

```@contents
Pages = ["tutorial.md"]
```

## Simple problems

Calling Ipopt is simple:

```@docs
ipopt
```

Let's create an NLPModel for the Rosenbrock function

```math
f(x) = (x_1 - 1)^2 + 100 (x_2 - x_1^2)^2
```

and solve it with Ipopt:

```@example ex1
using ADNLPModels, NLPModels, NLPModelsIpopt

nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
stats = ipopt(nlp)
print(stats)
```

For comparison, we present the same problem and output using JuMP:

```@example ex2
using JuMP, Ipopt

model = Model(Ipopt.Optimizer)
x0 = [-1.2; 1.0]
@variable(model, x[i=1:2], start=x0[i])
@NLobjective(model, Min, (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2)
optimize!(model)
```

Here is an example with a constrained problem:

```@example ex1
n = 10
x0 = ones(n)
x0[1:2:end] .= -1.2
lcon = ucon = zeros(n-2)
nlp = ADNLPModel(x -> sum((x[i] - 1)^2 + 100 * (x[i+1] - x[i]^2)^2 for i = 1:n-1), x0,
                 x -> [3 * x[k+1]^3 + 2 * x[k+2] - 5 + sin(x[k+1] - x[k+2]) * sin(x[k+1] + x[k+2]) +
                       4 * x[k+1] - x[k] * exp(x[k] - x[k+1]) - 3 for k = 1:n-2],
                 lcon, ucon)
stats = ipopt(nlp, print_level=0)
print(stats)
```

## Return value

The return value of `ipopt` is a `GenericExecutionStats` instance from `SolverCore`. It contains basic information on the solution returned by the solver.
In addition to the built-in fields of `GenericExecutionStats`, we store the detailed Ipopt output message inside `solver_specific[:internal_msg]`.

Here is an example using the constrained problem solve:

```@example ex1
stats.solver_specific[:internal_msg]
```

## Monitoring optimization with callbacks

You can monitor the optimization process using a callback function. The callback allows you to access the current iterate and constraint violations at each iteration, which is useful for custom stopping criteria, logging, or real-time analysis.

### Callback signature

As in other JuliaSmoothOptimizers solvers, the callback has the signature

```julia
callback(nlp, solver, stats) -> Bool
```

where `nlp` is the model being solved, `solver` is the `IpoptSolver`, and `stats` is the `GenericExecutionStats` that is returned at the end of the solve.
The callback should return `true` to continue the optimization or `false` to stop it, in which case the status is `:user`.

Before each call, `stats` is updated with the current

- `stats.iter`: iteration number;
- `stats.objective`: objective value;
- `stats.primal_feas` and `stats.dual_feas`: unscaled primal and dual infeasibility in Inf-norm;
- `stats.complementarity`: unscaled complementary slackness in Inf-norm, including bound and inequality constraints;
- `stats.solution`: iterate;
- `stats.multipliers`, `stats.multipliers_L` and `stats.multipliers_U`: Lagrange multipliers.

The other quantities reported by Ipopt are stored in `solver`:

- `solver.alg_mod`: algorithm mode (0 = regular, 1 = restoration phase);
- `solver.mu`: barrier parameter;
- `solver.d_norm`: norm of the primal step;
- `solver.regularization_size`: size of the Hessian regularization;
- `solver.alpha_du`: step size for the dual variables;
- `solver.alpha_pr`: step size for the primal variables;
- `solver.ls_trials`: number of line search trials.

Ipopt-style callbacks `callback(alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials)` are still accepted but deprecated, and will be removed in a future release.

### Example usage

Here's a complete example showing how to use callbacks to monitor the optimization:

```@example ex4
using ADNLPModels, NLPModelsIpopt

function my_callback(nlp, solver, stats)
  println("Iteration $(stats.iter):")
  println("  Objective value = ", stats.objective)
  println("  Primal infeasibility = ", stats.primal_feas)
  println("  Dual infeasibility = ", stats.dual_feas)
  println("  Complementarity = ", stats.complementarity)
  println("  Barrier parameter = ", solver.mu)

  # Return true to continue, false to stop
  return stats.iter < 5  # Stop after 5 iterations for this example
end
nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
stats = ipopt(nlp, callback = my_callback, print_level = 0)
```

You can also use callbacks with the advanced solver interface:

```@example ex4
# Advanced usage with IpoptSolver
solver = IpoptSolver(nlp)
stats = solve!(solver, nlp, callback = my_callback, print_level = 0)
```

### Custom stopping criteria

Callbacks are particularly useful for implementing custom stopping criteria:

```@example ex4
function custom_stopping_callback(nlp, solver, stats)
  # Custom stopping criterion: stop if objective gets close to optimum
  if stats.objective < 0.01
    println("Custom stopping criterion met at iteration $(stats.iter)")
    return false  # Stop optimization
  end

  return true  # Continue optimization
end

nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
stats = ipopt(nlp, callback = custom_stopping_callback, print_level = 0)
```

## Manual input

In this section, we work through an example where we specify the problem and its derivatives manually. For this, we need to implement the following `NLPModel` API methods:

- `obj(nlp, x)`: evaluate the objective value at `x`;
- `grad!(nlp, x, g)`: evaluate the objective gradient at `x`;
- `cons!(nlp, x, c)`: evaluate the vector of constraints, if any;
- `jac_structure!(nlp, rows, cols)`: fill `rows` and `cols` with the spartity structure of the Jacobian, if the problem is constrained;
- `jac_coord!(nlp, x, vals)`: fill `vals` with the Jacobian values corresponding to the sparsity structure returned by `jac_structure!()`;
- `hess_structure!(nlp, rows, cols)`: fill `rows` and `cols` with the spartity structure of the lower triangle of the Hessian of the Lagrangian;
- `hess_coord!(nlp, x, y, vals; obj_weight=1.0)`: fill `vals` with the values of the Hessian of the Lagrangian corresponding to the sparsity structure returned by `hess_structure!()`, where `obj_weight` is the weight assigned to the objective, and `y` is the vector of multipliers.

The model that we implement is a logistic regression model. We consider the model `h(\beta; x) = (1 + e^{-\beta^Tx})^{-1}`, and the loss function

```math
\ell(\beta) = -\sum_{i = 1}^m y_i \ln h(\beta; x_i) + (1 - y_i) \ln(1 - h(\beta; x_i))
```

with regularization `\lambda \|\beta\|^2 / 2`.

```@example ex3
using DataFrames, LinearAlgebra, NLPModels, NLPModelsIpopt, Random

mutable struct LogisticRegression <: AbstractNLPModel{Float64, Vector{Float64}}
  X :: Matrix
  y :: Vector
  λ :: Real
  meta :: NLPModelMeta{Float64, Vector{Float64}} # required by AbstractNLPModel
  counters :: Counters # required by AbstractNLPModel
end

function LogisticRegression(X, y, λ = 0.0)
  m, n = size(X)
  meta = NLPModelMeta(n, name="LogisticRegression", nnzh=div(n * (n+1), 2) + n) # nnzh is the length of the coordinates vectors
  return LogisticRegression(X, y, λ, meta, Counters())
end

function NLPModels.obj(nlp :: LogisticRegression, β::AbstractVector)
  hβ = 1 ./ (1 .+ exp.(-nlp.X * β))
  return -sum(nlp.y .* log.(hβ .+ 1e-8) .+ (1 .- nlp.y) .* log.(1 .- hβ .+ 1e-8)) + nlp.λ * dot(β, β) / 2
end

function NLPModels.grad!(nlp :: LogisticRegression, β::AbstractVector, g::AbstractVector)
  hβ = 1 ./ (1 .+ exp.(-nlp.X * β))
  g .= nlp.X' * (hβ .- nlp.y) + nlp.λ * β
end

function NLPModels.hess_structure!(nlp :: LogisticRegression, rows :: AbstractVector{<:Integer}, cols :: AbstractVector{<:Integer})
  n = nlp.meta.nvar
  I = ((i,j) for i = 1:n, j = 1:n if i ≥ j)
  rows[1 : nlp.meta.nnzh] .= [getindex.(I, 1); 1:n]
  cols[1 : nlp.meta.nnzh] .= [getindex.(I, 2); 1:n]
  return rows, cols
end

function NLPModels.hess_coord!(nlp :: LogisticRegression, β::AbstractVector, vals::AbstractVector; obj_weight=1.0, y=Float64[])
  n, m = nlp.meta.nvar, length(nlp.y)
  hβ = 1 ./ (1 .+ exp.(-nlp.X * β))
  fill!(vals, 0.0)
  for k = 1:m
    hk = hβ[k]
    p = 1
    for j = 1:n, i = j:n
      vals[p] += obj_weight * hk * (1 - hk) * nlp.X[k,i] * nlp.X[k,j]
      p += 1
    end
  end
  vals[nlp.meta.nnzh+1:end] .= nlp.λ * obj_weight
  return vals
end

Random.seed!(0)

# Training set
m = 1000
df = DataFrame(:age => rand(18:60, m), :salary => rand(40:180, m) * 1000)
df.buy = (df.age .> 40 .+ randn(m) * 5) .| (df.salary .> 120_000 .+ randn(m) * 10_000)

X = [ones(m) df.age df.age.^2 df.salary df.salary.^2 df.age .* df.salary]
y = df.buy

λ = 1.0e-2
nlp = LogisticRegression(X, y, λ)
stats = ipopt(nlp, print_level=0)
β = stats.solution

# Test set - same generation method
m = 100
df = DataFrame(:age => rand(18:60, m), :salary => rand(40:180, m) * 1000)
df.buy = (df.age .> 40 .+ randn(m) * 5) .| (df.salary .> 120_000 .+ randn(m) * 10_000)

X = [ones(m) df.age df.age.^2 df.salary df.salary.^2 df.age .* df.salary]
hβ = 1 ./ (1 .+ exp.(-X * β))
ypred = hβ .> 0.5

acc = count(df.buy .== ypred) / m
println("acc = $acc")
```

```@setup ex3
using Plots
gr()


f(a, b) = dot(β, [1.0; a; a^2; b; b^2; a * b])
P = findall(df.buy .== true)
scatter(df.age[P], df.salary[P], c=:blue, m=:square)
P = findall(df.buy .== false)
scatter!(df.age[P], df.salary[P], c=:red, m=:xcross, ms=7)
contour!(range(18, 60, step=0.1), range(40_000, 180_000, step=1.0), f, levels=[0.5])
png("ex3")
```

```
using Plots
gr()

f(a, b) = dot(β, [1.0; a; a^2; b; b^2; a * b])
P = findall(df.buy .== true)
scatter(df.age[P], df.salary[P], c=:blue, m=:square)
P = findall(df.buy .== false)
scatter!(df.age[P], df.salary[P], c=:red, m=:xcross, ms=7)
contour!(range(18, 60, step=0.1), range(40_000, 180_000, step=1.0), f, levels=[0.5])
```

![](ex3.png)
