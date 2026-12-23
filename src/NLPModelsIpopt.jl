module NLPModelsIpopt

export ipopt, IpoptSolver, reset!, solve!

using LinearAlgebra: norm
using NLPModels, Ipopt, SolverCore
using NLPModelsModifiers: FeasibilityFormNLS

const ipopt_statuses = Dict(
  0 => :first_order,
  1 => :acceptable,
  2 => :infeasible,
  3 => :small_step,
  4 => :norm_limit,
  5 => :user,
  #6 => Feasible point found
  -1 => :max_iter,
  #-2 => Restoration failed
  #-3 => Error in step computation
  -4 => :max_time, # Maximum cputime exceeded
  -5 => :max_time, # Maximum walltime exceeded
  #-10 => Not enough degress of freedom
  #-11 => Invalid problem definition
  #-12 => Invalid option
  #-13 => Invalid number detected
  -100 => :exception, # Unrecoverable exception
  -101 => :exception, # NonIpopt exception thrown
  -102 => :exception, # Insufficient memory
  -199 => :exception, # Internal error
)

const ipopt_internal_statuses = Dict(
  0 => :Solve_Succeeded,
  1 => :Solved_To_Acceptable_Level,
  2 => :Infeasible_Problem_Detected,
  3 => :Search_Direction_Becomes_Too_Small,
  4 => :Diverging_Iterates,
  5 => :User_Requested_Stop,
  6 => :Feasible_Point_Found,
  -1 => :Maximum_Iterations_Exceeded,
  -2 => :Restoration_Failed,
  -3 => :Error_In_Step_Computation,
  -4 => :Maximum_CpuTime_Exceeded,
  -5 => :Maximum_WallTime_Exceeded,
  -10 => :Not_Enough_Degrees_Of_Freedom,
  -11 => :Invalid_Problem_Definition,
  -12 => :Invalid_Option,
  -13 => :Invalid_Number_Detected,
  -100 => :Unrecoverable_Exception,
  -101 => :NonIpopt_Exception_Thrown,
  -102 => :Insufficient_Memory,
  -199 => :Internal_Error,
)

"""
    IpoptSolver(nlp)

Returns an `IpoptSolver` structure to solve the problem `nlp` with `ipopt`.

Besides the underlying `IpoptProblem` stored in `problem`, the solver holds the
Ipopt-specific quantities reported at the current iteration, which can be accessed in a callback:
* `alg_mod`: algorithm mode (0 = regular, 1 = restoration phase);
* `mu`: barrier parameter;
* `d_norm`: infinity norm of the primal step;
* `regularization_size`: size of the Hessian regularization;
* `alpha_du`: step size for the dual variables;
* `alpha_pr`: step size for the primal variables;
* `ls_trials`: number of line search trials.
"""
mutable struct IpoptSolver <: AbstractOptimizationSolver
  problem::IpoptProblem
  alg_mod::Int
  mu::Float64
  d_norm::Float64
  regularization_size::Float64
  alpha_du::Float64
  alpha_pr::Float64
  ls_trials::Int
end

IpoptSolver(problem::IpoptProblem) = IpoptSolver(problem, 0, NaN, NaN, NaN, NaN, NaN, 0)

function reset_iteration_info!(solver::IpoptSolver)
  solver.alg_mod = 0
  solver.mu = NaN
  solver.d_norm = NaN
  solver.regularization_size = NaN
  solver.alpha_du = NaN
  solver.alpha_pr = NaN
  solver.ls_trials = 0
  return solver
end

default_callback(nlp, solver, stats) = true

function IpoptSolver(nlp::AbstractNLPModel)
  @assert get_grad_available(nlp.meta) && (get_ncon(nlp.meta) == 0 || get_jac_available(nlp.meta))
  eval_f, eval_g, eval_grad_f, eval_jac_g, eval_h = set_callbacks(nlp)

  problem = CreateIpoptProblem(
    get_nvar(nlp.meta),
    get_lvar(nlp.meta),
    get_uvar(nlp.meta),
    get_ncon(nlp.meta),
    get_lcon(nlp.meta),
    get_ucon(nlp.meta),
    get_nnzj(nlp.meta),
    get_nnzh(nlp.meta),
    eval_f,
    eval_g,
    eval_grad_f,
    eval_jac_g,
    eval_h,
  )
  return IpoptSolver(problem)
end

"""
    solver = reset!(solver::IpoptSolver, nlp::AbstractNLPModel)

Reset the `solver` with the new model `nlp`.

If `nlp` has different bounds on the variables/constraints or a different number of nonzeros elements in the Jacobian/Hessian, then you need to create a new `IpoptSolver`.
"""
function SolverCore.reset!(solver::IpoptSolver, nlp::AbstractNLPModel)
  problem = solver.problem
  @assert get_nvar(nlp.meta) == problem.n
  @assert get_ncon(nlp.meta) == problem.m

  problem.obj_val = Inf
  problem.status = -1
  problem.x .= get_x0(nlp.meta)
  eval_f, eval_g, eval_grad_f, eval_jac_g, eval_h = set_callbacks(nlp)
  problem.eval_f = eval_f
  problem.eval_g = eval_g
  problem.eval_grad_f = eval_grad_f
  problem.eval_jac_g = eval_jac_g
  problem.eval_h = eval_h
  problem.intermediate = nothing
  reset_iteration_info!(solver)

  # TODO: reset problem.ipopt_problem
  return problem
end

function SolverCore.reset!(solver::IpoptSolver)
  problem = solver.problem

  problem.obj_val = Inf
  problem.status = -1  # Use -1 to indicate not solved yet
  problem.intermediate = nothing
  reset_iteration_info!(solver)

  return solver
end

"""
    set_callbacks(nlp::AbstractNLPModel)

Return the set of functions needed to instantiate an `IpoptProblem`.
"""
function set_callbacks(nlp::AbstractNLPModel)
  eval_f(x) = obj(nlp, x)
  function eval_g(x, g)
    if get_ncon(nlp.meta) > 0
      cons!(nlp, x, g)
    end
    return
  end
  function eval_grad_f(x, g)
    grad!(nlp, x, g)
    return
  end
  function eval_jac_g(x, rows::Vector{Int32}, cols::Vector{Int32}, values)
    if get_ncon(nlp.meta) == 0
      return
    elseif values == nothing
      jac_structure!(nlp, rows, cols)
    else
      jac_coord!(nlp, x, values)
    end
    return
  end
  function eval_h(x, rows::Vector{Int32}, cols::Vector{Int32}, σ, λ, values)
    if values == nothing
      hess_structure!(nlp, rows, cols)
    elseif get_ncon(nlp.meta) > 0
      hess_coord!(nlp, x, λ, values, obj_weight = σ)
    else
      hess_coord!(nlp, x, values, obj_weight = σ)
    end
    return
  end
  return eval_f, eval_g, eval_grad_f, eval_jac_g, eval_h
end

"""
    output = ipopt(nlp; kwargs...)

Solves the `NLPModel` problem `nlp` using `Ipopt`.

For advanced usage, first define a `IpoptSolver` to preallocate the memory used in the algorithm, and then call `solve!`:
    solver = IpoptSolver(nlp)
    solve!(solver, nlp; kwargs...)
    solve!(solver, nlp, stats; kwargs...)

# Optional keyword arguments
* `x0`: a vector of size `get_nvar(nlp)` to specify an initial primal guess
* `y0`: a vector of size `get_ncon(nlp)` to specify an initial dual guess for the general constraints
* `zL0`: a vector of size `get_nvar(nlp)` to specify initial multipliers for the lower bound constraints; it may be empty if `nlp` has no bounds
* `zU0`: a vector of size `get_nvar(nlp)` to specify initial multipliers for the upper bound constraints; it may be empty if `nlp` has no bounds
* `callback`: a function `callback(nlp, solver, stats)` called at each iteration, see below.

# Callback
The callback is called at each iteration as `callback(nlp, solver, stats)` and must return a `Bool`:
`true` to continue the optimization, `false` to stop it (the status is then `:user`).
Before each call,
* `stats` is updated with the current iteration number, objective value, primal and dual residuals, iterate and multipliers;
* `solver` is updated with the remaining Ipopt-specific quantities, see [`IpoptSolver`](@ref).

Ipopt-style callbacks `callback(alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials)` are deprecated.

All other keyword arguments will be passed to Ipopt as an option.
See [https://coin-or.github.io/Ipopt/OPTIONS.html](https://coin-or.github.io/Ipopt/OPTIONS.html) for the list of options accepted.

# Output
The returned value is a `GenericExecutionStats`, see `SolverCore.jl`.

# Examples
```
using NLPModelsIpopt, ADNLPModels
nlp = ADNLPModel(x -> sum(x.^2), ones(3));
stats = ipopt(nlp, print_level = 0)
```

```
using NLPModelsIpopt, ADNLPModels
nlp = ADNLPModel(x -> sum(x.^2), ones(3));
solver = IpoptSolver(nlp);
stats = solve!(solver, nlp, print_level = 0)
```
"""
function ipopt(nlp::AbstractNLPModel; kwargs...)
  solver = IpoptSolver(nlp)
  stats = GenericExecutionStats(nlp)
  return solve!(solver, nlp, stats; kwargs...)
end

"""
    ipopt(nls::AbstractNLSModel; kwargs...)

Solve the least-squares problem `nls` using `IPOPT` by moving the nonlinear residual to the constraints.

# Arguments
- `nls::AbstractNLSModel`: The least-squares problem to solve.

For advanced usage, first define an `IpoptSolver` to preallocate the memory used in the algorithm, and then call `solve!`:
    solver = IpoptSolver(nls)
    solve!(solver, nls; kwargs...)

# Examples
```julia
using NLPModelsIpopt, ADNLPModels
nls = ADNLSModel(x -> [x[1] - 1, x[2] - 2], [0.0, 0.0], 2)
stats = ipopt(nls, print_level = 0)
```
"""
function ipopt(ff_nls::FeasibilityFormNLS; kwargs...)
  solver = IpoptSolver(ff_nls)
  stats = GenericExecutionStats(ff_nls)
  stats = solve!(solver, ff_nls, stats; kwargs...)

  return stats
end

function ipopt(nls::AbstractNLSModel; kwargs...)
  ff_nls = FeasibilityFormNLS(nls)
  stats = ipopt(ff_nls; kwargs...)

  stats.solution =
    length(stats.solution) >= nls.meta.nvar ? stats.solution[1:nls.meta.nvar] : stats.solution
  stats.multipliers_L =
    length(stats.multipliers_L) >= nls.meta.nvar ? stats.multipliers_L[1:nls.meta.nvar] :
    stats.multipliers_L
  stats.multipliers_U =
    length(stats.multipliers_U) >= nls.meta.nvar ? stats.multipliers_U[1:nls.meta.nvar] :
    stats.multipliers_U
  stats.multipliers =
    length(stats.multipliers) >= nls.meta.ncon ? stats.multipliers[(end - nls.meta.ncon + 1):end] :
    stats.multipliers
  return stats
end

function SolverCore.solve!(
  solver::IpoptSolver,
  nlp::AbstractNLPModel,
  stats::GenericExecutionStats;
  callback = default_callback,
  kwargs...,
)
  problem = solver.problem
  SolverCore.reset!(stats)
  kwargs = Dict(kwargs)

  # Use L-BFGS if the sparse hessian of the Lagrangian is not available
  if !get_hess_available(nlp.meta)
    AddIpoptStrOption(problem, "hessian_approximation", "limited-memory")
    AddIpoptStrOption(problem, "limited_memory_update_type", "bfgs")
    AddIpoptIntOption(problem, "limited_memory_max_history", 6)
  end

  # see if user wants to warm start from an initial primal-dual guess
  if all(k ∈ keys(kwargs) for k ∈ [:x0, :y0, :zL0, :zU0])
    AddIpoptStrOption(problem, "warm_start_init_point", "yes")
    pop!(kwargs, :warm_start_init_point, nothing)  # in case the user passed this option
  end
  if :x0 ∈ keys(kwargs)
    problem.x = Vector{Float64}(kwargs[:x0])
    pop!(kwargs, :x0)
  else
    problem.x = Vector{Float64}(get_x0(nlp.meta))
  end
  if :y0 ∈ keys(kwargs)
    problem.mult_g = Vector{Float64}(kwargs[:y0])
    pop!(kwargs, :y0)
  end
  # IPOPT reads and writes `nvar` bound multipliers in place, so a shorter vector leads to
  # out-of-bounds memory accesses. A problem without bounds has empty bound multipliers
  # (e.g., in `stats`); they are not used, so the current ones are kept.
  for (k, field) in ((:zL0, :mult_x_L), (:zU0, :mult_x_U))
    k ∈ keys(kwargs) || continue
    z0 = pop!(kwargs, k)
    if length(z0) == get_nvar(nlp)
      setproperty!(problem, field, Vector{Float64}(z0))
    elseif !(isempty(z0) && !has_bounds(nlp.meta))
      throw(DimensionMismatch("$k must have length $(get_nvar(nlp)), got $(length(z0))"))
    end
  end

  # pass options to IPOPT
  for (k, v) in kwargs
    if typeof(v) <: Integer
      AddIpoptIntOption(problem, string(k), v)
    elseif typeof(v) <: Real
      AddIpoptNumOption(problem, string(k), v)
    elseif typeof(v) <: String
      AddIpoptStrOption(problem, string(k), v)
    else
      @warn "$k does not seem to be a valid Ipopt option."
    end
  end

  if !get_minimize(nlp.meta)
    AddIpoptNumOption(problem, "obj_scaling_factor", -1.0)
  end

  # Callback
  reset_iteration_info!(solver)
  legacy_callback = !applicable(callback, nlp, solver, stats)
  if legacy_callback
    Base.depwarn(
      "Ipopt-style callbacks `callback(alg_mod, iter_count, obj_value, ...)` are deprecated, " *
      "use `callback(nlp, solver, stats)` instead.",
      :solve!,
    )
  end
  # the current iterate is only needed if a user callback may read it
  get_iterate = !legacy_callback && callback !== default_callback
  n, m = get_nvar(nlp), get_ncon(nlp)
  x, zL, zU = zeros(n), zeros(n), zeros(n)
  g, y = zeros(m), zeros(m)
  x_L_violation, x_U_violation = zeros(n), zeros(n)
  compl_x_L, compl_x_U, grad_lag_x = zeros(n), zeros(n), zeros(n)
  nlp_constraint_violation, compl_g = zeros(m), zeros(m)
  function solver_callback(
    alg_mod,
    iter_count,
    obj_value,
    inf_pr,
    inf_du,
    mu,
    d_norm,
    regularization_size,
    alpha_du,
    alpha_pr,
    ls_trials,
  )
    set_iter!(stats, Int(iter_count))
    set_objective!(stats, obj_value)
    if get_iterate
      Ipopt.GetIpoptCurrentIterate(problem, false, n, x, zL, zU, m, g, y)
      set_solution!(stats, x)
      set_constraint_multipliers!(stats, y)
      if has_bounds(nlp)
        set_bounds_multipliers!(stats, zL, zU)
      end
    end
    scaled = false  # retrieve unscaled violations and complementarity
    Ipopt.GetIpoptCurrentViolations(
      problem,
      scaled,
      n,
      x_L_violation,
      x_U_violation,
      compl_x_L,
      compl_x_U,
      grad_lag_x,
      m,
      nlp_constraint_violation,
      compl_g,
    )
    inf_pr =
      max(norm(x_L_violation, Inf), norm(x_U_violation, Inf), norm(nlp_constraint_violation, Inf))
    inf_du = norm(grad_lag_x, Inf)
    set_residuals!(stats, inf_pr, inf_du)
    max_complementarity = max(norm(compl_x_L, Inf), norm(compl_x_U, Inf), norm(compl_g, Inf))
    set_complementarity!(stats, max_complementarity)
    solver.alg_mod = Int(alg_mod)
    solver.mu = mu
    solver.d_norm = d_norm
    solver.regularization_size = regularization_size
    solver.alpha_du = alpha_du
    solver.alpha_pr = alpha_pr
    solver.ls_trials = Int(ls_trials)
    if legacy_callback
      return callback(
        alg_mod,
        iter_count,
        obj_value,
        inf_pr,
        inf_du,
        mu,
        d_norm,
        regularization_size,
        alpha_du,
        alpha_pr,
        ls_trials,
      )
    end
    return callback(nlp, solver, stats)
  end
  SetIntermediateCallback(problem, solver_callback)

  real_time = time()
  status = IpoptSolve(problem)
  real_time = time() - real_time

  set_status!(stats, get(ipopt_statuses, status, :unknown))
  set_solution!(stats, problem.x)
  set_objective!(stats, problem.obj_val)
  set_constraint_multipliers!(stats, problem.mult_g)
  if has_bounds(nlp.meta)
    set_bounds_multipliers!(stats, problem.mult_x_L, problem.mult_x_U)
  end
  set_solver_specific!(stats, :internal_msg, ipopt_internal_statuses[status])
  set_time!(stats, real_time)

  stats
end

end # module
