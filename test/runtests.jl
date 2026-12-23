using ADNLPModels, NLPModelsIpopt, NLPModels, Ipopt, SolverCore, Test
using NLPModelsModifiers: FeasibilityFormNLS

@testset "Restart NLPModelsIpopt" begin
  nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
  stats = GenericExecutionStats(nlp)
  solver = IpoptSolver(nlp)
  stats = solve!(solver, nlp, stats, print_level = 0)
  @test isapprox(stats.solution, [1.0; 1.0], rtol = 1e-6)
  @test stats.status == :first_order
  @test stats.iter == 21
  @test stats.elapsed_time > 0
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0

  nlp = ADNLPModel(x -> (x[1])^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
  SolverCore.reset!(solver, nlp)
  stats = solve!(solver, nlp, stats, print_level = 0)
  @test isapprox(stats.solution, [0.0; 0.0], atol = 1e-6)
  @test stats.status == :first_order
  @test stats.iter == 16
  @test stats.elapsed_time > 0
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0
end

@testset "Unit tests NLPModelsIpopt" begin
  nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
  stats = ipopt(nlp, print_level = 0)
  @test isapprox(stats.solution, [1.0; 1.0], rtol = 1e-6)
  @test stats.status == :first_order
  @test stats.elapsed_time > 0
  @test stats.iter == 21
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0

  nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
  stats = ipopt(nlp, tol = 1e-12, print_level = 0)
  @test isapprox(stats.solution, [1.0; 1.0], rtol = 1e-6)
  @test stats.status == :first_order
  @test stats.elapsed_time > 0
  @test stats.iter == 22
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0
  @test stats.complementarity ≈ 0.0

  # solve again from solution
  x0 = copy(stats.solution)
  stats = ipopt(nlp, x0 = x0, tol = 1e-12, print_level = 0)
  @test isapprox(stats.solution, x0, rtol = 1e-6)
  @test stats.status == :first_order
  @test stats.iter == 0
  @test stats.elapsed_time >= 0
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0
  @test stats.complementarity ≈ 0.0

  @testset "Callback" begin
    @testset "Stop after a fixed number of iterations" begin
      for maxiter in (1, 5)
        callback(nlp, solver, stats) = stats.iter < maxiter
        nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
        stats = ipopt(nlp, tol = 1e-12, callback = callback, print_level = 0)
        @test stats.status == :user
        @test stats.solver_specific[:internal_msg] == :User_Requested_Stop
        @test stats.iter == maxiter
        @test stats.elapsed_time ≥ 0
        @test stats.primal_feas ≈ 0.0
        @test stats.complementarity ≈ 0.0
      end
    end

    @testset "Callback arguments" begin
      nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
      solver = IpoptSolver(nlp)
      iterates = Vector{Float64}[]
      objectives = Float64[]
      function callback(nlp_cb, solver_cb, stats_cb)
        @test nlp_cb === nlp
        @test solver_cb === solver
        @test stats_cb.objective ≈ obj(nlp_cb, stats_cb.solution)
        @test solver_cb.alg_mod ∈ (0, 1)
        @test solver_cb.mu > 0
        @test solver_cb.ls_trials >= 0
        push!(iterates, copy(stats_cb.solution))
        push!(objectives, stats_cb.objective)
        return true
      end
      stats = solve!(solver, nlp, callback = callback, print_level = 0)
      @test stats.status == :first_order
      @test length(iterates) == stats.iter + 1
      @test iterates[1] == nlp.meta.x0
      @test iterates[end] ≈ stats.solution
      @test objectives[end] ≈ stats.objective
    end

    @testset "Stop on the objective value" begin
      nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
      callback(nlp, solver, stats) = obj(nlp, stats.solution) > 1.0
      stats = ipopt(nlp, callback = callback, print_level = 0)
      @test stats.status == :user
      @test stats.objective <= 1.0
    end

    @testset "Constrained problem multipliers" begin
      nlp = ADNLPModel(
        x -> (x[1] - 1)^2 + 4 * (x[2] - 3)^2,
        zeros(2),
        zeros(2),
        fill(10.0, 2),
        x -> [sum(x) - 1.0],
        [0.0],
        [0.0],
      )
      last_y = Float64[]
      function callback(nlp, solver, stats)
        @test length(stats.multipliers) == get_ncon(nlp)
        @test length(stats.multipliers_L) == get_nvar(nlp)
        @test length(stats.multipliers_U) == get_nvar(nlp)
        last_y = copy(stats.multipliers)
        return true
      end
      stats = ipopt(nlp, callback = callback, print_level = 0)
      @test stats.status == :first_order
      @test last_y ≈ stats.multipliers
      @test stats.complementarity ≈ 0.0 atol = 1.49e-8
    end

    @testset "Maximization objective sign" begin
      nlp = ADNLPModel(x -> x[1], [0.5], zeros(1), ones(1), minimize = false)
      function callback(nlp, solver, stats)
        @test stats.objective ≈ obj(nlp, stats.solution)
        return true
      end
      stats = ipopt(nlp, callback = callback, print_level = 0)
      @test stats.status == :first_order
    end

    @testset "Deprecated Ipopt-style callback" begin
      nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
      ipopt_callback(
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
      ) = iter_count < 3
      stats = @test_deprecated r"Ipopt-style callbacks" ipopt(
        nlp,
        callback = ipopt_callback,
        print_level = 0,
      )
      @test stats.status == :user
      @test stats.iter == 3
    end
  end

  nlp =
    ADNLPModel(x -> (x[1] - 1)^2 + 4 * (x[2] - 3)^2, zeros(2), x -> [sum(x) - 1.0], [0.0], [0.0])
  stats = ipopt(nlp, print_level = 0)
  @test isapprox(stats.solution, [-1.4; 2.4], rtol = 1e-6)
  @test stats.iter == 1
  @test stats.status == :first_order
  @test stats.elapsed_time > 0
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0

  # solve constrained problem again from solution
  x0 = copy(stats.solution)
  y0 = copy(stats.multipliers)
  # Ipopt wants zL and zU of size n, whether there are bounds or not
  zL = has_bounds(nlp) ? copy(stats.multipliers_L) : zeros(get_nvar(nlp))
  zU = has_bounds(nlp) ? copy(stats.multipliers_U) : zeros(get_nvar(nlp))
  stats = ipopt(nlp, x0 = x0, y0 = y0, zL0 = zL, zU0 = zU, print_level = 0)
  @test isapprox(stats.solution, x0, rtol = 1e-6)
  @test isapprox(stats.multipliers, y0, rtol = 1e-6)
  if has_bounds(nlp)
    @test isapprox(stats.multipliers_L, zL, rtol = 1e-6)
    @test isapprox(stats.multipliers_U, zU, rtol = 1e-6)
  end
  @test stats.elapsed_time >= 0
  @test stats.iter == 0
  @test stats.status == :first_order
  @test stats.primal_feas ≈ 0.0
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0

  # warm start a problem without bounds from its stats, whose bound multipliers are empty
  @test isempty(stats.multipliers_L) && isempty(stats.multipliers_U)
  solver = IpoptSolver(nlp)
  zL, zU = stats.multipliers_L, stats.multipliers_U
  stats = solve!(solver, nlp; x0 = x0, y0 = y0, zL0 = zL, zU0 = zU, print_level = 0)
  @test stats.status == :first_order
  @test stats.iter == 0
  @test length(solver.problem.mult_x_L) == length(solver.problem.mult_x_U) == get_nvar(nlp)

  x0, f = rand(1), x -> x[1]
  nlp = ADNLPModel(f, x0, zeros(1), ones(1), minimize = false)
  @test get_minimize(nlp) == false
  stats = ipopt(nlp, print_level = 0)
  @test isapprox(stats.solution, ones(1), rtol = 1e-6)
  @test isapprox(stats.objective, 1.0, rtol = 1e-6)
  @test isapprox(stats.multipliers_L, zeros(1), atol = 1e-6)
  @test isapprox(stats.multipliers_U, -ones(1), rtol = 1e-6)
  @test stats.status == :first_order
  @test stats.elapsed_time > 0
  @test stats.iter in [4; 5; 6]
  @test stats.primal_feas ≈ 0.0 atol = 1.49e-8
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0 atol = 1.49e-8

  # bound multipliers of the wrong size are rejected
  @test_throws DimensionMismatch ipopt(nlp, zL0 = Float64[], zU0 = zeros(1), print_level = 0)
  @test_throws DimensionMismatch ipopt(nlp, zL0 = zeros(1), zU0 = zeros(2), print_level = 0)
end

@testset "Problem with bounds and inequality constraints" begin
  nlp = ADNLPModel(
    x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2,
    [-1.2; 1.0],
    zeros(2),
    fill(10.0, 2),
    x -> [sum(x) - 1.0],
    [0.0],
    [1.0],
  )
  stats = ipopt(nlp, print_level = 0)
  @test stats.status == :first_order
  @test stats.elapsed_time > 0
  @test stats.primal_feas ≈ 0.0 atol = 1.49e-8
  @test stats.dual_feas ≈ 0.0 atol = 1.49e-8
  @test stats.complementarity ≈ 0.0 atol = 1.49e-8
end

@testset "Infeasible problem" begin
  nlp = ADNLPModel(
    x -> (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2,
    [-1.2; 1.0],
    x -> [sum(x) - 1.0; sum(x) - 2.0],
    [0.0; 0.0],
    [0.0; 0.0],
  )
  stats = ipopt(nlp, print_level = 0)  # IPOPT calls the restoration phase
  @test stats.iter > 0
  @test stats.status == :infeasible
  @test stats.solver_specific[:internal_msg] == :Infeasible_Problem_Detected
end

@testset "Diverging iterates" begin
  # The objective is bounded, but the first Newton step exceeds the norm limit.
  nlp = ADNLPModel(x -> (x[1] - 6)^4, [0.0])
  stats = ipopt(nlp, print_level = 0, diverging_iterates_tol = 1.0)
  @test stats.solver_specific[:internal_msg] == :Diverging_Iterates
  @test stats.status == :norm_limit
end

@testset "ipopt with AbstractNLSModel" begin
  # ADNLPModels 0.8.14 no longer builds the residual Hessian by default
  nls = ADNLSModel(
    x -> [x[1] - 1, x[2] - 2],
    [0.0, 0.0],
    2,
    hessian_residual_backend = ADNLPModels.SparseADHessian,
  )
  stats = ipopt(nls, print_level = 0)
  @test isapprox(stats.solution, [1.0, 2.0], rtol = 1e-6)
  @test stats.status == :first_order
  @test stats.iter >= 0
  @test isapprox(stats.dual_feas, 0.0; atol = 1e-8)
end

@testset "Test restart with a different initial guess" begin
  f(x) = (x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2
  nlp = ADNLPModel(f, [-1.2; 1.0])
  stats = GenericExecutionStats(nlp)
  solver = IpoptSolver(nlp)

  # Solve the problem first
  stats = solve!(solver, nlp, stats, print_level = 0)
  @test stats.status == :first_order
  @test isapprox(stats.solution, [1.0; 1.0], atol = 1e-6)

  # Change initial guess and reset solver
  get_x0(nlp) .= 2.0
  SolverCore.reset!(solver)

  # Solve again with new initial guess
  stats = solve!(solver, nlp, stats, print_level = 0)
  @test stats.status == :first_order
  @test isapprox(stats.solution, [1.0; 1.0], atol = 1e-6)
end
