import pygad  # Runs the genetic algorithm.

# Each pair is (time needed to finish the job, deadline).
# The position in the list is the job ID: 0, 1, ..., 9.
jobs = [(10, 15), (5, 10), (8, 20), (12, 25), (6, 12),
        (4, 30), (15, 45), (7, 28), (9, 35), (11, 40)]


def total_tardiness(order):
    time = 0  # Start the clock at zero.
    late = 0  # Total time by which jobs miss their deadlines.

    for job_id in order:  # Process one job at a time in the given order.
        duration, deadline = jobs[job_id]
        time += duration                 # This job finishes at the updated time.
        late += max(0, time - deadline)  # An early or on-time job adds zero.

    return late


def fitness(ga, order, index):  # PyGAD passes these three arguments.
    return 1 / (1 + total_tardiness(order))  # Less lateness gives a higher score.


ga = pygad.GA(
    fitness_func=fitness,             # Use our function to score each schedule.
    sol_per_pop=50,                   # Try 50 schedules in each generation.
    num_generations=150,              # Improve the schedules over 150 generations.
    num_parents_mating=10,            # Select 10 schedules as parents.
    num_genes=len(jobs),              # Each schedule has 10 positions.
    gene_type=int,                    # Each position holds a whole-number job ID.
    gene_space=list(range(len(jobs))), # Allowed job IDs are 0 to 9.
    allow_duplicate_genes=False,      # Schedule each job exactly once.
    crossover_type="single_point",    # Combine two parent schedules at a cut point.
    mutation_type="swap"              # Try a new order by swapping two jobs.
)

ga.run()  # Run the genetic algorithm.
best_order, _, _ = ga.best_solution()  # We only need the best job order.

print("Best job order found:", best_order)
print("Total tardiness:", total_tardiness(best_order), "time units")