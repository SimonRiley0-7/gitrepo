# Calculate the cost of producing x units.
def cost(x):
    return 2 * x**2 + 50000 / x

x = 10.0  # Start by guessing 10 units.

print("Step   Units       Cost       Slope")
for step in range(100):  # Allow up to 100 attempts.
    slope = 4 * x - 50000 / x**2       # First derivative: how fast the cost changes.
    curvature = 4 + 100000 / x**3      # Second derivative: how fast the slope changes.

    print(f"{step:>4} {x:>8.4f} {cost(x):>10.2f} {slope:>10.4f}")

    if abs(slope) < 0.000001:          # A slope close to zero means we've reached the minimum.
        break

    x = x - slope / curvature          # Newton's formula gives the next guess.

print(f"\nOptimal production quantity: {x:.4f} units")
print(f"Minimum production cost: ${cost(x):.2f}")
