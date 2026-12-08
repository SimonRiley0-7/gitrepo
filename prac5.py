# Define the two fuzzy sets. Each value is a membership degree between 0 and 1.
A = {"x1": 0.5, "x2": 0.7, "x3": 0.2, "x4": 1.0}
B = {"x1": 0.3, "x2": 0.8, "x3": 0.6, "x5": 0.9}

# Make an empty dictionary for each result that uses both sets.
union = {}
intersection = {}
difference = {}
algebraic_sum = {}
algebraic_product = {}

# Visit every element that appears in A or B, from x1 to x5.
for x in sorted(A.keys() | B.keys()):
    a = A.get(x, 0)  # Membership in A. Use 0 if the element is missing.
    b = B.get(x, 0)  # Membership in B. Use 0 if the element is missing.

    union[x] = max(a, b)                         # Union: take the larger value.
    algebraic_sum[x] = round(a + b - a * b, 4)  # Algebraic sum: a + b - ab.

    if x in A and x in B:                       # For elements present in both sets:
        intersection[x] = min(a, b)             # Intersection: take the smaller value.
        algebraic_product[x] = round(a * b, 4)  # Algebraic product: multiply the values.

    value = round(min(a, 1 - b), 4)             # A - B: take the smaller of a and (1 - b).
    if value > 0:                               # As in the PDF, skip zero results here.
        difference[x] = value

# Complement: subtract each listed membership value from 1.
complement_A = {x: round(1 - a, 4) for x, a in A.items()}
complement_B = {x: round(1 - b, 4) for x, b in B.items()}

# Print all seven results.
print("1. Union:", union)
print("2. Intersection:", intersection)
print("3. Complement of A:", complement_A)
print("4. Complement of B:", complement_B)
print("5. Difference (A - B):", difference)
print("6. Algebraic sum:", algebraic_sum)
print("7. Algebraic product:", algebraic_product)


A = {"x1":0.1,"x2":0.5,"x3":0.9}
B = {"x1":0.8,"x2":0.3,"x3":0.4}

union = {}
intr = {}
diffr = {}
algsum = {}
algpro = {}

for x in sorted(A.keys() | B.keys()):
    a = A.get(x,0)
    b = B.get(x,b)

    union[x] = max(a,b)
    intr[x] = min(a,b)
    diffr[x] = min(a, 1-b)
    algsum[x] = round(a+b-a*b, 4)
    algpro[x] = round(a*b,4)

print("Union:",union)
print("Intersection:",intr)
print("Difference:",diffr)
print("Algebraic Sum:",algsum)
print("Algebraic Product:",algpro)