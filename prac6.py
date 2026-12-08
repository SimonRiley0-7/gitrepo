import numpy as np                   # Creates the range of possible values.
from skfuzzy import control as ctrl  # Provides the fuzzy rules and controller.

# 1. Define the two inputs and one output.
temp = ctrl.Antecedent(np.arange(51), "temperature")    # Input: 0 to 50 °C.
humidity = ctrl.Antecedent(np.arange(101), "humidity")  # Input: 0 to 100%.
speed = ctrl.Consequent(np.arange(101), "fan_speed")    # Output: 0 to 100%.

# 2. Give each range three overlapping labels.
# automf creates the same triangular membership functions used in your PDF.
temp.automf(names=["low", "medium", "high"])
humidity.automf(names=["low", "medium", "high"])
speed.automf(names=["slow", "moderate", "fast"])

# 3. Define the rules. The | symbol means OR, and & means AND.
rule1 = ctrl.Rule(temp["low"] | humidity["low"], speed["slow"])
rule2 = ctrl.Rule(temp["medium"] & humidity["medium"], speed["moderate"])
rule3 = ctrl.Rule(temp["high"] | humidity["high"], speed["fast"])

# 4. Put the rules together and create a controller we can test.
system = ctrl.ControlSystem([rule1, rule2, rule3])
fan = ctrl.ControlSystemSimulation(system)

# 5. Give the controller the readings from the experiment.
fan.input["temperature"] = 18  # Room temperature is 18 °C.
fan.input["humidity"] = 30     # Humidity is 30%.

# 6. Apply the rules and combine their results into one fan speed.
fan.compute()
print(f"Fan speed: {fan.output['fan_speed']:.2f}%")  # Show two decimal places.